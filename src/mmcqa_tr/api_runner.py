"""Resumable OpenAI-compatible vision API runner for hosted open-weight VLMs.

SemEval-2027 Task 6 permits hosted APIs of open-weight models (e.g. ``zai-org/GLM-5.3-Flash``,
``moonshotai/Kimi-K3.1-Pro``, ``Qwen/Qwen3.8-Flash-Next`` via OpenRouter, Together, Fireworks
or DeepInfra; closed models like GPT/Claude/Gemini are strictly prohibited).

Writes the exact same crash-safe ``.jsonl`` checkpoint format as ``mmcqa_tr.inference``,
so ``eval_utils.py``, ``mbr.py``, and ``checkpoint.export_submission`` consume API runs
without modification. Uses only stdlib + Pillow (zero extra client packages required).
"""

from __future__ import annotations

import base64
import io
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .checkpoint import append_checkpoint_record, load_checkpoint_jsonl
from .data import load_image_clean
from .inference import DEFAULT_MAX_RETRIES, _needs_run, is_degenerate_answer
from .postprocess import clean_tr_answer, strip_think
from .prompts import FEW_SHOT_PRESETS, is_ocr_routed_zero_shot, prompt_parts

_API_CONFIG_KEYS = (
    "api_model",
    "base_url",
    "prompt_preset",
    "max_image_side",
    "max_new_tokens",
    "few_shot_ids",
    "retriever_id",
)

# Convenience endpoint presets for common open-weight model hosts.
API_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "together": "https://api.together.xyz/v1/chat/completions",
    "fireworks": "https://api.fireworks.ai/inference/v1/chat/completions",
    "deepinfra": "https://api.deepinfra.com/v1/openai/chat/completions",
}


def encode_image_data_url(image_path: Path, *, max_side: int | None = 1536, jpeg_quality: int = 90) -> str:
    """Load an image with EXIF transpose + RGB conversion and return a JPEG ``data:`` URL."""
    img = load_image_clean(image_path)
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_chat_payload(
    image_data_url: str,
    parts: list[str],
    *,
    api_model: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    extra_body: dict | None = None,
) -> dict:
    """Build an OpenAI-compatible multimodal ``/v1/chat/completions`` request payload."""
    content: list[dict] = [{"type": "image_url", "image_url": {"url": image_data_url}}]
    content.extend({"type": "text", "text": p} for p in parts)
    payload: dict = {
        "model": api_model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_new_tokens,
        "temperature": temperature,
    }
    if extra_body:
        payload.update(extra_body)
    return payload


def _post_chat_completion(url: str, api_key: str, payload: dict, *, timeout_s: float = 60.0) -> str:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "mmcqa-tr/0.1",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"API returned no choices: {str(body)[:200]}")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict)).strip()
    return str(content or "").strip()


def run_api_experiment(
    rows: list[dict],
    media_root: Path,
    out_jsonl: Path,
    *,
    api_model: str,
    base_url: str = "openrouter",
    api_key: str | None = None,
    api_key_env: str = "OPENROUTER_API_KEY",
    prompt_preset: str = "vlmeval_dynamic_ocr_routed_tr",
    few_shot: list[dict] | None = None,
    few_shot_retriever=None,
    few_shot_k: int = 4,
    max_image_side: int | None = 1536,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    extra_body: dict | None = None,
    limit: int | None = None,
    timeout_s: float = 60.0,
    delay_s: float = 0.0,
    max_retries: int = DEFAULT_MAX_RETRIES,
    request_fn: Callable[[str, str, dict], str] | None = None,
) -> dict:
    """Run ``rows`` through a hosted open-weight VLM API with crash-safe JSONL checkpointing."""
    if few_shot and few_shot_retriever is not None:
        raise ValueError("pass either static few_shot or few_shot_retriever, not both")
    if max_retries <= 0:
        raise ValueError("max_retries must be positive")
    if prompt_preset in FEW_SHOT_PRESETS and not few_shot and few_shot_retriever is None:
        raise ValueError(f"preset {prompt_preset!r} needs few_shot exemplars or few_shot_retriever")

    resolved_url = API_BASE_URLS.get(base_url, base_url)
    few_shot_ids = [str(r["id"]) for r in few_shot or []]
    retriever_id = f"{few_shot_retriever.fingerprint}:k={few_shot_k}" if few_shot_retriever is not None else None
    config = {
        "api_model": api_model,
        "base_url": resolved_url,
        "prompt_preset": prompt_preset,
        "max_image_side": max_image_side,
        "max_new_tokens": max_new_tokens,
        "few_shot_ids": few_shot_ids,
        "retriever_id": retriever_id,
    }

    selected = rows[:limit] if limit else list(rows)
    if selected:
        probe_row = next((r for r in selected if not is_ocr_routed_zero_shot(r["question"], prompt_preset)), selected[0])
        probe_shots = (None if is_ocr_routed_zero_shot(probe_row["question"], prompt_preset)
                       else (few_shot_retriever.retrieve(probe_row, k=few_shot_k)
                             if few_shot_retriever is not None else few_shot))
        prompt_parts(probe_row["question"], prompt_preset, few_shot=probe_shots)

    out_jsonl, media_root = Path(out_jsonl), Path(media_root)
    done, dropped = load_checkpoint_jsonl(out_jsonl)
    for rec in done.values():
        if any(rec.get(k) != config[k] for k in _API_CONFIG_KEYS if k in rec):
            raise ValueError(f"{out_jsonl} holds records from a different API config "
                             f"({ {k: rec.get(k) for k in _API_CONFIG_KEYS} } vs {config}); use a new file")

    todo = [r for r in selected if _needs_run(done.get(str(r["id"])), max_retries=max_retries)]
    print(f"[api] {out_jsonl.name}: {len(selected) - len(todo)} settled, {len(todo)} to run"
          + (f", {dropped} corrupt lines dropped" if dropped else ""))

    if todo:
        resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        if not resolved_key and request_fn is None:
            raise ValueError(f"missing API key: pass api_key or set {api_key_env}")
    else:
        resolved_key = ""

    caller = request_fn or (lambda u, k, p: _post_chat_completion(u, k, p, timeout_s=timeout_s))
    seconds: list[float] = []
    for i, row in enumerate(todo, 1):
        t0 = time.perf_counter()
        raw, answer, error = "", "", None
        exemplar_ids: list[str] = []
        ocr_routed = is_ocr_routed_zero_shot(row["question"], prompt_preset)
        prev_attempts = int((done.get(str(row["id"])) or {}).get("attempts", 0))
        try:
            data_url = encode_image_data_url(media_root / row["image"], max_side=max_image_side)
            row_shots = (None if ocr_routed else (
                few_shot_retriever.retrieve(row, k=few_shot_k) if few_shot_retriever is not None else few_shot))
            exemplar_ids = [str(r["id"]) for r in row_shots or []]
            parts = prompt_parts(row["question"], prompt_preset, few_shot=row_shots)
            payload = build_chat_payload(data_url, parts, api_model=api_model, max_new_tokens=max_new_tokens,
                                         temperature=temperature, extra_body=extra_body)
            raw = caller(resolved_url, resolved_key, payload)
            answer, _ = strip_think(raw)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
            print(f"  [{str(row['id'])[:12]}] {error}")
        elapsed = time.perf_counter() - t0
        append_checkpoint_record(out_jsonl, {
            "id": str(row["id"]),
            "raw_output": raw,
            "raw_answer": answer,
            "clean_answer": clean_tr_answer(answer),
            "attempts": prev_attempts + 1,
            "exemplar_ids": exemplar_ids,
            "ocr_routed": ocr_routed,
            "seconds": round(elapsed, 3),
            "error": error,
            **config,
        })
        seconds.append(elapsed)
        if i % 10 == 0 or i == len(todo):
            rate = statistics.mean(seconds)
            print(f"  {i}/{len(todo)}  {rate:.2f} s/item  eta {(len(todo) - i) * rate / 60:.1f} min", flush=True)
        if delay_s > 0 and i < len(todo):
            time.sleep(delay_s)

    records, _ = load_checkpoint_jsonl(out_jsonl)
    selected_ids = {str(r["id"]) for r in selected}
    records = {k: v for k, v in records.items() if k in selected_ids}
    item_secs = [float(r["seconds"]) for r in records.values() if r.get("seconds") is not None]
    n_done = sum(1 for r in records.values() if not r.get("error") and str(r.get("raw_answer", "")).strip())
    n_settled = sum(1 for r in records.values() if not _needs_run(r, max_retries=max_retries))
    n_degenerate = sum(1 for r in records.values() if is_degenerate_answer(r.get("clean_answer", "")))
    meta = {
        **config,
        "n_selected": len(selected),
        "n_done": n_done,
        "n_settled": n_settled,
        "n_new": len(seconds),
        "n_errors": sum(1 for r in records.values() if r.get("error")),
        "n_degenerate": n_degenerate,
        "sec_per_item_median": statistics.median(item_secs) if item_secs else None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_jsonl.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    return {**meta, "records": records}
