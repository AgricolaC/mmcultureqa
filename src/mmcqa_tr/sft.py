"""QLoRA / LoRA supervised fine-tuning on ``qa_turkey_tr`` ``train_tr`` (9,868 rows).

Uses a direct PyTorch gradient-accumulation loop rather than ``trl.SFTTrainer`` to avoid
variable-resolution ``pixel_values`` / ``image_grid_thw`` collator mismatches across
Qwen3-VL and Qwen3.5. Top-level imports are stdlib + local pure helpers so macOS tests
never import ``torch``, ``transformers``, ``peft`` or ``bitsandbytes``.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import load_image_clean
from .inference import MODEL_PRESETS, VISUAL_SKIP_MODULES, release_models, select_compute_dtype, visual_tokens_to_max_pixels
from .prompts import FEW_SHOT_PRESETS, prompt_parts

DEFAULT_LORA_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MOE_ATTN_LORA_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MOE_MODEL_KEYS = {"qwen3_vl_30b_a3b", "qwen35_35b_a3b", "gemma4_26b_a4b"}
DEFAULT_RSLORA_SCALE = 2.0


def rslora_alpha(lora_r: int, target_scale: float = DEFAULT_RSLORA_SCALE) -> int:
    """Return integer ``lora_alpha`` keeping rsLoRA scaling ``alpha / sqrt(r) ~= target_scale``."""
    if lora_r <= 0 or target_scale <= 0:
        raise ValueError("lora_r and target_scale must be positive")
    return max(1, int(round(target_scale * math.sqrt(lora_r))))


@dataclass(frozen=True)
class SftConfig:
    model_key: str = "qwen3_vl_8b"
    prompt_preset: str = "vlmeval_en_tr"
    max_visual_tokens: int = 1024
    epochs: float = 2.0
    save_every_epochs: float = 0.5
    grad_accum_steps: int = 16
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    use_rslora: bool = True
    target_modules: tuple[str, ...] = DEFAULT_LORA_MODULES
    quantize_4bit: bool = True
    skip_visual_4bit: bool = True
    use_liger_kernel: bool = True
    enable_thinking: bool = False
    seed: int = 42
    max_examples: int | None = None  # optional smoke cap


def recommended_sft_config(model_key: str, gpu_mem_gb: float, *,
                           rslora_scale: float = DEFAULT_RSLORA_SCALE, **overrides) -> SftConfig:
    """Auto-select safe A100-40GB / A100-80GB / L4-24GB QLoRA defaults for ``model_key``."""
    if model_key not in MODEL_PRESETS:
        raise KeyError(f"unknown model_key {model_key!r}")
    is_moe = model_key in MOE_MODEL_KEYS
    is_small = model_key in {"qwen3_vl_8b", "qwen35_9b"}
    quantize_4bit = not (is_small and gpu_mem_gb >= 70.0)
    if is_small and gpu_mem_gb >= 70.0:
        max_vt = 1280
    elif gpu_mem_gb >= 35.0:
        max_vt = 1024
    elif gpu_mem_gb >= 20.0:
        max_vt = 768
    else:
        max_vt = 512
    target_modules = MOE_ATTN_LORA_MODULES if is_moe else DEFAULT_LORA_MODULES
    lr = 5e-5 if not is_small else 1e-4
    use_rslora = bool(overrides.get("use_rslora", True))
    lora_r = int(overrides.get("lora_r", 16))
    base = dict(
        model_key=model_key,
        max_visual_tokens=max_vt,
        quantize_4bit=quantize_4bit,
        target_modules=target_modules,
        learning_rate=lr,
        use_rslora=use_rslora,
        lora_r=lora_r,
    )
    if "lora_alpha" not in overrides:
        base["lora_alpha"] = rslora_alpha(lora_r, rslora_scale) if use_rslora else 2 * lora_r
    base.update(overrides)
    return SftConfig(**base)


def validate_no_split_leakage(train_rows: list[dict], eval_rows: list[dict]) -> None:
    """Hard-fail if any id or image path overlaps between ``train_rows`` and ``eval_rows``."""
    train_ids = {str(r["id"]) for r in train_rows}
    eval_ids = {str(r["id"]) for r in eval_rows}
    shared_ids = train_ids & eval_ids
    if shared_ids:
        raise ValueError(f"train/eval id leakage: {len(shared_ids)} shared ids (e.g. {sorted(shared_ids)[:3]})")
    train_imgs = {str(r.get("image", "")) for r in train_rows if r.get("image")}
    eval_imgs = {str(r.get("image", "")) for r in eval_rows if r.get("image")}
    shared_imgs = train_imgs & eval_imgs
    if shared_imgs:
        raise ValueError(f"train/eval image leakage: {len(shared_imgs)} shared images (e.g. {sorted(shared_imgs)[:3]})")


def build_sft_messages(question: str, answer: str, preset: str = "vlmeval_en_tr") -> tuple[list[dict], list[dict]]:
    """Return ``(prompt_messages, full_messages)`` using a zero-shot prompt preset."""
    if preset in FEW_SHOT_PRESETS:
        raise ValueError(f"SFT uses zero-shot presets (e.g. 'vlmeval_en_tr' or 'concise_tr'), got {preset!r}")
    parts = prompt_parts(question, preset)
    user_content = [{"type": "image"}] + [{"type": "text", "text": t} for t in parts]
    prompt_messages = [{"role": "user", "content": user_content}]
    full_messages = prompt_messages + [{"role": "assistant", "content": [{"type": "text", "text": str(answer).strip()}]}]
    return prompt_messages, full_messages


def mask_prompt_labels(full_ids: list[int], prompt_ids: list[int],
                       pad_token_id: int | None = None) -> list[int]:
    """Return labels with every prompt token and pad token masked to ``-100``.

    Allows a 1-token boundary tolerance in case a tokenizer merges the final prompt
    newline with the first answer token, while guaranteeing every non-answer token is
    masked and at least one answer/EOS token remains unmasked.
    """
    if not prompt_ids or len(full_ids) <= len(prompt_ids):
        raise ValueError(f"full_ids (len={len(full_ids)}) must be strictly longer than prompt_ids (len={len(prompt_ids)})")
    lcp = 0
    limit = min(len(full_ids), len(prompt_ids))
    while lcp < limit and full_ids[lcp] == prompt_ids[lcp]:
        lcp += 1
    if lcp < len(prompt_ids) - 1:
        raise ValueError(f"prompt prefix mismatch during SFT masking: matched {lcp}/{len(prompt_ids)} tokens")
    labels = [-100] * lcp + list(full_ids[lcp:])
    if pad_token_id is not None:
        labels = [-100 if tok == pad_token_id else tok for tok in labels]
    if not any(tok != -100 for tok in labels):
        raise ValueError("SFT label masking produced zero supervised tokens")
    return labels


def mask_labels_from_response_marker(full_ids: list[int], marker_ids: list[int],
                                     pad_token_id: int | None = None) -> list[int] | None:
    """Single-pass assistant-only masking using the last occurrence of ``marker_ids``.

    Returns ``None`` if ``marker_ids`` is empty, not found, or leaves zero supervised
    tokens (signaling the caller to fall back to two-pass ``mask_prompt_labels``).
    """
    if not marker_ids or len(full_ids) <= len(marker_ids):
        return None
    m = len(marker_ids)
    pos = -1
    for i in range(len(full_ids) - m, -1, -1):
        if full_ids[i:i + m] == marker_ids:
            pos = i
            break
    if pos < 0:
        return None
    start = pos + m
    if start >= len(full_ids):
        return None
    labels = [-100] * start + list(full_ids[start:])
    if pad_token_id is not None:
        labels = [-100 if tok == pad_token_id else tok for tok in labels]
    if not any(tok != -100 for tok in labels):
        return None
    return labels


def _try_enable_liger_kernel(model_key: str) -> str | None:
    """Enable liger-kernel fused CE/RMSNorm when installed and matching ``model_key``."""
    try:
        import liger_kernel.transformers as lkt  # type: ignore[import-not-found]
    except ImportError:
        return None
    candidates = {
        "qwen3_vl_8b": ("apply_liger_kernel_to_qwen3_vl", "apply_liger_kernel_to_qwen2_5_vl"),
        "qwen3_vl_32b": ("apply_liger_kernel_to_qwen3_vl",),
        "qwen3_vl_30b_a3b": ("apply_liger_kernel_to_qwen3_vl_moe", "apply_liger_kernel_to_qwen3_vl"),
        "qwen35_9b": ("apply_liger_kernel_to_qwen3_5",),
        "qwen35_27b": ("apply_liger_kernel_to_qwen3_5",),
        "qwen38_27b": ("apply_liger_kernel_to_qwen3_5",),
        "gemma4_31b": ("apply_liger_kernel_to_gemma4",),
        "gemma4_31b_qat": ("apply_liger_kernel_to_gemma4",),
    }.get(model_key, ())
    for fn_name in candidates:
        fn = getattr(lkt, fn_name, None)
        if callable(fn):
            try:
                fn()
                return fn_name
            except Exception:  # noqa: BLE001
                continue
    return None


def compute_checkpoint_schedule(n_examples: int, epochs: float, save_every_epochs: float,
                                grad_accum_steps: int) -> list[tuple[int, str]]:
    """Return sorted ``(optimizer_step, tag)`` milestones (e.g. ``epoch_0.5``, ``epoch_1.0``)."""
    if n_examples <= 0 or epochs <= 0 or grad_accum_steps <= 0:
        raise ValueError("n_examples, epochs and grad_accum_steps must be positive")
    total_examples = int(math.ceil(n_examples * epochs))
    total_opt_steps = max(1, math.ceil(total_examples / grad_accum_steps))
    if save_every_epochs <= 0:
        return [(total_opt_steps, f"epoch_{epochs:g}")]

    milestones: dict[int, str] = {}
    k = 1
    while True:
        ep = round(k * save_every_epochs, 4)
        if ep >= epochs - 1e-6:
            milestones[total_opt_steps] = f"epoch_{epochs:g}"
            break
        step = max(1, min(total_opt_steps, int(round((n_examples * ep) / grad_accum_steps))))
        milestones[step] = f"epoch_{ep:g}"
        k += 1
    return sorted(milestones.items())


def find_resume_checkpoint(output_dir: Path, schedule: list[tuple[int, str]]) -> tuple[int, str, Path] | None:
    """Return the latest saved ``(opt_step, tag, ckpt_dir)`` from ``schedule``, or ``None``."""
    output_dir = Path(output_dir)
    for step, tag in reversed(schedule):
        ckpt = output_dir / tag
        if (ckpt / "adapter_config.json").exists():
            return step, tag, ckpt
    return None


def load_sft_metrics(output_dir: Path, max_step: int | None = None) -> list[dict]:
    """Load persisted step metrics from ``sft_metrics.jsonl``, ignoring truncated lines.

    When ``max_step`` is set, only entries with ``step <= max_step`` are returned so
    mid-run resume discards uncheckpointed tail steps from a crashed attempt.
    """
    metrics_path = Path(output_dir) / "sft_metrics.jsonl"
    if not metrics_path.exists():
        return []
    entries: list[dict] = []
    for raw in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        if max_step is not None and item.get("step", 0) > max_step:
            continue
        entries.append(item)
    return entries


def rewrite_sft_metrics(output_dir: Path, entries: list[dict]) -> Path:
    """Atomically overwrite ``sft_metrics.jsonl`` with ``entries``."""
    metrics_path = Path(output_dir) / "sft_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
    metrics_path.write_text(body, encoding="utf-8")
    return metrics_path


def append_sft_metric(output_dir: Path, entry: dict) -> Path:
    """Append and flush a single metric record to ``sft_metrics.jsonl``."""
    metrics_path = Path(output_dir) / "sft_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
    return metrics_path


def write_sft_meta(output_dir: Path, meta: dict) -> Path:
    """Write ``sft_meta.json`` to ``output_dir``."""
    meta_path = Path(output_dir) / "sft_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta_path


def train_qlora_sft(
    train_rows: list[dict],
    media_root: Path,
    output_dir: Path,
    config: SftConfig,
    *,
    eval_rows: list[dict] | None = None,
    log_every_steps: int = 25,
) -> dict:
    """Fine-tune a PEFT LoRA adapter on ``train_rows`` and save 0.5-epoch checkpoints.

    Checkpoints are written to ``output_dir / <tag>`` (e.g. ``epoch_0.5``, ``epoch_1.0``)
    along with ``sft_meta.json``. Existing completed runs with all scheduled checkpoints
    return immediately without retraining.
    """
    import warnings

    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA SFT requires a CUDA GPU (Colab Pro A100 / L4).")
    if eval_rows is not None:
        validate_no_split_leakage(train_rows, eval_rows)

    spec = MODEL_PRESETS[config.model_key]
    if spec.loader != "auto_vlm":
        raise ValueError(f"SFT supports auto_vlm presets (Qwen3-VL / Qwen3.5), got {config.model_key!r}")

    rows = [r for r in train_rows if str(r.get("answer", "")).strip()]
    if config.max_examples:
        rows = rows[:config.max_examples]
    if not rows:
        raise ValueError("no valid train_rows with non-empty answers")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    schedule = compute_checkpoint_schedule(len(rows), config.epochs, config.save_every_epochs, config.grad_accum_steps)
    schedule_map = dict(schedule)
    expected_ckpts = [output_dir / tag for _, tag in schedule]
    if all((p / "adapter_config.json").exists() for p in expected_ckpts):
        print(f"[sft] all {len(expected_ckpts)} checkpoints already exist in {output_dir}; skipping training")
        return {"output_dir": str(output_dir), "checkpoints": [str(p) for p in expected_ckpts],
                "config": asdict(config), "skipped": True}

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    release_models()
    random.seed(config.seed)
    torch.manual_seed(config.seed)

    liger_applied = _try_enable_liger_kernel(config.model_key) if config.use_liger_kernel else None
    if liger_applied:
        print(f"[sft] enabled liger-kernel fused CE/norms via {liger_applied}", flush=True)

    major, minor = torch.cuda.get_device_capability(0)
    dtype_name = select_compute_dtype(major)
    dtype = getattr(torch, dtype_name)
    max_pixels = visual_tokens_to_max_pixels(spec, config.max_visual_tokens)

    quant = None
    if config.quantize_4bit:
        quant_kwargs = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
        if config.skip_visual_4bit:
            quant_kwargs["llm_int8_skip_modules"] = list(VISUAL_SKIP_MODULES)
        quant = transformers.BitsAndBytesConfig(**quant_kwargs)

    major_tf = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = {"dtype": dtype} if major_tf >= (4, 56) else {"torch_dtype": dtype}
    # Pin explicitly to cuda:0 so accelerate never silently offloads 4-bit layers to CPU.
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        spec.model_id, device_map={"": 0}, quantization_config=quant, attn_implementation="sdpa", **dtype_kw)
    offloaded = [k for k, v in getattr(model, "hf_device_map", {}).items() if str(v) in ("cpu", "disk")]
    if offloaded:
        raise RuntimeError(f"Model offloaded {len(offloaded)} module(s) to CPU/disk ({offloaded[:3]}); "
                           "restart the Colab session to clear zombie GPU RAM.")
    model.config.use_cache = False

    for param in model.parameters():
        param.requires_grad = False
        # Only 1D norms need fp32 stability; peft's prepare_model_for_kbit_training casts frozen
        # embed_tokens, lm_head, and visual to fp32, wasting ~4.5 GiB and OOMing 22 GiB L4 GPUs.
        if param.ndim == 1 and param.dtype in (torch.float16, torch.bfloat16):
            param.data = param.data.to(torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    resume = find_resume_checkpoint(output_dir, schedule)
    if resume is not None:
        resume_step, resume_tag, resume_ckpt = resume
        model = PeftModel.from_pretrained(model, str(resume_ckpt), is_trainable=True)
        print(f"[sft] loaded existing adapter {resume_tag} (step {resume_step}) for mid-run resume", flush=True)
    else:
        resume_step, resume_tag = 0, None
        lora_cfg = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            use_rslora=config.use_rslora,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(config.target_modules),
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    processor = transformers.AutoProcessor.from_pretrained(spec.model_id, use_fast=True)
    ip = processor.image_processor
    ip_size = getattr(ip, "size", None)
    if hasattr(ip, "max_pixels") or (isinstance(ip_size, dict) and "longest_edge" in ip_size):
        shortest = min(int((ip_size or {}).get("shortest_edge", 65536)), max_pixels)
        if isinstance(ip_size, dict) and "longest_edge" in ip_size:
            ip.size = {"longest_edge": max_pixels, "shortest_edge": shortest}
        for attr, value in (("max_pixels", max_pixels), ("min_pixels", shortest)):
            if hasattr(ip, attr):
                setattr(ip, attr, value)
    pad_id = getattr(processor.tokenizer, "pad_token_id", None)
    think_kw = {"enable_thinking": config.enable_thinking} if spec.supports_thinking else {}
    # Extract exact assistant-start token sequence once so each training step encodes the image only ONCE.
    probe_user = [{"role": "user", "content": [{"type": "text", "text": "X"}]}]
    txt_no_gen = processor.apply_chat_template(probe_user, add_generation_prompt=False, tokenize=False, **think_kw)
    txt_with_gen = processor.apply_chat_template(probe_user, add_generation_prompt=True, tokenize=False, **think_kw)
    marker_str = txt_with_gen[len(txt_no_gen):] if txt_with_gen.startswith(txt_no_gen) else ""
    marker_ids = processor.tokenizer.encode(marker_str, add_special_tokens=False) if marker_str else []

    total_examples = int(math.ceil(len(rows) * config.epochs))
    total_opt_steps = schedule[-1][0]
    warmup_steps = max(1, int(total_opt_steps * config.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=config.learning_rate,
                                             weight_decay=config.weight_decay)
    except Exception:  # noqa: BLE001
        optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = transformers.get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    if resume_step > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(resume_step):
                scheduler.step()

    # Build deterministic shuffled epoch order across ceil(epochs) passes.
    rng = random.Random(config.seed)
    stream: list[dict] = []
    for _ in range(int(math.ceil(config.epochs))):
        ep_rows = list(rows)
        rng.shuffle(ep_rows)
        stream.extend(ep_rows)
    stream = stream[:total_examples]
    skip_examples = min(len(stream), resume_step * config.grad_accum_steps)
    if skip_examples > 0:
        stream = stream[skip_examples:]

    lora_scale = (config.lora_alpha / math.sqrt(config.lora_r)) if config.use_rslora else (config.lora_alpha / config.lora_r)
    lora_mode = "rs" if config.use_rslora else "std"
    resume_msg = f" | RESUME from {resume_tag} (step {resume_step}, skipped {skip_examples}/{total_examples} ex)" if resume_step else ""
    print(f"[sft] {spec.model_id} | {len(rows)} rows x {config.epochs:g} ep = {total_examples} ex "
          f"({total_opt_steps} opt steps, accum={config.grad_accum_steps}) | dtype={dtype_name} | "
          f"4bit={config.quantize_4bit} | lora=r{config.lora_r}/a{config.lora_alpha}({lora_mode},s={lora_scale:.2f}) | "
          f"cap={config.max_visual_tokens} vt | schedule={schedule}{resume_msg}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    media_root = Path(media_root)
    opt_step = resume_step
    accum_count = 0
    skipped_items = 0
    running_loss = 0.0
    loss_count = 0
    loss_history = load_sft_metrics(output_dir, max_step=resume_step) if resume_step > 0 else []
    if resume_step > 0 and (loss_history or (output_dir / "sft_metrics.jsonl").exists()):
        rewrite_sft_metrics(output_dir, loss_history)
    saved_ckpts: list[str] = [str(output_dir / tag) for step, tag in schedule
                              if step <= resume_step and (output_dir / tag / "adapter_config.json").exists()]
    t_start = time.perf_counter()
    prefetch_depth = 4
    device_name = torch.cuda.get_device_name(0)

    def _build_meta(status: str) -> dict:
        return {
            "status": status,
            "config": asdict(config),
            "model_id": spec.model_id,
            "dtype": dtype_name,
            "device": device_name,
            "n_train_rows": len(rows),
            "total_opt_steps": opt_step,
            "target_opt_steps": total_opt_steps,
            "skipped_items": skipped_items,
            "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
            "checkpoints": list(saved_ckpts),
            "loss_history": list(loss_history),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    write_sft_meta(output_dir, _build_meta("running"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(load_image_clean, media_root / r["image"]) for r in stream[:prefetch_depth]]
        for idx, row in enumerate(stream, 1):
            fut = pending.pop(0)
            nxt = idx - 1 + prefetch_depth
            if nxt < len(stream):
                pending.append(pool.submit(load_image_clean, media_root / stream[nxt]["image"]))
            try:
                image = fut.result()
                prompt_msgs, full_msgs = build_sft_messages(row["question"], row["answer"], config.prompt_preset)
                full_txt = processor.apply_chat_template(full_msgs, add_generation_prompt=False, tokenize=False, **think_kw)
                full_in = processor(text=[full_txt], images=[image], return_tensors="pt")
                full_ids = full_in["input_ids"][0].tolist()
                labels_list = mask_labels_from_response_marker(full_ids, marker_ids, pad_token_id=pad_id)
                if labels_list is None:
                    # Fallback to two-pass prefix masking if a chat template has no clean assistant marker.
                    prompt_txt = processor.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False, **think_kw)
                    prompt_in = processor(text=[prompt_txt], images=[image], return_tensors="pt")
                    labels_list = mask_prompt_labels(full_ids, prompt_in["input_ids"][0].tolist(), pad_token_id=pad_id)
                    del prompt_in
                full_in = {k: v.to(model.device) for k, v in full_in.items()}
                if "pixel_values" in full_in:
                    full_in["pixel_values"] = full_in["pixel_values"].to(dtype)
                full_in["labels"] = torch.tensor([labels_list], dtype=torch.long, device=model.device)

                with torch.amp.autocast("cuda", dtype=dtype):
                    loss = model(**full_in).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss {float(loss.item())}")
                (loss / config.grad_accum_steps).backward()
                running_loss += float(loss.item())
                loss_count += 1
                accum_count += 1
                del full_in, loss
            except Exception as exc:  # noqa: BLE001
                skipped_items += 1
                print(f"  [sft skip #{skipped_items}] id={str(row['id'])[:12]}: {type(exc).__name__}: {str(exc)[:180]}")
                torch.cuda.empty_cache()

            is_last = idx == len(stream)
            if accum_count >= config.grad_accum_steps or (is_last and accum_count > 0):
                torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                accum_count = 0

                if opt_step % log_every_steps == 0 or opt_step == resume_step + 1 or opt_step in schedule_map:
                    avg_loss = running_loss / max(1, loss_count)
                    elapsed_min = (time.perf_counter() - t_start) / 60.0
                    steps_this_session = max(1, opt_step - resume_step)
                    eta_min = elapsed_min * max(0, total_opt_steps - opt_step) / steps_this_session
                    lr_now = scheduler.get_last_lr()[0]
                    print(f"  step {opt_step:4d}/{total_opt_steps} | loss={avg_loss:.4f} | lr={lr_now:.2e} | "
                          f"elapsed={elapsed_min:.1f}m eta={eta_min:.1f}m | skipped={skipped_items}", flush=True)
                    entry = {
                        "step": opt_step,
                        "loss": round(avg_loss, 5),
                        "lr": lr_now,
                        "elapsed_min": round(elapsed_min, 2),
                        "eta_min": round(eta_min, 2),
                        "skipped": skipped_items,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    if opt_step in schedule_map:
                        entry["checkpoint"] = schedule_map[opt_step]
                    loss_history.append(entry)
                    append_sft_metric(output_dir, entry)
                    running_loss, loss_count = 0.0, 0

                if opt_step in schedule_map:
                    tag = schedule_map[opt_step]
                    ckpt_dir = output_dir / tag
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(ckpt_dir)
                    saved_ckpts.append(str(ckpt_dir))
                    write_sft_meta(output_dir, _build_meta("running"))
                    print(f"[sft] saved adapter checkpoint -> {ckpt_dir}", flush=True)

    meta = _build_meta("completed")
    write_sft_meta(output_dir, meta)
    del model, optimizer, scheduler
    release_models()
    return meta
