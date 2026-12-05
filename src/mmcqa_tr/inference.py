"""Model presets and the resumable VLM inference runner.

``torch``, ``transformers``, ``bitsandbytes`` and ``qwen_omni_utils`` are imported only
inside ``load_backend`` and the backend methods, so this module imports on a Mac
without GPU wheels.

Resolution budgets are given in *visual tokens* (merged patches), not raw pixels:
Qwen2.5-Omni merges 2x2 14-px patches (28x28 px per token), Qwen3-VL / Qwen3.5 merge
2x2 16-px patches (32x32 px per token), so ``512*28*28`` pixels means a different
token budget on each family (plan-review A3). Every item logs ``image_grid_thw`` and
the run raises if the cap was not applied.
"""

from __future__ import annotations

import dataclasses
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .checkpoint import append_checkpoint_record, load_checkpoint_jsonl
from .data import load_image_clean
from .postprocess import clean_tr_answer, strip_think
from .prompts import FEW_SHOT_PRESETS, OMNI_SYSTEM, is_ocr_routed_zero_shot, prompt_parts

FALLBACK_MAX_NEW_TOKENS = 32
DEFAULT_MAX_RETRIES = 2
EMPTY_CACHE_EVERY = 50
VISUAL_SKIP_MODULES = ("visual", "vision_tower", "lm_head")
_CONFIG_KEYS = (
    "model_key",
    "prompt_preset",
    "max_visual_tokens",
    "quantize_4bit",
    "skip_visual_4bit",
    "adapter_path",
    "enable_thinking",
    "max_new_tokens",
    "few_shot_ids",
    "retriever_id",
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    patch_px: int                # pixels per side of one merged visual token
    default_visual_tokens: int
    high_res_visual_tokens: int
    loader: str                  # "qwen25_omni" | "auto_vlm"
    supports_thinking: bool


MODEL_PRESETS: dict[str, ModelSpec] = {
    "qwen25_omni_3b": ModelSpec("Qwen/Qwen2.5-Omni-3B", 28, 512, 1024, "qwen25_omni", False),
    # default Colab T4 / L4 SFT specialist
    "qwen3_vl_8b": ModelSpec("Qwen/Qwen3-VL-8B-Instruct", 32, 512, 1280, "auto_vlm", False),
    # transformers 4.57.6 fallback large models (superseded by qwen38_27b when transformers>=5.0)
    "qwen3_vl_30b_a3b": ModelSpec("Qwen/Qwen3-VL-30B-A3B-Instruct", 32, 768, 1536, "auto_vlm", False),
    "qwen3_vl_32b": ModelSpec("Qwen/Qwen3-VL-32B-Instruct", 32, 768, 1536, "auto_vlm", False),
    # transformers >= 5.0 (Cell 2b / Cell 8 isolated scorer venv)
    "qwen35_9b": ModelSpec("Qwen/Qwen3.5-9B", 32, 512, 1280, "auto_vlm", True),
    "qwen35_27b": ModelSpec("Qwen/Qwen3.5-27B", 32, 768, 1536, "auto_vlm", True),
    "qwen35_35b_a3b": ModelSpec("Qwen/Qwen3.5-35B-A3B", 32, 768, 1536, "auto_vlm", True),
    # Late-2026 SOTA open-weight local VLMs (transformers >= 5.0)
    "qwen38_27b": ModelSpec("Qwen/Qwen3.8-27B", 32, 768, 1536, "auto_vlm", True),
    "gemma4_31b": ModelSpec("google/gemma-4-31B-it", 32, 768, 1536, "auto_vlm", False),
    # Official Google multilingual QAT W4A16 (~17 GB VRAM; fits L4-24GB with zero English-calibration skew)
    "gemma4_31b_qat": ModelSpec("google/gemma-4-31B-it-qat-w4a16-ct", 32, 768, 1280, "auto_vlm", False),
    "gemma4_26b_a4b": ModelSpec("google/gemma-4-26B-A4B-it", 32, 768, 1536, "auto_vlm", False),
}


def visual_tokens_to_max_pixels(spec: ModelSpec, max_visual_tokens: int) -> int:
    """Pixel cap that yields at most ``max_visual_tokens`` merged tokens for ``spec``."""
    return max_visual_tokens * spec.patch_px ** 2


def visual_tokens_from_grid(grid_thw: list[list[int]], merge_size: int = 2) -> int:
    """Merged visual tokens implied by ``image_grid_thw`` (``t*h*w / merge_size**2`` per image)."""
    return sum(t * h * w // merge_size ** 2 for t, h, w in grid_thw)


def select_compute_dtype(major_cc: int | None, *, force_fp16_on_turing: bool = True) -> str:
    """``float16`` on pre-Ampere GPUs (T4 is sm_75), ``bfloat16`` on Ampere+, ``float32`` on CPU.

    ``force_fp16_on_turing=False`` reproduces the official code, which picks bf16 whenever
    ``torch.cuda.is_bf16_supported()`` is true, even where bf16 is only emulated.
    """
    if major_cc is None:
        return "float32"
    if major_cc < 8 and force_fp16_on_turing:
        return "float16"
    return "bfloat16"


def gpu_sprint_profile(gpu_mem_gb: float, compute_capability: tuple[int, int]) -> dict:
    """Auto-select safe Stage 1 models, visual token budget, and SFT defaults for the attached GPU.

    Tiers:
    - ``>= 70 GB`` (A100-80GB / G4-96GB Blackwell): both 30B-A3B & 32B @ 1536 vt; 8B pure bf16 LoRA.
    - ``35–69 GB`` (A100-40GB): both 30B-A3B & 32B @ 1536 vt; 8B QLoRA @ 1024 vt.
    - ``20–34 GB`` (L4-24GB): fast 30B-A3B MoE @ 1024 vt (skips dense 32B OOM cliff); 8B QLoRA @ 768 vt.
    - ``< 20 GB`` (T4-16GB): skips 30B/32B Stage 1; 8B QLoRA @ 512 vt.
    """
    dtype = select_compute_dtype(compute_capability[0])
    if gpu_mem_gb >= 70.0:
        return {
            "tier": "large_gpu_80gb_plus",
            "dtype": dtype,
            "stage1_models": ["qwen3_vl_30b_a3b", "qwen3_vl_32b"],
            "high_res_vt": 1536,
            "sft_model_key": "qwen3_vl_8b",
            "eval_vt_8b": 1280,
        }
    if gpu_mem_gb >= 35.0:
        return {
            "tier": "a100_40gb",
            "dtype": dtype,
            "stage1_models": ["qwen3_vl_30b_a3b", "qwen3_vl_32b"],
            "high_res_vt": 1536,
            "sft_model_key": "qwen3_vl_8b",
            "eval_vt_8b": 1280,
        }
    if gpu_mem_gb >= 20.0:
        return {
            "tier": "l4_24gb",
            "dtype": dtype,
            "stage1_models": [],  # 30B-A3B MoE fused experts + 32B exceed L4's 22.0 GiB usable VRAM
            "high_res_vt": 1280,
            "sft_model_key": "qwen3_vl_8b",
            "eval_vt_8b": 1280,
        }
    return {
        "tier": "t4_16gb",
        "dtype": dtype,
        "stage1_models": [],
        "high_res_vt": 1280,
        "sft_model_key": "qwen3_vl_8b",
        "eval_vt_8b": 1280,
    }


# ----------------------------------------------------------------------------- GPU backend (lazy imports)
_MODEL_CACHE: dict[tuple, tuple] = {}


def _library_versions() -> dict:
    from importlib import metadata

    versions = {}
    for dist in ("torch", "transformers", "bitsandbytes", "accelerate", "qwen-omni-utils"):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


class _Backend:
    def __init__(self, spec: ModelSpec, model, processor, dtype_name: str, device_info: dict):
        self.spec, self.model, self.processor = spec, model, processor
        self.dtype_name, self.device_info = dtype_name, device_info
        self.merge_size = int(getattr(processor.image_processor, "merge_size", 2))
        self._gen_count = 0

    def info(self) -> dict:
        return {**_library_versions(), "dtype": self.dtype_name, "model_id": self.spec.model_id,
                "loader": self.spec.loader, **self.device_info}

    def _maybe_empty_cache(self, *, force: bool = False) -> None:
        import torch

        self._gen_count += 1
        if force or (self._gen_count % EMPTY_CACHE_EVERY == 0):
            torch.cuda.empty_cache()

    def generate(self, image, parts: list[str], *, enable_thinking: bool, max_new_tokens: int):
        import torch

        content = [{"type": "image", "image": image}] + [{"type": "text", "text": t} for t in parts]
        with torch.no_grad():
            if self.spec.loader == "qwen25_omni":
                from qwen_omni_utils import process_mm_info

                conversation = [{"role": "system", "content": [{"type": "text", "text": OMNI_SYSTEM}]},
                                {"role": "user", "content": content}]
                text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
                audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
                inputs = self.processor(text=text, audio=audios, images=images, videos=videos,
                                        return_tensors="pt", padding=True, use_audio_in_video=False)
                inputs = inputs.to(self.model.device).to(self.model.dtype)  # casts float tensors only
            else:
                messages = [{"role": "user", "content": [{"type": "image"}] + content[1:]}]
                kwargs = {"enable_thinking": enable_thinking} if self.spec.supports_thinking else {}
                text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                          **kwargs)
                inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True)
                inputs = inputs.to(self.model.device)
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, self.dtype_name))
            grid = inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
            out = self.processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0]
        del inputs, generated
        self._maybe_empty_cache()
        return out, grid

    def generate_batch(self, images: list, parts_list: list[list[str]], *, enable_thinking: bool, max_new_tokens: int):
        """Left-padded batched greedy decoding for ``auto_vlm`` models (ADR 0002)."""
        import torch

        if self.spec.loader == "qwen25_omni" or len(images) == 1:
            return [self.generate(img, parts, enable_thinking=enable_thinking, max_new_tokens=max_new_tokens)
                    for img, parts in zip(images, parts_list)]
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id
        kwargs = {"enable_thinking": enable_thinking} if self.spec.supports_thinking else {}
        texts = []
        for parts in parts_list:
            messages = [{"role": "user", "content": [{"type": "image"}] + [{"type": "text", "text": t} for t in parts]}]
            texts.append(self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs))
        with torch.no_grad():
            inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
            inputs = inputs.to(self.model.device)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, self.dtype_name))
            raw_grid = inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None
            prompt_len = inputs["input_ids"].shape[1]
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
            outs = self.processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)
        del inputs, generated
        self._maybe_empty_cache()
        grids = ([[g] for g in raw_grid] if (raw_grid is not None and len(raw_grid) == len(images))
                 else [raw_grid for _ in images])
        return list(zip(outs, grids))


def _first_int(*vals: int | None, default: int = 65536) -> int:
    for v in vals:
        if v is not None:
            return int(v)
    return default


def configure_image_processor_cap(processor, max_pixels: int) -> None:
    """Cap ``processor.image_processor`` pixel bounds across transformers 4.x dicts and 5.x ``SizeDict``."""
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    ip_size = getattr(ip, "size", None)
    if isinstance(ip_size, dict):
        shortest = min(_first_int(ip_size.get("shortest_edge"), ip_size.get("min_pixels")), max_pixels)
        updated = dict(ip_size)
        if "longest_edge" in updated:
            updated["longest_edge"] = max_pixels
            updated["shortest_edge"] = shortest
        if "max_pixels" in updated:
            updated["max_pixels"] = max_pixels
            updated["min_pixels"] = shortest
        ip.size = updated
    elif ip_size is not None and (
        getattr(ip_size, "longest_edge", None) is not None or getattr(ip_size, "max_pixels", None) is not None
    ):
        shortest = min(_first_int(getattr(ip_size, "shortest_edge", None), getattr(ip_size, "min_pixels", None)),
                       max_pixels)
        changes = {}
        if getattr(ip_size, "longest_edge", None) is not None:
            changes["longest_edge"] = max_pixels
            changes["shortest_edge"] = shortest
        if getattr(ip_size, "max_pixels", None) is not None:
            changes["max_pixels"] = max_pixels
            changes["min_pixels"] = shortest
        if dataclasses.is_dataclass(ip_size):
            ip.size = dataclasses.replace(ip_size, **changes)
        else:
            for k, v in changes.items():
                setattr(ip_size, k, v)
    else:
        shortest = min(_first_int(getattr(ip, "min_pixels", None)), max_pixels)

    for attr, value in (("max_pixels", max_pixels), ("min_pixels", shortest)):
        if hasattr(ip, attr):
            setattr(ip, attr, value)


def load_backend(spec: ModelSpec, *, max_visual_tokens: int, quantize_4bit: bool,
                 skip_visual_4bit: bool = True, adapter_path: str | Path | None = None) -> _Backend:
    """Load (or reuse) the model (optionally with a PEFT LoRA adapter) capped at ``max_visual_tokens``."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU. Runtime -> Change runtime type -> T4/L4/A100 GPU.")
    major, minor = torch.cuda.get_device_capability(0)
    dtype_name = select_compute_dtype(major)
    dtype = getattr(torch, dtype_name)
    prequantized = any(tag in spec.model_id.lower() for tag in ("-qat-", "-fp8", "-w4a16", "-ct"))
    use_bnb_4bit = quantize_4bit and not prequantized
    adapter_key = str(Path(adapter_path).resolve()) if adapter_path else None
    device_info = {"device": torch.cuda.get_device_name(0), "compute_capability": [major, minor],
                   "bf16_supported_reported": bool(torch.cuda.is_bf16_supported()),
                   "quantize_4bit": use_bnb_4bit, "skip_visual_4bit": skip_visual_4bit,
                   "adapter_path": adapter_key}
    max_pixels = visual_tokens_to_max_pixels(spec, max_visual_tokens)

    key = (spec.model_id, use_bnb_4bit, skip_visual_4bit, dtype_name, adapter_key)
    if key not in _MODEL_CACHE:
        release_models()
        quant = None
        if use_bnb_4bit:
            quant_kwargs = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
            if skip_visual_4bit:
                quant_kwargs["llm_int8_skip_modules"] = list(VISUAL_SKIP_MODULES)
            quant = transformers.BitsAndBytesConfig(**quant_kwargs)
        major_tf = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kw = {"dtype": dtype} if major_tf >= (4, 56) else {"torch_dtype": dtype}
        common = dict(device_map="auto", quantization_config=quant, attn_implementation="sdpa", **dtype_kw)
        if spec.loader == "qwen25_omni":
            # the thinker alone produces text; this skips the speech decoder (official notebook cell 8)
            model = transformers.Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(spec.model_id, **common)
        else:
            model = transformers.AutoModelForImageTextToText.from_pretrained(spec.model_id, **common)
        offloaded = [k for k, v in getattr(model, "hf_device_map", {}).items() if str(v) in ("cpu", "disk")]
        if offloaded:
            raise RuntimeError(f"{spec.model_id} offloaded {len(offloaded)} module(s) to CPU/disk ({offloaded[:3]}); "
                               "model exceeds available GPU VRAM or zombie VRAM needs a session restart.")
        if adapter_key is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_key)
        model.eval()
        _MODEL_CACHE[key] = (model,)
    (model,) = _MODEL_CACHE[key]

    if spec.loader == "qwen25_omni":
        processor = transformers.Qwen2_5OmniProcessor.from_pretrained(
            spec.model_id, max_pixels=max_pixels, use_fast=True)
    else:
        processor = transformers.AutoProcessor.from_pretrained(spec.model_id, use_fast=True)
        configure_image_processor_cap(processor, max_pixels)
    vis_mode = f"skip={list(VISUAL_SKIP_MODULES)}" if (quantize_4bit and skip_visual_4bit) else f"4bit={quantize_4bit}"
    adp_tag = f" | adapter={Path(adapter_key).name}" if adapter_key else ""
    print(f"[inference] {spec.model_id}{adp_tag} | dtype {dtype_name} | cc {major}.{minor} | {vis_mode} | "
          f"bf16_supported() reports {device_info['bf16_supported_reported']} | "
          f"cap {max_visual_tokens} visual tokens = {max_pixels} px")
    return _Backend(spec, model, processor, dtype_name, device_info)


def release_models() -> None:
    """Drop cached models and free GPU memory (call before switching model families)."""
    _MODEL_CACHE.clear()
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ----------------------------------------------------------------------------- runner
def is_degenerate_answer(text: str) -> bool:
    """True when an answer is empty or contains no alphanumeric characters (e.g. '!!!!')."""
    s = (text or "").strip()
    return not s or not any(ch.isalnum() for ch in s)


def _needs_run(record: dict | None, *, max_retries: int = DEFAULT_MAX_RETRIES) -> bool:
    if record is None:
        return True
    failed = bool(record.get("error")) or not str(record.get("raw_answer", "")).strip()
    if not failed:
        return False
    return int(record.get("attempts", 1)) < max_retries


def _write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_experiment(rows: list[dict], media_root: Path, out_jsonl: Path, *, model_key: str, prompt_preset: str,
                   max_visual_tokens: int, quantize_4bit: bool = True, skip_visual_4bit: bool = True,
                   adapter_path: str | Path | None = None, max_new_tokens: int = 32,
                   enable_thinking: bool = False, few_shot: list[dict] | None = None,
                   few_shot_retriever=None, few_shot_k: int = 4, limit: int | None = None,
                   kill_sec_per_item: float | None = None, max_retries: int = DEFAULT_MAX_RETRIES,
                   batch_size: int = 1) -> dict:
    """Answer ``rows`` (first ``limit``), appending one checkpoint record per item.

    Resumes from ``out_jsonl`` (retrying errored or empty items up to ``max_retries``
    total attempts so a deterministic failure cannot block export forever) and refuses to
    mix a different config into an existing checkpoint. Pass either static ``few_shot``
    exemplars or a per-item ``few_shot_retriever`` (e.g. ``QuestionTemplateRetriever``)
    for few-shot presets. ``batch_size`` is logged per record for provenance but excluded
    from ``_CONFIG_KEYS`` (ADR 0002), and batched chunks automatically fall back to
    ``batch_size=1`` on OOM.
    """
    spec = MODEL_PRESETS[model_key]
    if enable_thinking and not spec.supports_thinking:
        raise ValueError(f"{model_key} is not a thinking model; enable_thinking must be False")
    if max_visual_tokens <= 0:
        raise ValueError("max_visual_tokens must be positive")
    if max_retries <= 0:
        raise ValueError("max_retries must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if few_shot and few_shot_retriever is not None:
        raise ValueError("pass either static few_shot or few_shot_retriever, not both")
    few_shot_ids = [str(r["id"]) for r in few_shot or []]
    retriever_id = f"{few_shot_retriever.fingerprint}:k={few_shot_k}" if few_shot_retriever is not None else None
    adapter_str = str(Path(adapter_path).resolve()) if adapter_path else None
    config = {
        "model_key": model_key,
        "prompt_preset": prompt_preset,
        "max_visual_tokens": max_visual_tokens,
        "quantize_4bit": quantize_4bit,
        "skip_visual_4bit": skip_visual_4bit,
        "adapter_path": adapter_str,
        "enable_thinking": enable_thinking,
        "max_new_tokens": max_new_tokens,
        "few_shot_ids": few_shot_ids,
        "retriever_id": retriever_id,
    }
    selected = rows[:limit] if limit else list(rows)
    if prompt_preset in FEW_SHOT_PRESETS and not few_shot and few_shot_retriever is None:
        raise ValueError(f"preset {prompt_preset!r} needs few_shot exemplars or few_shot_retriever")
    if selected:
        probe_row = next((r for r in selected if not is_ocr_routed_zero_shot(r["question"], prompt_preset)), selected[0])
        if is_ocr_routed_zero_shot(probe_row["question"], prompt_preset):
            probe_shots = None
        else:
            probe_shots = (few_shot_retriever.retrieve(probe_row, k=few_shot_k)
                           if few_shot_retriever is not None else few_shot)
        prompt_parts(probe_row["question"], prompt_preset, few_shot=probe_shots)  # fail fast on a bad preset

    out_jsonl, media_root = Path(out_jsonl), Path(media_root)
    done, dropped = load_checkpoint_jsonl(out_jsonl)
    for rec in done.values():
        def _rec_val(k: str):
            if k in rec:
                return rec[k]
            if k == "skip_visual_4bit":
                return False
            if k == "adapter_path":
                return None
            return config[k]
        if any(_rec_val(k) != config[k] for k in _CONFIG_KEYS):
            raise ValueError(f"{out_jsonl} holds records from a different config "
                             f"({ {k: _rec_val(k) for k in _CONFIG_KEYS} } vs {config}); use a new file")
    todo = [r for r in selected if _needs_run(done.get(str(r["id"])), max_retries=max_retries)]
    print(f"[run] {out_jsonl.name}: {len(selected) - len(todo)} settled, {len(todo)} to run"
          + (f", {dropped} corrupt lines dropped" if dropped else ""))

    backend = (load_backend(spec, max_visual_tokens=max_visual_tokens, quantize_4bit=quantize_4bit,
                            skip_visual_4bit=skip_visual_4bit, adapter_path=adapter_str) if todo else None)
    seconds: list[float] = []
    killed, diagnostic, max_tokens_seen, n_batch_oom_fallbacks = False, "", 0, 0
    processed = 0

    def _finalize_item(row, raw, grid, error, elapsed, exemplar_ids, ocr_routed, prev_attempts,
                       image, parts, effective_bs):
        nonlocal max_tokens_seen, killed, diagnostic, processed
        truncated = fallback = False
        answer = ""
        if error is None:
            try:
                if spec.supports_thinking:
                    answer, truncated = strip_think(raw)
                    truncated = truncated or (enable_thinking and "</think>" not in raw)
                else:
                    answer = raw.strip()
                if truncated:
                    retry, grid = backend.generate(image, parts, enable_thinking=False,
                                                   max_new_tokens=FALLBACK_MAX_NEW_TOKENS)
                    answer, fallback = strip_think(retry)[0], True
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
                print(f"  [{str(row['id'])[:12]}] {error}")
        tokens = visual_tokens_from_grid(grid, backend.merge_size) if grid else None
        if tokens is not None and tokens > max_visual_tokens:
            raise RuntimeError(f"visual-token cap not applied: image_grid_thw={grid} gives {tokens} tokens "
                               f"> {max_visual_tokens} for {spec.model_id}; fix the processor size settings")
        max_tokens_seen = max(max_tokens_seen, tokens or 0)
        append_checkpoint_record(out_jsonl, {
            "id": str(row["id"]), "raw_output": raw, "raw_answer": answer, "clean_answer": clean_tr_answer(answer),
            "attempts": prev_attempts + 1, "exemplar_ids": exemplar_ids, "ocr_routed": ocr_routed,
            "batch_size": effective_bs, "truncated_think": truncated, "think_fallback": fallback,
            "image_grid_thw": grid, "visual_tokens": tokens, "seconds": round(elapsed, 3), "error": error,
            **config,
        })
        seconds.append(elapsed)
        processed += 1
        if processed % 10 == 0 or processed == len(todo):
            rate = statistics.mean(seconds)
            print(f"  {processed}/{len(todo)}  {rate:.1f} s/item  eta {(len(todo) - processed) * rate / 60:.0f} min",
                  flush=True)
        if kill_sec_per_item is not None:
            if error and "out of memory" in error.lower():
                killed, diagnostic = True, f"killed: CUDA out of memory on item {processed} ({error})"
            timed = seconds[1:]
            if len(timed) >= 2 and statistics.mean(timed) > kill_sec_per_item:
                killed = True
                diagnostic = (f"killed: {statistics.mean(timed):.2f} s/item over {len(timed)} timed items "
                              f"exceeds the {kill_sec_per_item} s/item kill criterion for {spec.model_id}")
            if killed:
                print(f"[run] {diagnostic}")

    if todo:
        prefetch_depth = max(4, batch_size * 2)
        use_batch = batch_size > 1 and spec.loader != "qwen25_omni" and hasattr(backend, "generate_batch")
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(load_image_clean, media_root / r["image"]) for r in todo[:prefetch_depth]]
            cursor = 0
            while cursor < len(todo) and not killed:
                chunk_rows = todo[cursor:cursor + (batch_size if use_batch else 1)]
                chunk_futs = []
                for offset in range(len(chunk_rows)):
                    chunk_futs.append(pending.pop(0))
                    nxt = cursor + offset + prefetch_depth
                    if nxt < len(todo):
                        pending.append(pool.submit(load_image_clean, media_root / todo[nxt]["image"]))
                cursor += len(chunk_rows)

                prepared = []
                for row, fut in zip(chunk_rows, chunk_futs):
                    ocr_routed = is_ocr_routed_zero_shot(row["question"], prompt_preset)
                    prev_attempts = int((done.get(str(row["id"])) or {}).get("attempts", 0))
                    try:
                        image = fut.result()
                        row_shots = (None if ocr_routed else (
                            few_shot_retriever.retrieve(row, k=few_shot_k)
                            if few_shot_retriever is not None else few_shot))
                        exemplar_ids = [str(r["id"]) for r in row_shots or []]
                        parts = prompt_parts(row["question"], prompt_preset, few_shot=row_shots)
                        prepared.append((row, image, parts, exemplar_ids, ocr_routed, prev_attempts, None))
                    except Exception as exc:  # noqa: BLE001
                        err = f"{type(exc).__name__}: {str(exc)[:300]}"
                        print(f"  [{str(row['id'])[:12]}] {err}")
                        prepared.append((row, None, None, [], ocr_routed, prev_attempts, err))

                valid = [item for item in prepared if item[6] is None]
                batch_results: dict[str, tuple[str, list[list[int]] | None, float, int]] = {}
                if use_batch and len(valid) > 1:
                    t0 = time.perf_counter()
                    try:
                        outs = backend.generate_batch(
                            [x[1] for x in valid], [x[2] for x in valid],
                            enable_thinking=enable_thinking, max_new_tokens=max_new_tokens)
                        per_item_s = (time.perf_counter() - t0) / len(valid)
                        for item, (raw, grid) in zip(valid, outs):
                            batch_results[str(item[0]["id"])] = (raw, grid, per_item_s, len(valid))
                    except Exception as exc:  # noqa: BLE001 - fall back cleanly to bs=1 on OOM / batch error
                        n_batch_oom_fallbacks += 1
                        print(f"  [batch fallback #{n_batch_oom_fallbacks} -> bs=1] {type(exc).__name__}: {str(exc)[:180]}",
                              flush=True)
                        if hasattr(backend, "_maybe_empty_cache"):
                            try:
                                backend._maybe_empty_cache(force=True)
                            except Exception:  # noqa: BLE001
                                pass

                for row, image, parts, exemplar_ids, ocr_routed, prev_attempts, prep_err in prepared:
                    if killed:
                        break
                    rid = str(row["id"])
                    if prep_err is not None:
                        _finalize_item(row, "", None, prep_err, 0.0, exemplar_ids, ocr_routed, prev_attempts,
                                       image, parts, 1)
                    elif rid in batch_results:
                        raw, grid, elapsed, eff_bs = batch_results[rid]
                        _finalize_item(row, raw, grid, None, elapsed, exemplar_ids, ocr_routed, prev_attempts,
                                       image, parts, eff_bs)
                    else:
                        t0 = time.perf_counter()
                        raw, grid, err = "", None, None
                        try:
                            raw, grid = backend.generate(image, parts, enable_thinking=enable_thinking,
                                                         max_new_tokens=max_new_tokens)
                        except Exception as exc:  # noqa: BLE001
                            err = f"{type(exc).__name__}: {str(exc)[:300]}"
                            print(f"  [{rid[:12]}] {err}")
                        _finalize_item(row, raw, grid, err, time.perf_counter() - t0, exemplar_ids, ocr_routed,
                                       prev_attempts, image, parts, 1)

    records, _ = load_checkpoint_jsonl(out_jsonl)
    selected_ids = {str(r["id"]) for r in selected}
    records = {k: v for k, v in records.items() if k in selected_ids}
    item_secs = [float(r["seconds"]) for r in records.values() if r.get("seconds") is not None]
    sec_per_item = statistics.median(item_secs) if item_secs else None
    n_done = sum(1 for r in records.values() if not r.get("error") and str(r.get("raw_answer", "")).strip())
    n_settled = sum(1 for r in records.values() if not _needs_run(r, max_retries=max_retries))
    n_degenerate = sum(1 for r in records.values() if is_degenerate_answer(r.get("clean_answer", "")))
    degenerate_rate = round(n_degenerate / len(records), 4) if records else 0.0
    meta = {
        **config, "model_id": spec.model_id, "spec": asdict(spec), "batch_size": batch_size,
        "n_batch_oom_fallbacks": n_batch_oom_fallbacks,
        "max_pixels": visual_tokens_to_max_pixels(spec, max_visual_tokens), "n_selected": len(selected),
        "n_done": n_done, "n_settled": n_settled, "n_new": len(seconds), "max_retries": max_retries,
        "n_errors": sum(1 for r in records.values() if r.get("error")),
        "n_degenerate": n_degenerate, "degenerate_rate": degenerate_rate,
        "n_think_fallback": sum(1 for r in records.values() if r.get("think_fallback")),
        "max_visual_tokens_seen": max([r.get("visual_tokens") or 0 for r in records.values()] + [max_tokens_seen]),
        "sec_per_item_median": sec_per_item, "killed": killed, "diagnostic": diagnostic,
        "projected_hours": {str(n): (round(n * sec_per_item / 3600, 2) if sec_per_item else None)
                            for n in (330, 998, 985)},
        "backend": backend.info() if backend else None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_meta(out_jsonl.with_suffix(".meta.json"), meta)
    return {**meta, "records": records}

