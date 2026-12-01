# ADR 0002 — T4/L4-First VRAM & Throughput Optimization Policy

- **Date:** 2026-12-01
- **Status:** Accepted (settled in Architecture Grill Rounds 1–2)
- **Context:** Active `qa_turkey_tr` pipeline runs primarily on **Colab T4 (`15.0 GiB`, `sm_75`)** and **Colab Pro L4 (`22.0 GiB` usable, `sm_89`)**, with occasional bursts to A100/G4/Heron. Training `Qwen3-VL-8B` QLoRA on 9,868 rows took ~2 h/epoch on L4 and `run2g` inference took ~2.6 s/item on T4. Every optimization must preserve or strictly improve `mmBERT-base` L17 BERTScore-F1.

## Decisions

1. **Sequencing gate — accuracy-invariant speedups first, no premature optimizer changes (Q1 = A):**
   - Measure existing Drive-saved `epoch_0.5` and `epoch_1` QLoRA adapters on `dev330` before altering optimization dynamics (`use_rslora`, `LoRA+`, LR, or micro-batching).
   - **Kill / trigger criterion:** only retune SFT optimizer hyperparameters (`rslora` / LR / schedule) if `epoch_1` scores `< 0.82` on `dev330` or shows clear underfitting/overfitting in its per-stratum breakdown.

2. **Inference throughput — throttled cache flush, 2-thread image prefetch, and opt-in left-padded batching (Q2 = A, Q5 = A):**
   - Replace per-item `torch.cuda.empty_cache()` with periodic flushing (every 50 items or on OOM) and overlap PIL EXIF/RGB decoding with GPU compute via a 2-thread prefetch window.
   - Add opt-in left-padded `batch_size >= 1` (default `1`) for `auto_vlm` models with automatic per-chunk OOM fallback to `batch_size = 1`.
   - Record `"batch_size"` on every checkpoint record for paper provenance, but **exclude `"batch_size"` from `_CONFIG_KEYS`** so a verified `bs=1` `dev330` checkpoint can seamlessly seed `dev998` at `bs=2–4`.
   - Defer a separate `vLLM` runner (`FP8`) until running `27B–31B` sweeps on A100 / G4 / Heron.
   - **Kill criterion:** disable `batch_size > 1` on a model/GPU pair if 25-item `dev330` F1 drifts `> 0.003` from `bs=1` or triggers OOM fallback on `> 5%` of batches.

3. **T4/L4-first quantization policy (Q3 = A):**
   - Standardize on **`bitsandbytes` 4-bit NF4 with `skip_visual_4bit=True`** (`visual`, `vision_tower`, and `lm_head` kept in `fp16`/`bf16`) as the universal local quantizer for T4 (`8B–9B`) and L4 (`Qwen3.8-27B` @ ~17 GB weights / `1024 vt`).
   - Permit **official vendor multilingual QAT** checkpoints (`google/gemma-4-31B-it-qat-w4a16-ct`, ~17 GB on L4) that avoid English-only post-hoc calibration skew.
   - Reserve **official `FP8`** (`Qwen/Qwen3.8-27B-FP8`, ~28 GB) strictly for A100-40GB / G4-96GB / Heron.
   - Reject unverified community English-calibrated `AWQ`/`GPTQ` checkpoints due to Turkish diacritic and OCR degradation risk and QLoRA incompatibility.
   - **Kill criterion:** if `Qwen3.8-27B` NF4 OOMs on L4 (`22.0 GiB`) even at `768 vt`, drop 27B from L4 and run it exclusively on A100 / G4 / Heron or via hosted open-weight API (`api_runner.py`).

4. **SFT trainer architecture — keep custom `sft.py` as canon, defer `Unsloth` (Q4 = A):**
   - Keep [`src/mmcqa_tr/sft.py`](../../src/mmcqa_tr/sft.py) as the canonical trainer (deterministic, mid-run resumable, zero monkey-patch breakage across `transformers 4.57` and `5.x`).
   - Add accuracy-invariant speed/VRAM upgrades: **single-pass `processor(images=...)`** (locating the assistant response marker in `input_ids` instead of re-encoding every image twice), **2-thread image prefetch**, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` hint, and **optional `liger-kernel` fused linear cross-entropy** (auto-fallback to PyTorch CE when absent/unsupported).
   - **Kill / trigger criterion:** adopt `Unsloth` (`FastVisionModel`) only if `sft.py` + `liger-kernel` OOMs when QLoRA-training `27B` on our available GPU.
