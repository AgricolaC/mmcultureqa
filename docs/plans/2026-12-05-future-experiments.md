# Future Experiments — `qa_turkey_tr` (`MALTO`)

## Current Baseline & Error Analysis (as of 2026-12-05)

- **Leaderboard (`devtest`, `n=985`):** Rank 5 (`MALTO`) — `BERTScore-F1: 0.8244`, `BLEU: 44.3327`, `ROUGE-L: 0.5730` (vs Rank 1 `AugsburgMMQA`: `0.8720 / 56.3553 / 0.6957`).
- **Checkpoint evaluated:** `final_s2_qwen3_vl_8b_epoch_2_zs` (`qwen3_vl_8b`, `lora_r=16`, `lora_alpha=32`, `epochs=2.0`, zero-shot `vlmeval_en_tr`).
- **Local `HELD-OUT 668` breakdown (`49.1%` CI-EM, `59.1%` Token-F1):**
  - `multi_word` (`n=192`): `30.7%` CI-EM — under-specified phrases and synonym/word-order drift.
  - `ocr_allcaps` (`n=132`): `50.8%` CI-EM (`76.6%` CharSim) — 25/65 misses have `CharSim >= 0.70` (dropped Turkish diacritics, `I`/`İ` flips, 1–2 char misreads).
  - `integer_count` (`n=124`): `56.5%` CI-EM — 27/54 misses are off-by-1.
  - `short_1word` (`n=220`): `60.0%` CI-EM — semantic/directional confusion and Turkish synonyms.
  - `1280` visual-token cap is not the bottleneck (`>=1200 vt` scored `50.4%` vs `48.3%` for `<1200 vt`).

## In-Flight Run

- **`qwen3_vl_8b` (`r=32, alpha=64, epochs=4.0`)** in `notebooks/qa_turkey_tr_a100_sprint.ipynb` (`SFT_RUN_NAME = sft_qwen3_vl_8b_vlmeval_r32_e4`), screening all 8 checkpoints on `dev330` and validating top 3 (`HELDOUT_VALIDATE_TOP_K = 3`) on `HELD-OUT 668`.

---

## Prioritized Future Experiments

1. **Second Distinct Backbone + Stage 3 `mmBERT` MBR Ensemble**
   - Fine-tune a distinct VLM family (`qwen35_9b` on T4/L4/A100, or `qwen3_vl_32b` / `qwen35_27b` / `qwen35_35b_a3b` / `gemma4_31b_qat` when 40–80 GB GPUs are available).
   - Run `devtest` inference sequentially per model and combine via `src/mmcqa_tr/mbr.py` (`mmBERT-base` L17 consensus) to smooth out `integer_count` off-by-1s, `ocr_allcaps` 1-char slips, and `multi_word` phrasing variance.

2. **OCR-Assisted Prompting / Tool Augmentation**
   - Extract scene text with a lightweight OCR engine (e.g., PaddleOCR or EasyOCR) and append detected text as prompt context during both SFT and inference (especially for OCR questions) to reduce Turkish diacritic drops and 1–2 char misreads.

3. **LoRA-Adapt `visual.merger` (Projector Only; Keep `visual.blocks` Frozen)**
   - Add an opt-in `include_visual_merger: bool = False` option to `src/mmcqa_tr/sft.py` with a `merger`-scoped module filter so `visual.blocks.*.mlp.linear_fc1/linear_fc2` stay frozen while adapting the vision-language projector.

4. **Final `train_tr + dev_tr` Retrain (After Validation)**
   - Once architecture, LoRA config, and epoch count are locked on `HELD-OUT 668`, retrain on `train_tr + dev_tr` (`9,868 + 998 = 10,866` rows) for the final `devtest` submission.
