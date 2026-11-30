# CONTEXT — `mmcultureqa` (`qa_turkey_tr` Track)

Domain glossary and invariants for `/Users/berkcalisir/dev/mmcultureqa/`:

- **Track (`qa_turkey_tr`):** SemEval-2027 Task 6, Task 2 (Textual VQA), region `turkey`, language `tr`. Rows live at `qa/turkey/{train,dev,devtest}_tr.parquet` (`train=9868`, `dev=998`, `devtest=985`). Images live at `archives/images_turkey_tr_{train,dev,devtest}.zip`.
- **Official Metric:** `jhu-clsp/mmBERT-base` layer 17 BERTScore-F1 (`idf=False`, `rescale_with_baseline=False`, `model_max_length=512`), pinned via `mmcultureqa/scorer/backbone.py`. Unanswered items score `0`; missing or duplicate IDs cause **hard submission rejection**.
- **Visual-Token Budget:** Always express image resolution caps in **visual tokens** (Qwen2.5-Omni: 14-px patches = `28×28` px/token; Qwen3-VL / Qwen3.5: 16-px patches = `32×32` px/token) and verify `image_grid_thw`. Avoid raw `max_pixels` assumptions across model families.
- **Turkish Surface Normalization (`postprocess.py`):** Never call Python `str.capitalize()` (breaks Turkish `i→İ` and lowercases all-caps answers like `YHT`, `GAIN`, `KÖYÜ`). Strip outer quotes, `Cevap:` prefixes, and trailing `.`, then uppercase index `0` only with Turkish mapping (`'i' -> 'İ'`).
- **Stratified Dev Subset (`dev330`):** Deterministic 330-item subset of `dev_tr` (`seed=42`) stratified by **answer type** (`integer_count`, `ocr_allcaps`, `short_1word`, `multi_word`) — never by noisy spatial-pointer question keywords.
- **T4 Hygiene:** Force `torch.float16` on Turing T4 (`sm_75`); never rely on emulated `bfloat16`. Always run `mmBERT` scorer on CPU (`CUDA_VISIBLE_DEVICES=""`) to avoid GPU OOM beside quantized VLMs.
- **Lazy ML Imports:** `src/mmcqa_tr/` must import `torch`, `transformers`, `bitsandbytes`, and `qwen_omni_utils` lazily inside functions so non-GPU local unit tests (`uv run pytest -q`) run cleanly on macOS without GPU wheels.
