# `qa_turkey_tr` Google Colab Baseline & Evaluation Harness Implementation Plan

> **Execution:** via `core:delegate` (`impl` on `claude-opus-5-5/high`, reviewed after completion). Tasks use checkboxes (`- [ ]`).

**Goal:** Ship a tested Python helper package (`src/mmcqa_tr/`), a clean `pyproject.toml`, and a reproducible Google Colab T4 notebook (`notebooks/qa_turkey_tr_baseline.ipynb`) for MMCultureQA SemEval-2027 `qa_turkey_tr` that remediates every `[BLOCK]` and key `[ADVISE]` finding from [plan-review.md](../../.sdd/mmcultureqa-tr-colab-baseline/plan-review.md).
**Architecture:** Pure-Python stdlib + Pillow/pyarrow core (`data.py`, `postprocess.py`, `prompts.py`, `checkpoint.py`, `eval_utils.py`) with strictly lazy ML imports (`torch`, `transformers`, `bitsandbytes`, `qwen_omni_utils`) inside `inference.py`, driven by a Colab notebook that installs the package from `https://github.com/AgricolaC/mmcultureqa.git` and persists checkpoints on Google Drive.
**Tech stack:** Python 3.10+, `uv`, `pytest`, `Pillow`, `pyarrow`, `huggingface_hub`; Colab GPU runtime: `torch==2.6.0`, `transformers==4.57.6` (default for `Qwen2.5-Omni-3B` + `Qwen3-VL-8B-Instruct` + pinned leaderboard `mmBERT-base` L17 scorer), optional isolated venv for `Qwen/Qwen3.5-9B` (`enable_thinking=False`).
**Spec / ADR:** [ADR 0001](../adr/0001-qa-turkey-tr-colab-harness.md), [CONTEXT.md](../../CONTEXT.md), [plan-review.md](../../.sdd/mmcultureqa-tr-colab-baseline/plan-review.md).

## Global constraints
- **Do NOT touch `data/`** (gitignored; contains real local `data/mmcqa/rows/qa_turkey_{dev,train}_tr.jsonl`, `qa_turkey_dev_tr.parquet`, and 998 images under `data/mmcqa/images/`). Data-backed tests MUST auto-skip via `pytest.mark.skipif` if `data/mmcqa/` is absent.
- **Lazy ML imports:** Importing `mmcqa_tr` or any submodule MUST NOT import `torch`, `transformers`, `bitsandbytes`, `bert_score`, or `qwen_omni_utils` at module import time. Local tests run on macOS without GPU wheels via `uv run pytest -q`.
- **Open-weight compliance:** Only open-weight models allowed (`Qwen/Qwen2.5-Omni-3B`, `Qwen/Qwen3-VL-8B-Instruct`, optional `Qwen/Qwen3.5-9B`).
- **T4 (`sm_75`) hygiene:** Force `fp16` on T4 (`compute_capability < (8, 0)`); never rely on emulated `bf16`. Log exact `torch`, `transformers`, `bitsandbytes`, dtype, and `image_grid_thw` per run.
- **Submission invariants:** `prediction.jsonl` (one JSON object per line: `{"id": str, "answer": str, "lang": "tr"}`) with exact split IDs (`dev_tr=998`, `devtest_tr=985`), zero duplicates, zero missing IDs.
- **Turkish surface casing:** Never call `str.capitalize()`. Uppercase only index 0 with Turkish mapping (`'i' -> 'İ'`, `'ı' -> 'I'`), preserving all-caps acronyms (`YHT`, `GAIN`, `KÖYÜ`).

---

### Task 1: Package scaffold & `postprocess.py` (Resolves B1, A13)

- **Write scope**: `["pyproject.toml", "README.md", "src/mmcqa_tr/__init__.py", "src/mmcqa_tr/postprocess.py", "tests/test_postprocess.py"]`
- **Done**: `uv run pytest tests/test_postprocess.py -q`

**Files:**
- Create: `pyproject.toml` (PEP 621 hatchling/setuptools build so `pip install --no-deps git+https://github.com/AgricolaC/mmcultureqa.git` works cleanly in Colab; core deps `Pillow`, `pyarrow`, `huggingface_hub`; dev dep group `pytest`, `nbformat`).
- Create: `src/mmcqa_tr/__init__.py`
- Create: `src/mmcqa_tr/postprocess.py`
- Create: `tests/test_postprocess.py`
- Create: `README.md` (concise repo layout, local test command, Colab setup + GitHub install command, GPU-hour budget summary).

**Interfaces:**
- Produces in `src/mmcqa_tr/postprocess.py`:
  - `turkish_upper_first(text: str) -> str` — uppercases only the first character using Turkish rules (`i→İ`, `ı→I`), leaving all remaining characters untouched (`"istanbul"` → `"İstanbul"`, `"YHT"` → `"YHT"`, `"GRAND ARMY OF THE"` → `"GRAND ARMY OF THE"`, `"2"` → `"2"`, `""` → `""`).
  - `clean_tr_answer(raw: str) -> str` — strips leading/trailing whitespace, removes common prefixes (`Cevap:`, `Yanıt:`, `Answer:`, case-insensitive), unwraps matched outer quotes (`"..."`, `'...'`, `«...»`), collapses internal newlines/whitespace to single space, strips trailing sentence period(s) (preserving decimal numbers or abbreviations if any; stripping trailing `.` on ordinary spans), and applies `turkish_upper_first`.
  - `extract_final_answer(raw: str, *, allow_think_tags: bool = True) -> tuple[str, bool]` — returns `(extracted_text, truncated_think)`. If `<think>` opens without a closing `</think>`, returns `("", True)` so the caller triggers a short no-think fallback pass instead of emitting long reasoning text (Resolves A9). If `</think>` is present, extracts text after the last `</think>` and passes through `clean_tr_answer`.

- [ ] **Step 1: Write failing tests** in `tests/test_postprocess.py` covering trailing `.` removal, `i→İ` / `ı→I`, all-caps preservation (`KÖYÜ`, `YHT`, `GAIN`), `Cevap:` prefix stripping, quoted spans, closed `<think>...</think>`, and unclosed `<think>` returning `("", True)`.
- [ ] **Step 2: Run and see failure** (`uv run pytest tests/test_postprocess.py -v`).
- [ ] **Step 3: Implement `pyproject.toml`, `src/mmcqa_tr/__init__.py`, `src/mmcqa_tr/postprocess.py`, and `README.md`.**
- [ ] **Step 4: Run `uv run pytest tests/test_postprocess.py -q` and confirm green.**
- [ ] **Step 5: Commit.** `git add pyproject.toml README.md src/mmcqa_tr/__init__.py src/mmcqa_tr/postprocess.py tests/test_postprocess.py && git commit -m "feat: scaffold mmcqa_tr package and Turkish postprocessor"`

---

### Task 2: Data loader, EXIF/RGB hygiene, answer-type tagger & fixed 330-item stratified subset (Resolves B4, A10, A11, A14)

- **Write scope**: `["src/mmcqa_tr/data.py", "tests/test_data.py"]`
- **Done**: `uv run pytest tests/test_data.py -q`

**Files:**
- Create: `src/mmcqa_tr/data.py`
- Create: `tests/test_data.py`

**Interfaces:**
- Produces in `src/mmcqa_tr/data.py`:
  - Constants: `HF_REPO = "QCRI/MMCQA-SemEval27"`, `EXPECTED_COUNTS = {"train": 9868, "dev": 998, "devtest": 985}`.
  - `hf_paths_for_turkey(split: str) -> tuple[str, str]` — returns `(f"qa/turkey/{split}_tr.parquet", f"archives/images_turkey_tr_{split}.zip")`.
  - `download_turkey_split(split: str, root: Path, *, no_media: bool = False) -> Path` — idempotently fetches parquet + image zip via `huggingface_hub.hf_hub_download` (imported lazily), unpacks into `root`, verifies every referenced `row["image"]` exists, returns local parquet path.
  - `load_rows(path: Path) -> list[dict]` — supports both `.parquet` (via `pyarrow.parquet`) and `.jsonl`.
  - `load_image_clean(path: Path) -> PIL.Image.Image` — loads image, applies `PIL.ImageOps.exif_transpose()` defensively (catching/ignoring invalid EXIF tags such as `0` and `56624` without crashing), and converts to `"RGB"` (handling grayscale images).
  - `tag_answer_type(row: dict) -> str` — deterministic answer-type taxonomy for `dev_tr`: `"integer_count"` (pure integer answer), `"ocr_allcaps"` (contains all-caps token len ≥ 2 or quotes/script question), `"short_1word"` (single non-integer word), `"multi_word"` (≥2 words).
  - `build_stratified_subset(rows: list[dict], n: int = 330, seed: int = 42) -> list[dict]` — deterministic proportional stratified sample across `tag_answer_type` buckets (preserving exact size `n`, stable sorted ID tie-breaking).
  - `select_few_shot_examples(train_rows: list[dict], k: int = 4, seed: int = 42) -> list[dict]` — deterministic balanced few-shot exemplars from `train_tr` (1 per answer-type bucket) for optional Run 2 few-shot ablation (Resolves A14).
  - `make_floor_predictions(rows: list[dict], mode: str = "two_rule") -> dict[str, str]` — `Run -1` deterministic floors: `"const_2"` (`"2"`, ~0.4968) and `"two_rule"` (`"2"` if `"kaç"` in question.lower() else `"Ahşap"`, ~0.5606).

- [ ] **Step 1: Write failing tests** in `tests/test_data.py`:
  - Unit tests (always run): `hf_paths_for_turkey`, `tag_answer_type`, `build_stratified_subset` determinism & exact length 330 on synthetic data, `make_floor_predictions`, synthetic grayscale + invalid EXIF tag image loading via `load_image_clean`.
  - Real-data tests (auto-skipped if `data/mmcqa/` absent): load all 998 local `dev_tr` rows, verify `build_stratified_subset(rows, 330)` stratum proportions match full 998 within ±2%, verify `load_image_clean` succeeds on the 13 EXIF-tagged images, the 3 invalid-EXIF images (`0`, `56624`: `154afe07...jpg`, `94bb70a8...jpg`, `b187d135...jpg`), and the 5 grayscale images, returning `mode == "RGB"` and expected transposed portrait/landscape dimensions for `358106c0...jpg` (`orient=6`).
- [ ] **Step 2: Run and see failure.**
- [ ] **Step 3: Implement `src/mmcqa_tr/data.py`.**
- [ ] **Step 4: Run `uv run pytest tests/test_data.py -q` and confirm green.**
- [ ] **Step 5: Commit.** `git add src/mmcqa_tr/data.py tests/test_data.py && git commit -m "feat: add turkey data loader, EXIF/RGB hygiene, and dev330 stratifier"`

---

### Task 3: Prompts & resumable crash-safe JSONL checkpointing (Resolves B1, A1, A2, A7, A8)

- **Write scope**: `["src/mmcqa_tr/prompts.py", "src/mmcqa_tr/checkpoint.py", "tests/test_prompts_checkpoint.py"]`
- **Done**: `uv run pytest tests/test_prompts_checkpoint.py -q`

**Files:**
- Create: `src/mmcqa_tr/prompts.py`
- Create: `src/mmcqa_tr/checkpoint.py`
- Create: `tests/test_prompts_checkpoint.py`

**Interfaces:**
- Produces in `src/mmcqa_tr/prompts.py`:
  - `PROMPT_PRESETS`:
    - `"official_notebook"`: exact organizer Colab notebook wording (`"Answer the question about the image in one or two sentences, in the question's language. Give only the answer."`) — genuine Run 0.
    - `"official_tr"`: same 1–2 sentence template with `"Turkish"` substituted — Run 0b.
    - `"concise_tr"`: Turkish short-answer instruction aligned to dataset card & `train_tr` (1–3 words or exact number only, no full sentence, no trailing period, Turkish casing) — Run 1a / 1b / 2.
    - `"concise_tr_fewshot"`: `concise_tr` prepended with K text-only (Q→A) exemplars sampled from `train_tr` showing the exact surface form (`"2"`, `"Zade"`, `"Tuğla"`, `"Sol alt"`) — zero extra image tokens!
  - `build_prompt(question: str, preset: str, *, few_shot: list[dict] | None = None) -> str`
- Produces in `src/mmcqa_tr/checkpoint.py`:
  - `load_checkpoint_jsonl(path: Path) -> tuple[dict[str, dict], int]` — reads line-by-line, **recovers cleanly from a truncated/corrupt trailing line** (counts & reports dropped corrupt lines rather than crashing on Colab disconnect), and **deduplicates by `id` keeping the latest valid non-empty entry** (Resolves A7).
  - `append_checkpoint_record(path: Path, record: dict) -> None` — appends 1 JSON line with immediate `flush()` + `os.fsync()`.
  - `export_submission(records_by_id: dict[str, dict], expected_ids: list[str], out_jsonl: Path, *, use_cleaned: bool = True, make_zip: bool = True) -> Path` — enforces exact `expected_ids` coverage (raises `ValueError` on missing or extra IDs, never silently writes duplicates or mismatched IDs), writes `{"id", "answer", "lang": "tr"}` per line in `expected_ids` order, and optionally packages `prediction.jsonl` inside `<out_jsonl.stem>.zip`.

- [ ] **Step 1: Write failing tests** in `tests/test_prompts_checkpoint.py` covering all 4 prompt presets, truncated final JSONL line recovery, duplicate-ID deduplication (retried failed item overwrites earlier empty string), and `export_submission` hard-failing on missing/extra IDs + producing a valid `.zip` containing `prediction.jsonl`.
- [ ] **Step 2: Run and see failure.**
- [ ] **Step 3: Implement `src/mmcqa_tr/prompts.py` and `src/mmcqa_tr/checkpoint.py`.**
- [ ] **Step 4: Run `uv run pytest tests/test_prompts_checkpoint.py -q` and confirm green.**
- [ ] **Step 5: Commit.** `git add src/mmcqa_tr/prompts.py src/mmcqa_tr/checkpoint.py tests/test_prompts_checkpoint.py && git commit -m "feat: add prompt presets and crash-safe resumable JSONL checkpointing"`

---

### Task 4: Scorer wrapper, per-item scoring parity & paired bootstrap CIs (Resolves B3, A2, A6)

- **Write scope**: `["src/mmcqa_tr/eval_utils.py", "tests/test_eval_utils.py"]`
- **Done**: `uv run pytest tests/test_eval_utils.py -q`

**Files:**
- Create: `src/mmcqa_tr/eval_utils.py`
- Create: `tests/test_eval_utils.py`

**Interfaces:**
- Produces in `src/mmcqa_tr/eval_utils.py`:
  - `filter_gold_for_predictions(gold_rows: list[dict], pred_rows: list[dict]) -> tuple[list[dict], list[dict]]` — aligns gold and predictions to matching IDs in deterministic order (raises if intersection is empty; prevents the `backbone.py` id-mismatch crash on 25-item smoke tests and 330-item stratified ablations).
  - `score_with_official_backbone(gold_rows: list[dict], pred_rows: list[dict], repo_dir: Path, *, force_cpu: bool = True) -> dict` — runs official `backbone.py` (with `CUDA_VISIBLE_DEVICES=""` when `force_cpu=True` so scoring never competes for T4 VRAM!) returning BOTH overall official metrics (`BERTScore-F1/P/R`, `BLEU`, `ROUGE-L`, `Coverage`) AND **per-item `bertscore_f1`** via `backbone.get_scorer()` so per-answer-type breakdowns and paired bootstrap CIs are exact.
  - `score_raw_and_cleaned(gold_rows: list[dict], raw_records: dict[str, dict], repo_dir: Path, *, force_cpu: bool = True) -> dict` — scores both `raw_answer` and `clean_tr_answer(raw_answer)` for every run (Resolves B1).
  - `summarize_by_category(gold_rows: list[dict], per_item_f1: dict[str, float]) -> dict[str, dict]` — computes mean F1 and N per `tag_answer_type` bucket (`integer_count`, `ocr_allcaps`, `short_1word`, `multi_word`).
  - `paired_bootstrap_ci(scores_a: list[float], scores_b: list[float], *, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> dict` — returns `{"diff_mean", "ci_low", "ci_high", "p_two_sided"}` for unconfounded ablation comparisons (Resolves A2).
  - `run_official_format_checker(pred_path: Path, ids_parquet: Path, repo_dir: Path, *, lang: str = "tr") -> tuple[bool, str]` — invokes official `format_checker/check_format.py`.

- [ ] **Step 1: Write failing tests** in `tests/test_eval_utils.py` testing `filter_gold_for_predictions` (25-item smoke subset, missing-id handling), `summarize_by_category`, and `paired_bootstrap_ci` (known positive lift has `ci_low > 0`, identical arrays give `diff_mean == 0.0`), plus verifying `force_cpu=True` sets `CUDA_VISIBLE_DEVICES=""`.
- [ ] **Step 2: Run and see failure.**
- [ ] **Step 3: Implement `src/mmcqa_tr/eval_utils.py`.**
- [ ] **Step 4: Run `uv run pytest tests/test_eval_utils.py -q` and confirm green.**
- [ ] **Step 5: Commit.** `git add src/mmcqa_tr/eval_utils.py tests/test_eval_utils.py && git commit -m "feat: add official backbone scorer wrapper, category breakdown, and paired bootstrap CIs"`

---

### Task 5: Model registry & lazy-import inference runner (Resolves B4, A3, A4, A5, A9, A16)

- **Write scope**: `["src/mmcqa_tr/inference.py", "tests/test_inference.py"]`
- **Done**: `uv run pytest tests/test_inference.py -q`

**Files:**
- Create: `src/mmcqa_tr/inference.py`
- Create: `tests/test_inference.py`

**Interfaces:**
- Produces in `src/mmcqa_tr/inference.py` (all ML libraries imported **lazily** inside functions!):
  - `ModelSpec` dataclass & `MODEL_PRESETS` dict:
    - `"qwen25_omni_3b"`: `model_id="Qwen/Qwen2.5-Omni-3B"`, `patch_px=28`, `default_visual_tokens=512`, `high_res_visual_tokens=1024`, `loader="qwen25_omni"`, `supports_thinking=False`.
    - `"qwen3_vl_8b"`: `model_id="Qwen/Qwen3-VL-8B-Instruct"`, `patch_px=32`, `default_visual_tokens=512`, `high_res_visual_tokens=1280`, `loader="auto_vlm"`, `supports_thinking=False` (**default Colab Run 2**).
    - `"qwen35_9b"`: `model_id="Qwen/Qwen3.5-9B"`, `patch_px=32`, `default_visual_tokens=512`, `high_res_visual_tokens=1280`, `loader="auto_vlm"`, `supports_thinking=True` (**opt-in preset**, defaults `enable_thinking=False`, kill criterion: `>15 s/item` or OOM on 25-item T4 smoke test).
    - `"qwen35_35b_a3b"`: `model_id="Qwen/Qwen3.5-35B-A3B"`, `patch_px=32`, `default_visual_tokens=768`, `high_res_visual_tokens=1536`, `loader="auto_vlm"`, `supports_thinking=True` (**Heron target**).
  - `visual_tokens_to_max_pixels(spec: ModelSpec, max_visual_tokens: int) -> int` — computes `max_visual_tokens * (spec.patch_px ** 2)` so resolution budgets are comparable across `28×28` vs `32×32` patch models (Resolves A3).
  - `select_compute_dtype(major_cc: int | None, *, force_fp16_on_turing: bool = True) -> str` — returns `"float16"` for T4 (`major_cc < 8`) and `"bfloat16"` for Ampere+ (`major_cc >= 8`) — pure helper testable without GPU (Resolves A4, A16).
  - `run_experiment(rows: list[dict], media_root: Path, out_jsonl: Path, *, model_key: str, prompt_preset: str, max_visual_tokens: int, quantize_4bit: bool = True, max_new_tokens: int = 32, enable_thinking: bool = False, few_shot: list[dict] | None = None, limit: int | None = None, kill_sec_per_item: float | None = None) -> dict` — resumes from `out_jsonl`, applies `load_image_clean`, logs actual `image_grid_thw` / dtype / library versions / seconds-per-item, triggers a short `enable_thinking=False` fallback pass if `extract_final_answer` detects truncated `<think>` (Resolves A9), saves both `raw_answer` and `clean_answer` per record, and aborts early with a clear diagnostic if `kill_sec_per_item` is exceeded on a smoke run.

- [ ] **Step 1: Write failing tests** in `tests/test_inference.py` asserting zero top-level `torch`/`transformers` imports (`"torch" not in sys.modules`), verifying `visual_tokens_to_max_pixels` for `28` vs `32` patch sizes, `select_compute_dtype(7) == "float16"` vs `select_compute_dtype(8) == "bfloat16"`, and `MODEL_PRESETS` keys & defaults (`qwen35_9b` has `supports_thinking=True`).
- [ ] **Step 2: Run and see failure.**
- [ ] **Step 3: Implement `src/mmcqa_tr/inference.py`.**
- [ ] **Step 4: Run `uv run pytest tests/test_inference.py -q` and confirm green.**
- [ ] **Step 5: Commit.** `git add src/mmcqa_tr/inference.py tests/test_inference.py && git commit -m "feat: add model presets and lazy-import resumable VLM inference runner"`

---

### Task 6: Self-contained Colab T4 notebook & full AST/schema test suite (Resolves B2, B4, A1, A2, A6)

- **Write scope**: `["notebooks/qa_turkey_tr_baseline.ipynb", "tests/test_notebook.py"]`
- **Done**: `uv run pytest -q`

**Files:**
- Create: `notebooks/qa_turkey_tr_baseline.ipynb`
- Create: `tests/test_notebook.py`

**Notebook sections (clean, minimal, Colab T4 ready):**
1. **Cell 1 — Setup & Environment:** GPU check (`nvidia-smi` + compute capability), Google Drive mount (`/content/drive/MyDrive/mmcqa_tr/`), `pip install --no-deps git+https://github.com/AgricolaC/mmcultureqa.git`, clone official `mmcultureqa-semeval27/mmcultureqa` repo (for `scorer/` and `format_checker/`), pinned deps (`torch==2.6.0`, `transformers==4.57.6`, `bert-score==0.3.12`, `bitsandbytes`, `qwen-omni-utils`) + optional isolated venv cell for `Qwen3.5-9B` (`transformers` from `main` while keeping scorer in pinned CPU env with `CUDA_VISIBLE_DEVICES=""`).
2. **Cell 2 — Config & Budget Banner:** Explicit switches (`REPO_URL`, `DRIVE_DIR`, `SMOKE_LIMIT = 25`, `DEV_SUBSET_N = 330`, `RUN2_MODEL = "qwen3_vl_8b"`, `ENABLE_THINKING = False`), printed T4 GPU-hour estimate table.
3. **Cell 3 — Download & Verify `qa_turkey_tr` (`dev` + `devtest` + `train` rows only for few-shot):** Uses `download_turkey_split`, builds `dev330` stratified subset (`seed=42`), logs `Run -1` floor (`"2"` and `two_rule`) via official scorer on CPU.
4. **Cell 4 — 25-item Smoke Test & Throughput Gate:** Runs `limit=25`, verifies `image_grid_thw`, dtype (`fp16`), seconds/item, and scores the 25-item subset with `score_raw_and_cleaned` (proving zero ID-mismatch crash!).
5. **Cell 5 — Unconfounded Ablation Ladder on `dev330`:**
   - `Run 0`: `qwen25_omni_3b` + `official_notebook` + `512` visual tokens (exact official notebook baseline).
   - `Run 0b`: `qwen25_omni_3b` + `official_tr` + `512` visual tokens.
   - `Run 1a`: `qwen25_omni_3b` + `concise_tr` + `512` visual tokens (prompt ablation only).
   - `Run 1b`: `qwen25_omni_3b` + `concise_tr` + `1024` visual tokens (resolution ablation only).
   - `Run 2a`: `qwen3_vl_8b` (or opt-in `qwen35_9b`) + `concise_tr` + `1280` visual tokens.
   - `Run 2b`: `Run 2a` + `concise_tr_fewshot` (4 text-only exemplars from `train_tr`).
6. **Cell 6 — Official Scorer Comparison Table, Raw vs. Cleaned Lift, Answer-Type Breakdown & Paired Bootstrap CIs.**
7. **Cell 7 — Full `dev_tr` (998) + `devtest_tr` (985) Run for Winning Config + Official `check_format.py` + EvalAI `prediction_qa_tr_devtest.zip` Export.**

- [ ] **Step 1: Write failing test** in `tests/test_notebook.py` validating `notebooks/qa_turkey_tr_baseline.ipynb` via `nbformat.validate`, parsing every Python code cell with `ast.parse` (stripping leading `%`/`!` magic lines), and checking that required symbols (`download_turkey_split`, `build_stratified_subset`, `score_raw_and_cleaned`, `paired_bootstrap_ci`, `export_submission`, `AgricolaC/mmcultureqa`) are referenced.
- [ ] **Step 2: Run and see failure.**
- [ ] **Step 3: Build `notebooks/qa_turkey_tr_baseline.ipynb`.**
- [ ] **Step 4: Run full suite `uv run pytest -q` and confirm 100% green.**
- [ ] **Step 5: Commit.** `git add notebooks/qa_turkey_tr_baseline.ipynb tests/test_notebook.py && git commit -m "feat: add qa_turkey_tr Colab T4 baseline notebook and notebook AST tests"`

---

## Delegation block

```json plan
{
  "goal": "Implement Tasks 1-6 of the remediated qa_turkey_tr Colab baseline package, notebook, and local non-GPU pytest suite in /Users/berkcalisir/dev/mmcultureqa/.",
  "budget": {
    "spawns": 3
  },
  "roles": [
    {
      "name": "impl",
      "agent": "implementer",
      "model": "claude-opus-5-5",
      "effort": "high",
      "max": 2,
      "write_scope": [
        "pyproject.toml",
        "README.md",
        "src/",
        "notebooks/",
        "tests/"
      ],
      "skills": ["craft:tdd"],
      "deliverable": "Tasks 1-6 committed cleanly with full `uv run pytest -q` output passing"
    },
    {
      "name": "impl-review",
      "agent": "reviewer",
      "model": "claude-opus-5-5",
      "effort": "high",
      "max": 1,
      "write_scope": [],
      "skills": [],
      "deliverable": "Adversarial code review of BASE..HEAD diff against plan and plan-review findings"
    }
  ]
}
```
