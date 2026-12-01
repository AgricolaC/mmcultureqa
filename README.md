# `mmcultureqa` — `qa_turkey_tr` Pipeline (SemEval-2027 Task 6)

Modular baseline, ablation harness, QLoRA SFT trainer, and `mmBERT-base` L17 MBR consensus pipeline for **MMCultureQA (SemEval-2027 Task 6)**, **Task 2 (Textual VQA)**, track **`qa_turkey_tr`**.

- Decisions: [ADR 0001](docs/adr/0001-qa-turkey-tr-colab-harness.md) · Glossary & invariants: [CONTEXT.md](CONTEXT.md)
- Official scorer & format checker: [`mmcultureqa-semeval27/mmcultureqa`](https://github.com/mmcultureqa-semeval27/mmcultureqa) (`jhu-clsp/mmBERT-base`, layer 17)
- Dataset: [`QCRI/MMCQA-SemEval27`](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27) (`train_tr`: 9,868 · `dev_tr`: 998 · `devtest_tr`: 985)

---

## Layout

```text
src/mmcqa_tr/
  postprocess.py   Turkish surface normalization (İ/I casing, no str.capitalize), number words -> digits,
                   few-shot template echo stripping (Cevap:/Soru:/Not:), <think> extraction
  data.py          Patched qa_turkey_tr HF downloader, EXIF-transposed RGB hygiene, answer-type tagger,
                   stratified dev330 split (seed=42), Run -1 heuristic floors
  prompts.py       10 presets: official_notebook/tr, concise_tr (+ static 4-shot), vlmeval_en_tr,
                   concise_tr_clean, dynamic_fewshot_tr, vlmeval_dynamic_tr, and OCR-routed variants
  retriever.py     Pure-stdlib SOV tail-weighted structural TF-IDF retriever (unique-answer diversity,
                   multi-part priority, ID/image/text leakage lock) + tail-aware is_ocr_question()
  checkpoint.py    Crash-safe per-item fsync JSONL checkpoints, live re-cleaning on strict EvalAI zip export
  eval_utils.py    Unmodified official scorer/backbone.py in CPU subprocess (CUDA_VISIBLE_DEVICES=""),
                   exact per-item F1 parity, stratum breakdown, paired bootstrap CIs, check_format.py wrapper
  inference.py     Local VLM presets (Qwen2.5-Omni, Qwen3-VL, Qwen3.5, Qwen3.8-27B, Gemma 4),
                   visual-token caps, fp16-on-Turing guard, unquantized visual+lm_head, LoRA adapter loading,
                   fail-fast CPU-offload guard, and automatic T4/L4/A100/G4 gpu_sprint_profile()
  sft.py           Direct PyTorch QLoRA/LoRA SFT trainer on train_tr (assistant-only label masking,
                   frozen bf16 visual tower, train/dev leakage lock, 0.5-epoch Drive checkpoints)
  mbr.py           Exact weighted Minimum Bayes Risk consensus under official mmBERT-base L17 F1 (CPU)
  api_runner.py    Zero-dep OpenAI-compatible vision runner for hosted open-weight APIs
                   (OpenRouter/Together/Fireworks/DeepInfra) writing the same resumable JSONL schema
notebooks/
  qa_turkey_tr_baseline.ipynb     Frozen T4 baseline + 12-run prompt ablation ladder (run0..run2h) + export
  qa_turkey_tr_a100_sprint.ipynb  GPU-adaptive L4/A100/G4 sprint: Stage 1 larger VLMs -> Stage 2 train_tr
                                  QLoRA SFT -> Stage 3 mmBERT L17 MBR consensus -> EvalAI export
tests/             Local non-GPU pytest suite (216 passed, 4 skipped without live scorer env)
```

Importing `mmcqa_tr` never imports `torch`, `transformers`, `bitsandbytes`, `peft`, `bert_score`, or `qwen_omni_utils`; all heavy libraries load lazily inside the functions that require them.

---

## Verified `dev330` Ablation Results (Colab T4, Official `mmBERT-base` L17)

Unlike `qa_mena_en` (median **24 words**), `qa_turkey_tr` gold answers are median **1 word** (mean `1.7–1.8`, 92.3% 1–3 words). Under `mmBERT-base` L17, wrapping an exact gold answer in a Turkish sentence loses **~37–39 pts**, lowercasing loses **11.9 pts**, and a trailing period loses **10.3 pts**.

| Run | Model & Config | Cleaned F1 | Raw→Clean Lift | BLEU | ROUGE-L | T4 s/item | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `const_2` | Constant `"2"` (CPU) | `0.4992` | — | — | — | 0 | Lower floor |
| `two_rule` | `"2"` if `"kaç"` else `"Ahşap"` | `0.5625` | — | — | — | 0 | Heuristic floor |
| `run0` | Omni-3B `official_notebook` @512 | `0.4653` | `+0.004` | `0.19` | `0.0092` | `6.1` | Missing `"tr"` → 92% EN + verbose |
| `run0b` | Omni-3B `official_tr` @512 | `0.4951` | `-0.001` | `0.59` | `0.0332` | `6.1` | Turkish fixed, still 27-word prose |
| `run1a` | Omni-3B `concise_tr` @512 | `0.5004` | `+0.003` | `0.57` | `0.0345` | `6.1` | Ignores conciseness (`0/330` EM) |
| `run1b` | Omni-3B `concise_tr` @1024 | `0.4963` | `+0.003` | `0.54` | `0.0287` | `6.6` | Same |
| `run2a` | Qwen3-VL-8B `concise_tr` @1280 | `0.7342` | **`+0.066`** | `18.20` | `0.3986` | `2.4` | `+0.238` (`p=0.000`); best OCR (`0.818`) |
| `run2b` | Qwen3-VL-8B static 4-shot @1280 | `0.7288` | `+0.063` | `21.04` | `0.3685` | `2.7` | Static exemplars slightly hurt (`p=0.474`) |
| `run2c` | Qwen3-VL-8B `vlmeval_en_tr` @1280 | `0.7557` | `+0.016` | `18.88` | `0.4218` | `2.2` | Best zero-shot prompt (`+0.022` over `2a`) |
| `run2d` | Qwen3-VL-8B `concise_tr_clean` @1280 | `0.7205` | `+0.016` | `6.55` | `0.3344` | `2.8` | Zero-anchor TR lapsed to 4.5-word sentences |
| `run2e` | Qwen3-VL-8B SOV dynamic 4-shot @1280 | `0.7888` | `+0.003` | `24.44` | `0.4806` | `2.7` | `short_1word` `+13.0 pts`; OCR dipped `0.775` |
| `run2f` | Qwen3-VL-8B `vlmeval_en_tr` + SOV 4-shot | `0.7948` | `+0.004` | `29.82` | `0.4979` | `~2.6` | `+5.38` BLEU over `run2e` |
| `run2h` | `run2e` + OCR → `concise_tr` zero-shot | `0.7992` | `+0.002` | `27.26` | `0.4942` | `~2.6` | `+0.0104` vs `2e` (`p=0.012`), OCR `0.821` |
| **`run2g`** | **`run2f` + OCR → `concise_tr` zero-shot** | **`0.8041`** | `+0.003` | **`33.35`** | **`0.5045`** | **`2.6`** | **Winner (`+0.0153` vs `2e`, `p=0.033`; OCR `0.823`)** |

- **Held-out generalization (`dev_tr \ dev330`, `n=668`):** `run2g` improved exact match by **+16 items** (`30.2% → 32.6%`) over `run2e` (`+20` on full `dev998`), with `0` empties, `0` template echoes, and mean answer length `1.80` words (`1.94` on `devtest985`).
- **Unquantized vision tower (`skip_visual_4bit=True`):** Keeping `visual` + `lm_head` in `fp16`/`bf16` eliminated `bitsandbytes` unaligned-dim fallbacks and fixed real OCR hallucinations on 4-bit visual (e.g. `"Dünya Tanışma Boyu"` → `"Dünyayı Turuncuya Boya"`).

---

## Active Open-Weight Model Roster (SemEval-Legal)

- **Local small specialist (T4 / L4):** `Qwen/Qwen3-VL-8B-Instruct` (plus `train_tr` QLoRA SFT) · `Qwen/Qwen3.5-9B`
- **Local SOTA powerhouse (A100 / G4 / Heron, `transformers>=5.0`):** `Qwen/Qwen3.8-27B`
- **Local cross-family MBR partner:** `google/gemma-4-31B-it` (or MoE `google/gemma-4-26B-A4B-it`)
- **Hosted open-weight API frontier (`api_runner.py`, zero local GPU):** `zai-org/GLM-5.3-Flash`, `moonshotai/Kimi-K3.1-Pro`, `Qwen/Qwen3.8-Flash-Next`

---

## Local Tests (macOS / Linux, No GPU)

```bash
uv sync
uv run pytest -q
```

Data-backed tests read `data/mmcqa/` when present and skip otherwise. Official scorer/format-checker integration tests activate when `MMCQA_OFFICIAL_REPO` points to a local clone of `mmcultureqa-semeval27/mmcultureqa`.

---

## Colab Quickstart

1. Add a read-only GitHub PAT as `GITHUB_TOKEN` in Colab Secrets (if installing from a private repo).
2. **T4 baseline & 12-run ladder:** open `notebooks/qa_turkey_tr_baseline.ipynb`, select **T4 GPU**, and **Run all**.
3. **L4 / A100 / G4 SFT + MBR sprint:** open `notebooks/qa_turkey_tr_a100_sprint.ipynb`, attach any GPU (**L4**, **A100**, or **G4**), and **Run all** (`gpu_sprint_profile()` auto-adapts Stage 1 models, visual token budget, and SFT quantization to the attached VRAM).

All checkpoints (`runs_fp16vis/`, `runs_a100/`, `adapters/`, `submissions/`) persist to `/content/drive/MyDrive/mmcqa_tr/` and resume automatically across disconnects.
