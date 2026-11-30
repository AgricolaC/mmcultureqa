# mmcultureqa — `qa_turkey_tr` Colab T4 baseline

Baseline and evaluation harness for MMCultureQA SemEval-2027 Task 6, Task 2 (Textual VQA),
track `qa_turkey_tr`. Decisions: [ADR 0001](docs/adr/0001-qa-turkey-tr-colab-harness.md).
Glossary and invariants: [CONTEXT.md](CONTEXT.md). Plan: [docs/plans](docs/plans/2026-11-30-mmcultureqa-tr-colab-baseline.md).

## Layout

```
src/mmcqa_tr/
  postprocess.py   Turkish answer normalization (no str.capitalize), <think> extraction
  data.py          HF download, EXIF/RGB image hygiene, answer-type tagger, dev330 subset, Run -1 floors
  prompts.py       official_notebook / official_tr / concise_tr / concise_tr_fewshot presets
  checkpoint.py    crash-safe resumable JSONL checkpoints, strict submission export (+ zip)
  eval_utils.py    official backbone.py scorer in a CPU subprocess, per-item F1, bootstrap CIs
  inference.py     model presets (visual-token budgets), fp16-on-T4 dtype, resumable runner
notebooks/qa_turkey_tr_baseline.ipynb   Colab T4 notebook (setup -> smoke -> ablation ladder -> export)
tests/             local, non-GPU pytest suite
data/              gitignored local copy of the dataset (data-backed tests skip without it)
```

Importing `mmcqa_tr` never imports `torch`, `transformers`, `bitsandbytes`, `bert_score` or
`qwen_omni_utils`; they load inside the functions that need them.

## Local tests (macOS, no GPU)

```bash
uv sync
uv run pytest -q
```

Tests that read `data/mmcqa/` skip when it is absent. Tests that run the official
`format_checker/` or `scorer/` run only when `MMCQA_OFFICIAL_REPO` points at a clone of
`https://github.com/mmcultureqa-semeval27/mmcultureqa` (the scorer test also needs
`bert_score`, `sacrebleu` and `rouge_score` in the environment).

## Colab setup

1. Runtime → Change runtime type → **T4 GPU**.
2. Open `notebooks/qa_turkey_tr_baseline.ipynb` and run Cell 1. It mounts Drive
   (`/content/drive/MyDrive/mmcqa_tr/`), installs the pinned stack (`torch==2.6.0`,
   `transformers==4.57.6`, `bert-score==0.3.12`, `bitsandbytes`, `qwen-omni-utils`), restarts
   once, then installs this package:

   ```bash
   pip install --no-deps git+https://github.com/AgricolaC/mmcultureqa.git
   ```

   If the repository is private, add a `GITHUB_TOKEN` Colab secret; the cell then installs from
   `https://<token>@github.com/AgricolaC/mmcultureqa.git`. Locally, use `uv sync` (editable).
3. Cell 1 also clones the official `mmcultureqa-semeval27/mmcultureqa` repository for
   `scorer/backbone.py` and `format_checker/check_format.py`. The scorer always runs in a
   subprocess with `CUDA_VISIBLE_DEVICES=""`, so mmBERT never shares the T4 with the VLM.

Checkpoints are JSONL files under Drive; re-running a cell resumes where it stopped.

## GPU-hour budget (projection, not a measurement)

The only published timing is the official notebook's "100 items ≈ 15 min on a T4" for
Qwen2.5-Omni-3B, 4-bit, 512 visual tokens, 64 new tokens (≈ 9 s/item). Everything below is
projected from it and must be replaced by the s/item that Cell 4's 25-item smoke test measures.

| run | config | items | assumed s/item | projected h |
|---|---|---|---|---|
| Run -1 | floors (`"2"`, two-rule), CPU only | 330 | 0 | 0 |
| Run 0 / 0b / 1a | Omni-3B, 512 tokens, three prompts | 3 × 330 | 9 | 2.5 |
| Run 1b | Omni-3B, `concise_tr`, 1024 tokens | 330 | 12 | 1.1 |
| Run 2a / 2b | Qwen3-VL-8B, 1280 tokens, zero- and 4-shot | 2 × 330 | 18 | 3.3 |
| final | winning config on `dev_tr` + `devtest_tr` | 998 + 985 | 9–18 | 5–10 |

The ablation ladder is about 7 GPU-hours at these rates; the full-split runs are spent only
on the winning configuration. `Qwen/Qwen3.5-9B` is opt-in: drop it on Colab if the smoke
test exceeds 15 s/item or runs out of memory.
