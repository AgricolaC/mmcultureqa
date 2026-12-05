"""Official scorer wrapper, per-item BERTScore-F1, category breakdown and paired bootstrap.

The official ``scorer/backbone.py`` is run in a subprocess (this file executed as a
script with ``--worker``). That gives three guarantees the in-notebook process cannot:

* ``CUDA_VISIBLE_DEVICES=""`` takes effect even after the notebook initialised CUDA,
  so mmBERT never competes with the VLM for T4 memory (plan-review A6);
* the scorer can run in an isolated pinned venv (``python_executable``) when the
  inference env needs a newer ``transformers`` (Qwen3.5);
* gold is filtered to the predicted ids, so ``backbone.parse_predictions`` never hits
  its id-mismatch rejection on smoke or subset runs (plan-review B3).

Per-item F1 comes from ``backbone.get_scorer()`` with the same ``_clean`` and
empty-answer-scores-0 rules as ``backbone.evaluate``; the worker returns both and the
caller raises if their means disagree.

Top-level imports are stdlib only, so the worker runs in any environment that can
import the official backbone.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

LANG = "tr"
PARITY_TOLERANCE = 1e-4
NOISE_FLOOR = 1e-6


# ----------------------------------------------------------------------------- alignment
def filter_gold_for_predictions(gold_rows: list[dict], pred_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Gold and predictions restricted to their shared ids, both sorted by id.

    Predictions without a gold row are dropped. Raises ``ValueError`` on duplicate
    prediction ids or an empty intersection.
    """
    preds: dict[str, dict] = {}
    for p in pred_rows:
        pid = str(p["id"])
        if pid in preds:
            raise ValueError(f"duplicate prediction id {pid!r}")
        preds[pid] = p
    gold = {str(g["id"]): g for g in gold_rows}
    shared = sorted(set(gold) & set(preds))
    if not shared:
        raise ValueError("no prediction ids match the gold ids")
    return [gold[i] for i in shared], [preds[i] for i in shared]


def scorer_env(force_cpu: bool) -> dict[str, str]:
    """Environment for the scorer subprocess; ``force_cpu`` hides every GPU."""
    env = dict(os.environ)
    # Colab sets MPLBACKEND=module://matplotlib_inline.backend_inline, which fails on bert_score import in isolated venvs.
    env["MPLBACKEND"] = "Agg"
    if force_cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


# ----------------------------------------------------------------------------- subprocess plumbing
def _run_worker(gold_rows: list[dict], runs: dict[str, list[dict]], repo_dir: Path, *, force_cpu: bool,
                python_executable: str | None) -> dict:
    request = {
        "repo_dir": str(Path(repo_dir).resolve()),
        "lang": LANG,
        "gold": [{"id": str(g["id"]), "answer": str(g["answer"])} for g in gold_rows],
        "runs": {name: [{"id": str(p["id"]), "answer": "" if p.get("answer") is None else str(p["answer"])}
                        for p in preds] for name, preds in runs.items()},
    }
    with tempfile.TemporaryDirectory(prefix="mmcqa_score_") as tmp:
        req, resp = Path(tmp) / "request.json", Path(tmp) / "response.json"
        req.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        cmd = [python_executable or sys.executable, str(Path(__file__).resolve()), "--worker", str(req), str(resp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=scorer_env(force_cpu), check=False)
        if proc.returncode != 0 or not resp.exists():
            tail = (proc.stdout[-1500:] + "\n" + proc.stderr[-3000:]).strip()
            raise RuntimeError(f"official scorer subprocess failed (exit {proc.returncode}, python={cmd[0]}):\n{tail}")
        return json.loads(resp.read_text(encoding="utf-8"))


def _shape_run(result: dict, ids: list[str], env: dict, n_unmatched: int) -> dict:
    per_item = {i: float(result["per_item_f1"][i]) for i in ids}
    official = result["official"]
    diff = abs(sum(per_item.values()) / len(per_item) - float(official["BERTScore-F1"]))
    if diff > PARITY_TOLERANCE:
        raise RuntimeError(f"per-item F1 mean differs from backbone.evaluate F1 by {diff:.2e}")
    return {"n": len(ids), "ids": ids, "official": official, "meta": result.get("meta", {}),
            "per_item_f1": per_item, "parity_abs_diff": diff, "scorer_env": env,
            "n_pred_unmatched": n_unmatched}


def score_with_official_backbone(gold_rows: list[dict], pred_rows: list[dict], repo_dir: Path, *,
                                 force_cpu: bool = True, python_executable: str | None = None) -> dict:
    """Score ``pred_rows`` (``{"id", "answer"}``) against the matching gold rows.

    Returns the official aggregate block (``BERTScore-F1/P/R``, ``BLEU``, ``ROUGE-L``,
    ``Coverage``) under ``"official"``, per-item ``per_item_f1``, the matched ``ids``,
    ``parity_abs_diff`` and the ``CUDA_VISIBLE_DEVICES`` the scorer saw.
    """
    gold, preds = filter_gold_for_predictions(gold_rows, pred_rows)
    out = _run_worker(gold, {"pred": preds}, repo_dir, force_cpu=force_cpu, python_executable=python_executable)
    ids = [str(g["id"]) for g in gold]
    return _shape_run(out["runs"]["pred"], ids, out["env"], len(pred_rows) - len(preds))


def score_raw_and_cleaned(gold_rows: list[dict], raw_records: dict[str, dict], repo_dir: Path, *,
                          force_cpu: bool = True, python_executable: str | None = None) -> dict:
    """Score each record's ``raw_answer`` and ``clean_tr_answer(raw_answer)`` in one scorer call."""
    from mmcqa_tr.postprocess import clean_tr_answer

    raw = [{"id": rid, "answer": str(rec.get("raw_answer", rec.get("answer", "")) or "")}
           for rid, rec in raw_records.items()]
    gold, raw = filter_gold_for_predictions(gold_rows, raw)
    cleaned = [{"id": p["id"], "answer": clean_tr_answer(p["answer"])} for p in raw]
    out = _run_worker(gold, {"raw": raw, "cleaned": cleaned}, repo_dir, force_cpu=force_cpu,
                      python_executable=python_executable)
    ids = [str(g["id"]) for g in gold]
    unmatched = len(raw_records) - len(raw)
    res_raw = _shape_run(out["runs"]["raw"], ids, out["env"], unmatched)
    res_clean = _shape_run(out["runs"]["cleaned"], ids, out["env"], unmatched)
    lift = float(res_clean["official"]["BERTScore-F1"]) - float(res_raw["official"]["BERTScore-F1"])
    return {"n": len(ids), "raw": res_raw, "cleaned": res_clean, "lift": lift}


# ----------------------------------------------------------------------------- analysis
def summarize_by_category(gold_rows: list[dict], per_item_f1: dict[str, float]) -> dict[str, dict]:
    """``{answer_type: {"n", "mean_f1"}}`` over the gold rows that have a per-item score."""
    from mmcqa_tr.data import tag_answer_type

    buckets: dict[str, list[float]] = {}
    for row in gold_rows:
        rid = str(row["id"])
        if rid in per_item_f1:
            buckets.setdefault(tag_answer_type(row), []).append(float(per_item_f1[rid]))
    return {b: {"n": len(v), "mean_f1": sum(v) / len(v)} for b, v in sorted(buckets.items())}


def paired_bootstrap_ci(scores_a: list[float], scores_b: list[float], *, n_boot: int = 2000, seed: int = 42,
                        alpha: float = 0.05) -> dict:
    """Paired bootstrap of ``mean(a - b)`` over items.

    Returns ``diff_mean``, the percentile ``(1 - alpha)`` interval ``ci_low``/``ci_high``
    and ``p_two_sided`` = twice the smaller share of resampled means on either side of 0
    (capped at 1). Per-item differences within ``NOISE_FLOOR`` (the 6-decimal precision
    ``backbone.py`` reports) count as 0, because re-scoring identical answers with
    BERTScore drifts by about 1e-8 and would otherwise look significant.
    """
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("paired bootstrap needs two non-empty score lists of equal length")
    diffs = [d if abs(d) > NOISE_FLOOR else 0.0 for d in (float(a) - float(b) for a, b in zip(scores_a, scores_b))]
    n = len(diffs)
    diff_mean = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    below = sum(1 for b in boots if b <= 0) / n_boot
    above = sum(1 for b in boots if b >= 0) / n_boot
    return {"diff_mean": diff_mean, "ci_low": lo, "ci_high": hi, "p_two_sided": min(1.0, 2 * min(below, above))}


def run_official_format_checker(pred_path: Path, ids_parquet: Path, repo_dir: Path, *,
                                lang: str = LANG) -> tuple[bool, str]:
    """Run the official ``format_checker/check_format.py``; ``(ok, combined output)``."""
    script = Path(repo_dir) / "format_checker" / "check_format.py"
    proc = subprocess.run([sys.executable, str(script), "--pred", str(pred_path), "--lang", lang,
                           "--ids", str(ids_parquet)], capture_output=True, text=True, check=False)
    log = proc.stdout + proc.stderr
    return proc.returncode == 0 and "format OK" in proc.stdout, log


# ----------------------------------------------------------------------------- worker (subprocess side)
def _worker(request_path: str, response_path: str) -> None:
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(request["repo_dir"]) / "scorer"))
    import backbone  # the official leaderboard script, unmodified

    revision = getattr(backbone, "HUB_REVISION", None)
    if revision and not os.environ.get("MMCQA_MODEL_DIR"):  # same weight pinning as scorer/score.py
        from huggingface_hub import snapshot_download

        os.environ["MMCQA_MODEL_DIR"] = snapshot_download(backbone.HUB_MODEL, revision=revision)

    lang = request["lang"]
    gold = {g["id"]: g["answer"] for g in request["gold"]}
    clean = getattr(backbone, "_clean", lambda x: "" if x is None else str(x).strip()[:5000])
    out: dict = {"runs": {}, "env": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}}
    with tempfile.TemporaryDirectory(prefix="mmcqa_worker_") as tmp:
        gold_path = Path(tmp) / "gold.jsonl"
        gold_path.write_text("".join(json.dumps({"id": i, "answer": {lang: a}}, ensure_ascii=False) + "\n"
                                     for i, a in gold.items()), encoding="utf-8")
        for name, preds in request["runs"].items():
            pred_path = Path(tmp) / f"{name}.jsonl"
            pred_path.write_text("".join(json.dumps({"id": p["id"], "answer": p["answer"], "lang": lang},
                                                    ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")
            result = backbone.evaluate(str(gold_path), str(pred_path), "dev",
                                       submission_metadata=[{"name": "Language", "value": lang}])
            answers = {p["id"]: clean(p["answer"]) for p in preds}
            ids = sorted(gold)
            nz = [i for i in ids if answers[i]]
            per_item = {i: 0.0 for i in ids}
            if nz:
                _, _, f1 = backbone.get_scorer().score([answers[i] for i in nz], [clean(gold[i]) for i in nz],
                                                       verbose=False, batch_size=getattr(backbone, "BATCH_SIZE", 64))
                for i, f in zip(nz, f1):
                    per_item[i] = float(f)
            out["runs"][name] = {"official": result["submission_result"], "meta": result["submission_metadata"],
                                 "per_item_f1": per_item}
    Path(response_path).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--worker":
    _worker(sys.argv[2], sys.argv[3])
