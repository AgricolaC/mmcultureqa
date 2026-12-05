import json
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from mmcqa_tr.checkpoint import export_submission
from mmcqa_tr.data import load_rows, make_floor_predictions, tag_answer_type
from mmcqa_tr.eval_utils import (
    filter_gold_for_predictions,
    paired_bootstrap_ci,
    run_official_format_checker,
    score_raw_and_cleaned,
    score_with_official_backbone,
    scorer_env,
    summarize_by_category,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_JSONL = REPO_ROOT / "data" / "mmcqa" / "rows" / "qa_turkey_dev_tr.jsonl"
OFFICIAL = os.environ.get("MMCQA_OFFICIAL_REPO")
SCORER_PY = os.environ.get("MMCQA_SCORER_PYTHON")
needs_official = pytest.mark.skipif(not OFFICIAL, reason="MMCQA_OFFICIAL_REPO is not set")
needs_scorer = pytest.mark.skipif(
    not (OFFICIAL and SCORER_PY and DEV_JSONL.exists()),
    reason="needs MMCQA_OFFICIAL_REPO, MMCQA_SCORER_PYTHON (pinned bert_score env) and data/mmcqa/",
)


def _gold(n=100):
    answers = ["2", "Tuğla", "YHT", "Sol alt", "Ahşap"]
    questions = ["Kaç kişi var?", "Duvar neden yapılmıştır?", "Tabelada ne yazıyor?", "Nerede?", "Malzeme?"]
    return [{"id": f"{i:04d}", "image": f"images/{i:04d}.jpg", "question": questions[i % 5],
             "answer": answers[i % 5]} for i in range(n)]


# ----------------------------------------------------------------------------- filtering
def test_filter_aligns_25_item_smoke_subset():
    gold = _gold(100)
    preds = [{"id": r["id"], "answer": r["answer"]} for r in random.Random(1).sample(gold, 25)]
    g, p = filter_gold_for_predictions(gold, preds)
    assert len(g) == len(p) == 25
    assert [r["id"] for r in g] == [r["id"] for r in p] == sorted(r["id"] for r in preds)


def test_filter_drops_predictions_without_gold():
    gold = _gold(10)
    g, p = filter_gold_for_predictions(gold, [{"id": "0001", "answer": "x"}, {"id": "zzz", "answer": "y"}])
    assert [r["id"] for r in g] == [r["id"] for r in p] == ["0001"]


def test_filter_raises_on_empty_intersection_and_duplicates():
    with pytest.raises(ValueError, match="no prediction ids"):
        filter_gold_for_predictions(_gold(5), [{"id": "zzz", "answer": "y"}])
    with pytest.raises(ValueError, match="duplicate"):
        filter_gold_for_predictions(_gold(5), [{"id": "0001", "answer": "a"}, {"id": "0001", "answer": "b"}])


# ----------------------------------------------------------------------------- categories & bootstrap
def test_summarize_by_category():
    gold = _gold(10)
    per_item = {r["id"]: (1.0 if r["answer"] == "2" else 0.5) for r in gold[:8]}
    summary = summarize_by_category(gold, per_item)
    assert summary["integer_count"] == {"n": 2, "mean_f1": 1.0}
    assert summary["short_1word"]["n"] == 3  # Tuğla x2, Ahşap x1 among the first 8
    assert summary["short_1word"]["mean_f1"] == 0.5
    assert sum(v["n"] for v in summary.values()) == 8
    assert set(summary) == {tag_answer_type(r) for r in gold[:8]}


def test_paired_bootstrap_positive_lift():
    rng = random.Random(0)
    a = [rng.uniform(0.4, 0.9) for _ in range(300)]
    b = [x - 0.05 + rng.uniform(-0.02, 0.02) for x in a]
    ci = paired_bootstrap_ci(a, b, n_boot=1000)
    assert ci["diff_mean"] == pytest.approx(sum(a) / 300 - sum(b) / 300)
    assert 0 < ci["ci_low"] < ci["diff_mean"] < ci["ci_high"]
    assert ci["p_two_sided"] < 0.01
    assert ci == paired_bootstrap_ci(a, b, n_boot=1000)


def test_paired_bootstrap_identical_scores():
    a = [0.5, 0.7, 0.9, 0.6]
    ci = paired_bootstrap_ci(a, list(a))
    assert ci == {"diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}


def test_paired_bootstrap_ignores_float_noise_between_identical_predictions():
    # BERTScore re-scoring the same answers differs by ~1e-8; that must not read as significant.
    a = [0.5 + i / 1000 for i in range(300)]
    b = [x - 3e-8 for x in a]
    ci = paired_bootstrap_ci(a, b, n_boot=500)
    assert ci == {"diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}


def test_paired_bootstrap_rejects_unpaired_input():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1, 0.2], [0.1])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [])


# ----------------------------------------------------------------------------- scorer subprocess
def test_scorer_env_forces_cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    assert scorer_env(True)["CUDA_VISIBLE_DEVICES"] == ""
    assert scorer_env(False)["CUDA_VISIBLE_DEVICES"] == "0"
    assert scorer_env(True)["MPLBACKEND"] == "Agg"


FAKE_BACKBONE = textwrap.dedent('''
    """Stand-in for the official backbone.py with the same interface and id checks."""
    import json
    BATCH_SIZE = 64
    MAX_CHARS = 5000
    _S = None

    class _Scorer:
        def score(self, cands, refs, verbose=False, batch_size=64):
            f = [1.0 if c == r else 0.5 if c.lower() == r.lower() else 0.25 for c, r in zip(cands, refs)]
            return f, f, f

    def get_scorer():
        global _S
        _S = _S or _Scorer()
        return _S

    def _clean(x):
        return "" if x is None else str(x).strip()[:MAX_CHARS]

    def evaluate(gold_file, pred_file, phase, **kwargs):
        gold = {json.loads(l)["id"]: json.loads(l) for l in open(gold_file, encoding="utf-8") if l.strip()}
        preds = {}
        for l in open(pred_file, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r["id"] in preds:
                    raise ValueError(f"duplicate id {r['id']!r}")
                preds[r["id"]] = _clean(r["answer"])
        if set(preds) != set(gold):
            raise ValueError(f"id mismatch with the gold set of this phase: missing={len(set(gold) - set(preds))}")
        ids = sorted(gold)
        cands = [preds[i] for i in ids]
        refs = [_clean(gold[i]["answer"]["tr"]) for i in ids]
        f = [get_scorer().score([c], [r])[2][0] if c else 0.0 for c, r in zip(cands, refs)]
        block = {"BERTScore-F1": round(sum(f) / len(f), 6), "Coverage": round(sum(map(bool, cands)) / len(ids), 4)}
        return {"result": [{"tr": block}], "submission_result": block,
                "submission_metadata": {"n_items": len(ids)}}
''')


@pytest.fixture
def fake_repo(tmp_path):
    (tmp_path / "official" / "scorer").mkdir(parents=True)
    (tmp_path / "official" / "scorer" / "backbone.py").write_text(FAKE_BACKBONE, encoding="utf-8")
    return tmp_path / "official"


def test_score_smoke_subset_does_not_hit_id_mismatch(fake_repo, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    gold = _gold(100)
    preds = [{"id": r["id"], "answer": r["answer"] if i % 2 else r["answer"].lower()}
             for i, r in enumerate(gold[:25])]
    preds[3]["answer"] = ""
    res = score_with_official_backbone(gold, preds, fake_repo)
    assert res["n"] == 25
    assert set(res["per_item_f1"]) == {p["id"] for p in preds}
    assert res["per_item_f1"][preds[3]["id"]] == 0.0
    mean = sum(res["per_item_f1"].values()) / 25
    assert res["official"]["BERTScore-F1"] == pytest.approx(mean, abs=1e-6)
    assert res["parity_abs_diff"] <= 1e-6
    assert res["scorer_env"]["CUDA_VISIBLE_DEVICES"] == ""


def test_score_without_force_cpu_keeps_env(fake_repo, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    res = score_with_official_backbone(_gold(5), [{"id": "0000", "answer": "2"}], fake_repo, force_cpu=False)
    assert res["scorer_env"]["CUDA_VISIBLE_DEVICES"] == "0"


def test_score_raw_and_cleaned_reports_lift(fake_repo):
    gold = _gold(20)
    records = {r["id"]: {"id": r["id"], "raw_answer": f"cevap: {r['answer'].lower()}."} for r in gold}
    res = score_raw_and_cleaned(gold, records, fake_repo)
    assert res["n"] == 20
    assert res["cleaned"]["official"]["BERTScore-F1"] > res["raw"]["official"]["BERTScore-F1"]
    assert res["lift"] == pytest.approx(res["cleaned"]["official"]["BERTScore-F1"]
                                        - res["raw"]["official"]["BERTScore-F1"])
    assert set(res["raw"]["per_item_f1"]) == set(res["cleaned"]["per_item_f1"]) == set(records)


def test_scorer_failure_is_visible(fake_repo):
    (fake_repo / "scorer" / "backbone.py").write_text("raise ImportError('no bert_score')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no bert_score") as exc_info:
        score_with_official_backbone(_gold(5), [{"id": "0000", "answer": "2"}], fake_repo)
    assert sys.executable in str(exc_info.value)


FAKE_CHECKER = textwrap.dedent('''
    import argparse, json, sys
    p = argparse.ArgumentParser(); p.add_argument("--pred"); p.add_argument("--lang"); p.add_argument("--ids", nargs="*")
    a = p.parse_args()
    rows = [json.loads(l) for l in open(a.pred) if l.strip()]
    ids = {json.loads(l)["id"] for f in a.ids for l in open(f) if l.strip()}
    if {r["id"] for r in rows} != ids:
        print("\\nERROR: id mismatch"); sys.exit(1)
    print("track  : " + a.lang); print("\\nformat OK")
''')


def test_run_official_format_checker_with_stand_in(tmp_path):
    repo = tmp_path / "official"
    (repo / "format_checker").mkdir(parents=True)
    (repo / "format_checker" / "check_format.py").write_text(FAKE_CHECKER, encoding="utf-8")
    ids = tmp_path / "ids.jsonl"
    ids.write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
    pred = tmp_path / "p.jsonl"
    pred.write_text('{"id": "a", "answer": "x", "lang": "tr"}\n{"id": "b", "answer": "y", "lang": "tr"}\n',
                    encoding="utf-8")
    ok, log = run_official_format_checker(pred, ids, repo)
    assert ok and "format OK" in log
    pred.write_text('{"id": "a", "answer": "x", "lang": "tr"}\n', encoding="utf-8")
    ok, log = run_official_format_checker(pred, ids, repo)
    assert not ok and "id mismatch" in log


# ----------------------------------------------------------------------------- opt-in: the real official code
@needs_official
def test_real_format_checker_accepts_exported_zip(tmp_path):
    gold = _gold(30)
    ids = tmp_path / "ids.jsonl"
    ids.write_text("".join(json.dumps({"id": r["id"]}) + "\n" for r in gold), encoding="utf-8")
    records = {r["id"]: {"id": r["id"], "raw_answer": r["answer"] + "."} for r in gold}
    zpath = export_submission(records, [r["id"] for r in gold], tmp_path / "prediction_qa_tr_dev.jsonl")
    ok, log = run_official_format_checker(zpath, ids, Path(OFFICIAL))
    assert ok, log
    assert "match the split exactly (30)" in log


def _score_py(gold_rows, pred_rows, tmp_path, name):
    gold_path = tmp_path / f"{name}_gold_dev_tr.jsonl"
    gold_path.write_text("".join(json.dumps({"id": r["id"], "answer": r["answer"]}, ensure_ascii=False) + "\n"
                                 for r in gold_rows), encoding="utf-8")
    pred_path = tmp_path / f"{name}_pred.jsonl"
    pred_path.write_text("".join(json.dumps({"id": p["id"], "answer": p["answer"], "lang": "tr"},
                                            ensure_ascii=False) + "\n" for p in pred_rows), encoding="utf-8")
    out = tmp_path / f"{name}.score.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run([SCORER_PY, str(Path(OFFICIAL) / "scorer" / "score.py"), "--gold", str(gold_path),
                           "--pred", str(pred_path), "--lang", "tr", "--out", str(out)],
                          capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(out.read_text(encoding="utf-8"))["submission_result"]


@needs_scorer
@pytest.mark.parametrize(("mode", "expected_f1"), [("two_rule", 0.560631), ("const_2", 0.496828)])
def test_real_scorer_parity_with_score_py_on_full_dev(tmp_path, mode, expected_f1):
    gold = load_rows(DEV_JSONL)
    preds = [{"id": i, "answer": a} for i, a in make_floor_predictions(gold, mode).items()]
    res = score_with_official_backbone(gold, preds, Path(OFFICIAL), python_executable=SCORER_PY)
    reference = _score_py(gold, preds, tmp_path, mode)
    assert res["n"] == 998
    assert res["official"]["BERTScore-F1"] == reference["BERTScore-F1"] == expected_f1
    assert res["parity_abs_diff"] <= 1e-4
    assert res["scorer_env"]["CUDA_VISIBLE_DEVICES"] == ""


@needs_scorer
def test_real_scorer_parity_on_25_item_smoke_subset(tmp_path):
    gold = load_rows(DEV_JSONL)
    sub = gold[:25]
    preds = [{"id": r["id"], "answer": r["answer"] + "."} for r in sub]
    res = score_with_official_backbone(gold, preds, Path(OFFICIAL), python_executable=SCORER_PY)
    reference = _score_py(sub, preds, tmp_path, "smoke25")
    assert res["n"] == 25
    assert res["official"]["BERTScore-F1"] == reference["BERTScore-F1"]
    assert abs(sum(res["per_item_f1"].values()) / 25 - reference["BERTScore-F1"]) <= 1e-4
