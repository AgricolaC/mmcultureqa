"""Exact weighted Minimum Bayes Risk (MBR) consensus under mmBERT-base L17 BERTScore-F1.

For each item with candidate answers ``c_1, ..., c_M`` and non-negative system weights
``w_1, ..., w_M``, unique candidates ``u_1, ..., u_K`` receive combined weights
``W_k = sum_{m: c_m == u_k} w_m`` and expected utility::

    U(u_a) = sum_{b=1..K} W_b * BERTScore_F1(u_a, u_b)

with ``BERTScore_F1(u, u) = 1.0``. All unique unordered pairs ``(u_a, u_b)`` across
items with ``K >= 3`` are deduplicated and scored in a single batched subprocess call
to the official ``scorer/backbone.py`` (``jhu-clsp/mmBERT-base``, layer 17), keeping
top-level imports pure stdlib so tests run without GPU wheels.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

if __name__ != "__main__":
    from .postprocess import clean_tr_answer

SimilarityFn = Callable[[list[tuple[str, str]]], list[float]]


def _extract_answer(record: dict | None, *, use_cleaned: bool) -> str:
    if not record:
        return ""
    raw = record.get("raw_answer")
    if raw is None:
        raw = record.get("answer")
    if not use_cleaned:
        return str(raw or "").strip()
    if raw is not None:
        return clean_tr_answer(str(raw)).strip()
    return clean_tr_answer(str(record.get("clean_answer") or "")).strip()


def _aggregate_candidates(candidates: list[str], weights: list[float]) -> tuple[list[str], list[float]]:
    if len(candidates) != len(weights) or not candidates:
        raise ValueError("candidates and weights must be non-empty and have equal length")
    if any(w < 0 for w in weights):
        raise ValueError("system weights must be non-negative")
    # Drop empty candidates whenever at least one non-empty candidate exists (empty scores 0 on EvalAI).
    non_empty = [(c, float(w)) for c, w in zip(candidates, weights) if c.strip()]
    pairs = non_empty if non_empty else [("", 1.0)]
    unique: list[str] = []
    agg: dict[str, float] = {}
    for cand, weight in pairs:
        if cand not in agg:
            unique.append(cand)
            agg[cand] = 0.0
        agg[cand] += weight
    return unique, [agg[u] for u in unique]


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def select_mbr_candidate(candidates: list[str], weights: list[float],
                         pair_sim: dict[tuple[str, str], float] | None = None) -> tuple[str, float]:
    """Return ``(best_candidate, expected_utility)`` under exact weighted MBR."""
    unique, w = _aggregate_candidates(candidates, weights)
    total_w = sum(w) or 1.0
    if len(unique) == 1:
        return unique[0], 1.0
    # BERTScore-F1 is symmetric: for 2 unique candidates, U(u0) - U(u1) = (w0 - w1) * (1 - s),
    # so the strictly heavier candidate always wins without needing s < 1.
    if len(unique) == 2 and w[0] != w[1]:
        best_idx = 0 if w[0] > w[1] else 1
        other_idx = 1 - best_idx
        sim = (pair_sim or {}).get(_pair_key(unique[0], unique[1]), 0.0)
        return unique[best_idx], (w[best_idx] + w[other_idx] * sim) / total_w

    sim_map = pair_sim or {}
    best_idx, best_util = 0, -1.0
    for i, ui in enumerate(unique):
        util = 0.0
        for j, uj in enumerate(unique):
            s = 1.0 if i == j else float(sim_map[_pair_key(ui, uj)])
            util += w[j] * s
        util /= total_w
        if (util > best_util + 1e-12
                or (abs(util - best_util) <= 1e-12 and w[i] > w[best_idx] + 1e-12)):
            best_idx, best_util = i, util
    return unique[best_idx], best_util


def official_mmbert_similarity_fn(repo_dir: Path, *, force_cpu: bool = True,
                                  python_executable: str | None = None) -> SimilarityFn:
    """Return a batched similarity callable backed by official ``scorer/backbone.py``."""
    repo_resolved = str(Path(repo_dir).resolve())

    def _score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        env = dict(os.environ)
        env["MPLBACKEND"] = "Agg"
        if force_cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        with tempfile.TemporaryDirectory(prefix="mmcqa_mbr_") as tmp:
            req, resp = Path(tmp) / "req.json", Path(tmp) / "resp.json"
            req.write_text(json.dumps({"repo_dir": repo_resolved, "pairs": pairs}, ensure_ascii=False),
                           encoding="utf-8")
            cmd = [python_executable or sys.executable, str(Path(__file__).resolve()),
                   "--worker", str(req), str(resp)]
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
            if proc.returncode != 0 or not resp.exists():
                tail = (proc.stdout[-1500:] + "\n" + proc.stderr[-3000:]).strip()
                raise RuntimeError(f"MBR scorer subprocess failed (exit {proc.returncode}, python={cmd[0]}):\n{tail}")
            return [float(x) for x in json.loads(resp.read_text(encoding="utf-8"))["f1"]]

    return _score_pairs


def mbr_consensus(
    systems: list[tuple[str, dict[str, dict], float]],
    expected_ids: list[str],
    *,
    similarity_fn: SimilarityFn | None = None,
    repo_dir: Path | None = None,
    use_cleaned: bool = True,
    force_cpu: bool = True,
    python_executable: str | None = None,
) -> tuple[dict[str, dict], dict]:
    """Combine multiple systems with exact weighted MBR consensus over ``expected_ids``.

    Returns ``(records_by_id, stats)`` where ``records_by_id`` matches checkpoint format
    for direct use with ``score_raw_and_cleaned`` and ``export_submission``.
    """
    if not systems:
        raise ValueError("systems must be non-empty")
    if similarity_fn is None:
        if repo_dir is None:
            raise ValueError("pass either similarity_fn or repo_dir")
        similarity_fn = official_mmbert_similarity_fn(
            repo_dir, force_cpu=force_cpu, python_executable=python_executable)

    names = [s[0] for s in systems]
    weights = [float(s[2]) for s in systems]
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("system weights must be non-negative with positive sum")

    per_item: dict[str, tuple[list[str], list[str], list[float]]] = {}
    needed_pairs: set[tuple[str, str]] = set()
    n_unanimous = n_two_way = n_mbr_scored = 0

    for raw_id in expected_ids:
        rid = str(raw_id)
        cands = [_extract_answer(recs.get(rid), use_cleaned=use_cleaned) for _, recs, _ in systems]
        unique, agg_w = _aggregate_candidates(cands, weights)
        per_item[rid] = (cands, unique, agg_w)
        if len(unique) == 1:
            n_unanimous += 1
        elif len(unique) == 2 and agg_w[0] != agg_w[1]:
            n_two_way += 1
        else:
            n_mbr_scored += 1
            for i in range(len(unique)):
                for j in range(i + 1, len(unique)):
                    needed_pairs.add(_pair_key(unique[i], unique[j]))

    ordered_pairs = sorted(needed_pairs)
    sim_map: dict[tuple[str, str], float] = {}
    if ordered_pairs:
        scores = similarity_fn(ordered_pairs)
        if len(scores) != len(ordered_pairs):
            raise RuntimeError(f"similarity_fn returned {len(scores)} scores for {len(ordered_pairs)} pairs")
        sim_map = dict(zip(ordered_pairs, scores))

    records: dict[str, dict] = {}
    picked_from: dict[str, int] = {name: 0 for name in names}
    for raw_id in expected_ids:
        rid = str(raw_id)
        cands, _, _ = per_item[rid]
        winner, util = select_mbr_candidate(cands, weights, sim_map)
        for name, cand in zip(names, cands):
            if cand == winner:
                picked_from[name] += 1
                break
        records[rid] = {
            "id": rid,
            "raw_answer": winner,
            "clean_answer": clean_tr_answer(winner) if use_cleaned else winner,
            "mbr_utility": round(util, 6),
            "mbr_candidates": dict(zip(names, cands)),
        }

    stats = {
        "n_items": len(expected_ids),
        "n_unanimous": n_unanimous,
        "n_two_way_fast": n_two_way,
        "n_mbr_scored": n_mbr_scored,
        "n_unique_pairs_scored": len(ordered_pairs),
        "weights": dict(zip(names, weights)),
        "picked_from_primary_match": picked_from,
    }
    return records, stats


def _worker_main(req_path: Path, resp_path: Path) -> None:
    req = json.loads(req_path.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(req["repo_dir"]) / "scorer"))
    import backbone  # type: ignore[import-not-found]

    pairs = req["pairs"]
    cands = [backbone._clean(a) for a, _ in pairs]
    refs = [backbone._clean(b) for _, b in pairs]
    scorer = backbone.get_scorer()
    _, _, f1 = scorer.score(cands, refs)
    out = {"f1": [float(v) for v in f1.tolist()]}
    resp_path.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _worker_main(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("usage: python -m mmcqa_tr.mbr --worker <req.json> <resp.json>")
