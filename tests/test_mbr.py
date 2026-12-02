import pytest

from mmcqa_tr.mbr import mbr_consensus, official_mmbert_similarity_fn, select_mbr_candidate


def _char_jaccard(pairs: list[tuple[str, str]]) -> list[float]:
    scores = []
    for a, b in pairs:
        sa, sb = set(a.lower()), set(b.lower())
        scores.append(len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0)
    return scores


def test_select_mbr_unanimous_and_two_way_fast_path():
    assert select_mbr_candidate(["Tuğla", "Tuğla"], [1.0, 1.0]) == ("Tuğla", 1.0)
    # Two-way asymmetric weights pick heavier without requiring pair_sim.
    ans, _ = select_mbr_candidate(["Tuğla", "Ahşap"], [1.5, 1.0])
    assert ans == "Tuğla"
    # Drops empty candidates whenever non-empty exists.
    assert select_mbr_candidate(["", "Tuğla"], [2.0, 1.0]) == ("Tuğla", 1.0)


def test_select_mbr_picks_semantic_centroid_over_outliers():
    # Three distinct answers with equal weights: "Altın sarısı" is close to both "Altın" and "Sarı",
    # whereas "Altın" and "Sarı" are far from each other -> MBR picks "Altın sarısı"!
    cands = ["Altın", "Altın sarısı", "Sarı"]
    weights = [1.0, 1.0, 1.0]
    pair_sim = {
        ("Altın", "Altın sarısı"): 0.88,
        ("Altın sarısı", "Sarı"): 0.86,
        ("Altın", "Sarı"): 0.50,
    }
    winner, util = select_mbr_candidate(cands, weights, pair_sim)
    assert winner == "Altın sarısı"
    assert util == pytest.approx((1.0 + 0.88 + 0.86) / 3.0)


def test_mbr_consensus_batches_unique_pairs_and_recleans_records():
    calls = []

    def recording_sim(pairs):
        calls.append(list(pairs))
        return _char_jaccard(pairs)

    sys_a = {
        "q1": {"id": "q1", "raw_answer": "tuğla."},               # unanimous after clean
        "q2": {"id": "q2", "raw_answer": "Altın"},                # 3-way MBR
        "q3": {"id": "q3", "raw_answer": "2"},                    # 2-way fast path
    }
    sys_b = {
        "q1": {"id": "q1", "raw_answer": "Tuğla"},
        "q2": {"id": "q2", "raw_answer": "Altın sarısı"},
        "q3": {"id": "q3", "raw_answer": "3"},
    }
    sys_c = {
        "q1": {"id": "q1", "raw_answer": "Cevap: Tuğla"},
        "q2": {"id": "q2", "raw_answer": "Sarı"},
        "q3": {"id": "q3", "raw_answer": "2"},
    }
    records, stats = mbr_consensus(
        [("a", sys_a, 1.2), ("b", sys_b, 1.0), ("c", sys_c, 0.8)],
        ["q1", "q2", "q3"],
        similarity_fn=recording_sim,
    )
    assert len(calls) == 1  # single batched call for all 3-way items
    assert stats["n_unanimous"] == 1
    assert stats["n_two_way_fast"] == 1
    assert stats["n_mbr_scored"] == 1
    assert stats["n_unique_pairs_scored"] == 3
    assert records["q1"]["clean_answer"] == "Tuğla"
    assert records["q2"]["clean_answer"] == "Altın sarısı"
    assert records["q3"]["clean_answer"] == "2"


def test_mbr_consensus_rejects_bad_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        mbr_consensus([], ["q1"], similarity_fn=_char_jaccard)
    with pytest.raises(ValueError, match="weights"):
        mbr_consensus([("a", {}, -1.0)], ["q1"], similarity_fn=_char_jaccard)
    with pytest.raises(ValueError, match="similarity_fn or repo_dir"):
        mbr_consensus([("a", {}, 1.0)], ["q1"])


def test_official_mmbert_similarity_subprocess_worker(tmp_path):
    scorer_dir = tmp_path / "scorer"
    scorer_dir.mkdir()
    (scorer_dir / "backbone.py").write_text(
        "class _Tensor:\n"
        "    def __init__(self, vals): self._vals = vals\n"
        "    def tolist(self): return self._vals\n"
        "class _Scorer:\n"
        "    def score(self, cands, refs):\n"
        "        f1 = [1.0 if a == b else 0.5 for a, b in zip(cands, refs)]\n"
        "        return None, None, _Tensor(f1)\n"
        "def _clean(s): return s.strip().lower()\n"
        "def get_scorer(): return _Scorer()\n",
        encoding="utf-8",
    )
    sim_fn = official_mmbert_similarity_fn(tmp_path, force_cpu=False)
    assert sim_fn([("Tuğla", "tuğla"), ("Altın", "Sarı")]) == [1.0, 0.5]
