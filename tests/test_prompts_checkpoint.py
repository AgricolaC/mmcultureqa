import json
import zipfile

import pytest

from mmcqa_tr.checkpoint import append_checkpoint_record, export_submission, load_checkpoint_jsonl
from mmcqa_tr.prompts import OMNI_SYSTEM, PROMPT_PRESETS, build_prompt, prompt_parts

Q = "Cezvenin ön yüzünde hangi kelime yazmaktadır?"
SHOTS = [
    {"id": "t1", "question": "Kaç kişi var?", "answer": "2"},
    {"id": "t2", "question": "Hangi kelime yazılıdır?", "answer": "Zade"},
    {"id": "t3", "question": "Duvar neden yapılmıştır?", "answer": "Tuğla"},
    {"id": "t4", "question": "Kedi nerede?", "answer": "Sol alt"},
]


# ----------------------------------------------------------------------------- prompts
def test_presets_present():
    assert set(PROMPT_PRESETS) == {
        "official_notebook",
        "official_tr",
        "concise_tr",
        "concise_tr_fewshot",
        "vlmeval_en_tr",
        "concise_tr_clean",
        "dynamic_fewshot_tr",
        "vlmeval_dynamic_tr",
        "vlmeval_dynamic_ocr_routed_tr",
        "dynamic_ocr_routed_tr",
    }


def test_new_clean_and_vlmeval_presets():
    en_parts = prompt_parts(Q, "vlmeval_en_tr")
    assert en_parts[0] == Q and "single word or short phrase" in en_parts[1]
    tr_parts = prompt_parts(Q, "concise_tr_clean")
    assert tr_parts[0] == Q and "rakamlarla" in tr_parts[1] and "ör." not in tr_parts[1]
    dyn_parts = prompt_parts(Q, "dynamic_fewshot_tr", few_shot=SHOTS)
    assert dyn_parts[1:] == tr_parts and dyn_parts[0].startswith("Örnek")
    vlm_dyn = prompt_parts(Q, "vlmeval_dynamic_tr", few_shot=SHOTS)
    assert vlm_dyn[1:] == en_parts and vlm_dyn[0].startswith("Örnek")
    with pytest.raises(ValueError):
        prompt_parts(Q, "dynamic_fewshot_tr")
    with pytest.raises(ValueError):
        prompt_parts(Q, "vlmeval_dynamic_tr")


def test_ocr_routed_presets_bypass_fewshot_only_on_ocr_questions():
    non_ocr_q = "Görselde kaç adet minare görülmektedir?"
    # Q asks "hangi kelime yazmaktadır?" -> routed to zero-shot concise_tr without exemplars.
    assert prompt_parts(Q, "vlmeval_dynamic_ocr_routed_tr") == prompt_parts(Q, "concise_tr")
    assert prompt_parts(Q, "vlmeval_dynamic_ocr_routed_tr", few_shot=SHOTS) == prompt_parts(Q, "concise_tr")
    assert prompt_parts(Q, "dynamic_ocr_routed_tr") == prompt_parts(Q, "concise_tr")
    # Non-OCR question keeps full few-shot exemplars + its designated header.
    assert prompt_parts(non_ocr_q, "vlmeval_dynamic_ocr_routed_tr", few_shot=SHOTS) == prompt_parts(
        non_ocr_q, "vlmeval_dynamic_tr", few_shot=SHOTS)
    assert prompt_parts(non_ocr_q, "dynamic_ocr_routed_tr", few_shot=SHOTS) == prompt_parts(
        non_ocr_q, "dynamic_fewshot_tr", few_shot=SHOTS)
    with pytest.raises(ValueError):
        prompt_parts(non_ocr_q, "vlmeval_dynamic_ocr_routed_tr")


def test_official_notebook_is_verbatim_organizer_wording():
    # baselines/baseline_qa_colab.ipynb cell 10, "tr" is not in its LANGUAGE map
    assert prompt_parts(Q, "official_notebook") == [
        Q,
        "Answer the question about the image in one or two sentences, in the question's language. "
        "Give only the answer.",
    ]


def test_official_tr_only_substitutes_language():
    assert prompt_parts(Q, "official_tr") == [
        Q,
        "Answer the question about the image in one or two sentences, in Turkish. Give only the answer.",
    ]


def test_concise_tr_is_turkish_short_answer_instruction():
    parts = prompt_parts(Q, "concise_tr")
    assert parts[0] == Q
    instruction = parts[1]
    assert "bir ila üç kelime" in instruction
    assert "nokta koyma" in instruction
    assert "cümle" in instruction


def test_concise_tr_fewshot_prepends_text_only_exemplars_and_keeps_instruction():
    parts = prompt_parts(Q, "concise_tr_fewshot", few_shot=SHOTS)
    assert parts[1:] == prompt_parts(Q, "concise_tr")
    block = parts[0]
    for shot in SHOTS:
        assert f"Soru: {shot['question']}\nCevap: {shot['answer']}" in block
    assert block.index("Zade") < block.index("Tuğla") < block.index("Sol alt")


def test_fewshot_preset_requires_exemplars_and_others_reject_them():
    with pytest.raises(ValueError):
        prompt_parts(Q, "concise_tr_fewshot")
    with pytest.raises(ValueError):
        prompt_parts(Q, "concise_tr", few_shot=SHOTS)
    with pytest.raises(KeyError):
        prompt_parts(Q, "nope")


def test_build_prompt_joins_parts():
    assert build_prompt(Q, "official_tr") == "\n".join(prompt_parts(Q, "official_tr"))
    assert build_prompt(Q, "concise_tr_fewshot", few_shot=SHOTS).startswith("Örnek")


def test_omni_system_identity_is_official():
    assert OMNI_SYSTEM.startswith("You are Qwen, a virtual human developed by the Qwen Team")


# ----------------------------------------------------------------------------- checkpoint
def _write_lines(path, lines):
    path.write_text("".join(lines), encoding="utf-8")


def test_load_missing_checkpoint_is_empty(tmp_path):
    assert load_checkpoint_jsonl(tmp_path / "none.jsonl") == ({}, 0)


def test_load_recovers_from_truncated_trailing_line(tmp_path):
    p = tmp_path / "ck.jsonl"
    _write_lines(p, [json.dumps({"id": "a", "raw_answer": "Tuğla"}) + "\n",
                     json.dumps({"id": "b", "raw_answer": "2"}) + "\n",
                     '{"id": "c", "raw_ans'])
    records, dropped = load_checkpoint_jsonl(p)
    assert set(records) == {"a", "b"}
    assert dropped == 1


def test_load_counts_corrupt_and_idless_lines(tmp_path):
    p = tmp_path / "ck.jsonl"
    _write_lines(p, ["not json\n", json.dumps([1, 2]) + "\n", json.dumps({"answer": "x"}) + "\n",
                     "\n", json.dumps({"id": "a", "raw_answer": "x"}) + "\n"])
    records, dropped = load_checkpoint_jsonl(p)
    assert list(records) == ["a"]
    assert dropped == 3


def test_load_dedupes_keeping_latest_non_empty(tmp_path):
    p = tmp_path / "ck.jsonl"
    _write_lines(p, [json.dumps({"id": "a", "raw_answer": "", "error": "OOM"}) + "\n",
                     json.dumps({"id": "a", "raw_answer": "Tuğla"}) + "\n",
                     json.dumps({"id": "b", "raw_answer": "Eski"}) + "\n",
                     json.dumps({"id": "b", "raw_answer": "Yeni"}) + "\n",
                     json.dumps({"id": "c", "raw_answer": "Dolu"}) + "\n",
                     json.dumps({"id": "c", "raw_answer": "", "error": "x"}) + "\n",
                     json.dumps({"id": "d", "raw_answer": ""}) + "\n"])
    records, dropped = load_checkpoint_jsonl(p)
    assert dropped == 0
    assert records["a"]["raw_answer"] == "Tuğla"   # retried failure overwrites earlier empty
    assert records["b"]["raw_answer"] == "Yeni"    # latest wins
    assert records["c"]["raw_answer"] == "Dolu"    # a later empty never erases an answer
    assert records["d"]["raw_answer"] == ""        # all-empty ids stay visible for retry


def test_append_writes_one_line_and_repairs_unterminated_tail(tmp_path):
    p = tmp_path / "ck.jsonl"
    _write_lines(p, [json.dumps({"id": "a", "raw_answer": "x"}) + "\n", '{"id": "b", "raw'])
    append_checkpoint_record(p, {"id": "b", "raw_answer": "Ahşap"})
    append_checkpoint_record(p, {"id": "c", "raw_answer": "İstanbul"})
    records, dropped = load_checkpoint_jsonl(p)
    assert dropped == 1
    assert records["b"]["raw_answer"] == "Ahşap"
    assert records["c"]["raw_answer"] == "İstanbul"
    assert "İstanbul" in p.read_text(encoding="utf-8")  # ensure_ascii=False


def test_append_creates_parent_dirs(tmp_path):
    p = tmp_path / "runs" / "r0" / "ck.jsonl"
    append_checkpoint_record(p, {"id": "a", "raw_answer": "x"})
    assert load_checkpoint_jsonl(p)[0]["a"]["raw_answer"] == "x"


# ----------------------------------------------------------------------------- export
RECORDS = {
    "a": {"id": "a", "raw_answer": "tuğla.", "clean_answer": "Tuğla"},
    "b": {"id": "b", "raw_answer": "2", "clean_answer": "2"},
}


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_export_writes_expected_order_and_zip(tmp_path):
    out = tmp_path / "prediction_qa_tr_devtest.jsonl"
    zpath = export_submission(RECORDS, ["b", "a"], out)
    assert zpath == tmp_path / "prediction_qa_tr_devtest.zip"
    assert _read_jsonl(out) == [{"id": "b", "answer": "2", "lang": "tr"},
                                {"id": "a", "answer": "Tuğla", "lang": "tr"}]
    with zipfile.ZipFile(zpath) as zf:
        assert zf.namelist() == ["prediction.jsonl"]
        assert zf.read("prediction.jsonl").decode("utf-8") == out.read_text(encoding="utf-8")


def test_export_raw_answers_without_zip(tmp_path):
    out = tmp_path / "raw.jsonl"
    assert export_submission(RECORDS, ["a", "b"], out, use_cleaned=False, make_zip=False) == out
    assert [r["answer"] for r in _read_jsonl(out)] == ["tuğla.", "2"]
    assert not (tmp_path / "raw.zip").exists()


@pytest.mark.parametrize(("expected", "match"), [(["a", "b", "c"], "missing"), (["a"], "extra"),
                                                 (["a", "a", "b"], "duplicate")])
def test_export_hard_fails_on_id_mismatch(tmp_path, expected, match):
    out = tmp_path / "p.jsonl"
    with pytest.raises(ValueError, match=match):
        export_submission(RECORDS, expected, out)
    assert not out.exists()


def test_export_recleans_from_raw_answer_ignoring_stale_clean_answer(tmp_path):
    recs = {"a": {"id": "a", "raw_answer": "1204 1349 - 1204 = 145 Cevap: 145", "clean_answer": "stale echo"}}
    out = tmp_path / "p.jsonl"
    export_submission(recs, ["a"], out, use_cleaned=True, make_zip=False)
    assert _read_jsonl(out) == [{"id": "a", "answer": "145", "lang": "tr"}]
