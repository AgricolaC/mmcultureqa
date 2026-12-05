from pathlib import Path

import pytest

from mmcqa_tr.data import load_rows
from mmcqa_tr.postprocess import turkish_lower
from mmcqa_tr.retriever import QuestionTemplateRetriever, featurize_tr_question, is_multi_part_question

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "mmcqa"
HAS_LOCAL_DATA = (DATA_ROOT / "rows" / "qa_turkey_train_tr.jsonl").is_file() and (
    DATA_ROOT / "rows" / "qa_turkey_dev_tr.jsonl"
).is_file()


def _synthetic_train():
    return [
        {"id": "c1", "image": "images/c1.jpg", "question": "Büyük caminin toplam kaç adet minaresi görülmektedir?", "answer": "2"},
        {"id": "c2", "image": "images/c2.jpg", "question": "Tarihi caminin toplam kaç adet minaresi görülmektedir?", "answer": "2"},
        {"id": "c3", "image": "images/c3.jpg", "question": "Sahildeki caminin toplam kaç adet minaresi görülmektedir?", "answer": "4"},
        {"id": "c4", "image": "images/c4.jpg", "question": "Meydandaki caminin toplam kaç adet minaresi görülmektedir?", "answer": "6"},
        {"id": "c5", "image": "images/c5.jpg", "question": "Küçük caminin kaç adet minaresi bulunmaktadır?", "answer": "1"},
        {"id": "m1", "image": "images/m1.jpg", "question": "Tabelada hangi kelime yazmaktadır ve altında hangi ülkenin bayrağı vardır?", "answer": "MÜZE; Türkiye"},
        {"id": "m2", "image": "images/m2.jpg", "question": "Sırasıyla hangi iki renk ve hangi sembol görülmektedir?", "answer": "Kırmızı ve beyaz; hilal"},
        {"id": "m3", "image": "images/m3.jpg", "question": "Şişede hangi marka yazmaktadır ve hangi şehir adı geçmektedir?", "answer": "Dralle; Hamburg"},
        {"id": "m4", "image": "images/m4.jpg", "question": "Üstte hangi harf yazılıdır ve altta hangi şekil vardır?", "answer": "A; Üçgen"},
        {"id": "o1", "image": "images/o1.jpg", "question": "Cezvenin üzerinde el yazısıyla hangi kelime yazmaktadır?", "answer": "Zade"},
    ]


def test_is_multi_part_question():
    assert is_multi_part_question("Ön plandaki iki şerit sırasıyla hangi renklerdedir?")
    assert is_multi_part_question("Bordürde hangi ifade yazmaktadır ve alt kısımda hangi ülkenin bayrağı vardır?")
    assert not is_multi_part_question("Caminin toplam kaç adet minaresi görülmektedir?")
    assert not is_multi_part_question("Sarnıcın kemer ve tonozlarında ana yapı malzemesi nedir?")


def test_featurizer_weights_tail_and_structural_signals():
    f = featurize_tr_question("Bordürde hangi ifade yazmaktadır ve altta hangi bayrak vardır?")
    assert f["struct:multi_part"] == 5.0
    assert f["struct:ocr"] == 3.0
    assert f["tw:vardır"] == 3.0


def test_retriever_enforces_unique_answers_and_leakage_lock():
    train = _synthetic_train()
    ret = QuestionTemplateRetriever(train)
    assert ret.fingerprint.startswith("sov_tfidf_v1:")

    # Query matching c1/c2 exactly by id, image, or text must never leak; answers must be strictly distinct.
    query = {"id": "c1", "image": "images/c2.jpg", "question": "Büyük caminin toplam kaç adet minaresi görülmektedir?"}
    picked = ret.retrieve(query, k=4)
    assert len(picked) == 4
    assert all(r["id"] not in {"c1", "c2"} for r in picked)
    ans = [turkish_lower(r["answer"]) for r in picked]
    assert len(set(ans)) == 4
    # Distinct counting answers (4, 6, 1) should be prioritized over duplicate "2".
    assert {"4", "6", "1"}.issubset(set(ans))


def test_retriever_matches_multipart_template():
    ret = QuestionTemplateRetriever(_synthetic_train())
    q = {"id": "q_mp", "image": "images/q.jpg",
         "question": "Çelenkte hangi ifade yazmaktadır ve altında hangi ülkenin bayrağı tasvir edilmiştir?"}
    picked = ret.retrieve(q, k=3)
    assert all(r["id"].startswith("m") for r in picked)


@pytest.mark.skipif(not HAS_LOCAL_DATA, reason="requires local train_tr and dev_tr JSONL files")
def test_retriever_on_real_train_and_dev_tr():
    train = load_rows(DATA_ROOT / "rows" / "qa_turkey_train_tr.jsonl")
    dev = load_rows(DATA_ROOT / "rows" / "qa_turkey_dev_tr.jsonl")
    ret = QuestionTemplateRetriever(train)

    # Counting query (DEV[66]) -> 4 distinct pure integers, zero leakage.
    count_ex = ret.retrieve(dev[66], k=4)
    assert len(count_ex) == 4
    assert len({turkish_lower(r["answer"]) for r in count_ex}) == 4
    assert all(r["answer"].strip().isdigit() for r in count_ex)
    assert all(r["id"] != dev[66]["id"] and r["image"] != dev[66]["image"] for r in count_ex)

    # Multi-part query (DEV[198]) -> at least 2 multi-part train exemplars & 4 distinct answers.
    mp_ex = ret.retrieve(dev[198], k=4)
    assert len(mp_ex) == 4
    assert len({turkish_lower(r["answer"]) for r in mp_ex}) == 4
    assert sum(1 for r in mp_ex if is_multi_part_question(r["question"])) >= 2


def test_is_ocr_question_distinguishes_text_queries_from_count_and_color():
    from mmcqa_tr.retriever import is_ocr_question

    assert is_ocr_question("Cezvenin ön yüzünde hangi kelime yazmaktadır?")
    assert is_ocr_question("Binanın önündeki tabelada ne yazıyor?")
    assert is_ocr_question("Uçağın gövdesinde hangi havayolu şirketinin adı yer almaktadır?")
    assert is_ocr_question("Uçağın ön gövdesinde beyaz renkle yazılmış olan kod nedir?")
    assert is_ocr_question("Lokomotifin yanındaki levhada hangi kurum kısaltması yer almaktadır?")
    assert is_ocr_question("Hat levhalarında yazılı olan lafızlar, soldan sağa sırasıyla nelerdir?")
    assert not is_ocr_question("Tabelasında 'YILDIZ' yazan binanın kaç penceresi vardır?")
    assert not is_ocr_question("Hat panosundaki yazı hangi renktedir?")
    assert not is_ocr_question("Her iki panodaki yazılar ortak olarak hangi renktedir?")
    assert not is_ocr_question("Caminin ana kubbesinin malzemesi nedir?")
