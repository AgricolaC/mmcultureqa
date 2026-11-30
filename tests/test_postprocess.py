import pytest

from mmcqa_tr.postprocess import clean_tr_answer, extract_final_answer, turkish_upper_first


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("istanbul", "İstanbul"),
        ("ışık", "Işık"),
        ("tuğla", "Tuğla"),
        ("YHT", "YHT"),
        ("GRAND ARMY OF THE", "GRAND ARMY OF THE"),
        ("ultrAslan ve CHAMPIONS", "UltrAslan ve CHAMPIONS"),
        ("2", "2"),
        ("", ""),
        ("çay bahçesi", "Çay bahçesi"),
    ],
)
def test_turkish_upper_first(text, expected):
    assert turkish_upper_first(text) == expected


def test_turkish_upper_first_never_lowercases_rest():
    # str.capitalize() would give "Köyü" and "İstanbul" -> "İstanbul" but "iSTANBUL" -> "Istanbul"
    assert turkish_upper_first("KÖYÜ") == "KÖYÜ"
    assert turkish_upper_first("iSTANBUL") == "İSTANBUL"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Tuğla.", "Tuğla"),
        ("tuğla", "Tuğla"),
        ("Cevap: Tuğla", "Tuğla"),
        ("cevap: tuğla.", "Tuğla"),
        ("Yanıt: Ahşap", "Ahşap"),
        ("Answer: Ahşap", "Ahşap"),
        ('"Zade"', "Zade"),
        ("'Zade'", "Zade"),
        ("«Zade»", "Zade"),
        ("“Zade”", "Zade"),
        ("  sol\n alt  ", "Sol alt"),
        ("KÖYÜ", "KÖYÜ"),
        ("YHT.", "YHT"),
        ("GAIN", "GAIN"),
        ("2", "2"),
        ("2.", "2"),
        ("istanbul...", "İstanbul"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_clean_tr_answer(raw, expected):
    assert clean_tr_answer(raw) == expected


def test_clean_keeps_apostrophes_inside_text():
    assert clean_tr_answer("Season's Greetings") == "Season's Greetings"


@pytest.mark.parametrize(
    "gold",
    ["Tiffany & Co.", "2. ve 3.", "1. ve 4.", "1 Aralık Cumartesi saat 15.00", "Zade", "36-02"],
)
def test_clean_is_identity_on_gold_forms_with_meaningful_periods(gold):
    # Abbreviations and Turkish ordinal lists keep their trailing period.
    assert clean_tr_answer(gold) == gold


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("iki", "2"), ("İki", "2"), ("Üç.", "3"), ("on iki", "12"), ("Sıfır", "0")],
)
def test_clean_normalizes_whole_answer_number_words_to_digits(raw, expected):
    assert clean_tr_answer(raw) == expected


def test_clean_leaves_number_words_inside_phrases_and_all_caps():
    assert clean_tr_answer("Bir kadın") == "Bir kadın"
    assert clean_tr_answer("ON") == "ON"


def test_extract_without_think_tags_cleans():
    assert extract_final_answer("tuğla.") == ("Tuğla", False)


def test_extract_after_closed_think():
    raw = "<think>Görselde iki kişi var, sayalım.</think>\n\n2."
    assert extract_final_answer(raw) == ("2", False)


def test_extract_uses_text_after_last_closing_think():
    raw = "<think>a</think>yanlış<think>b</think> Tuğla"
    assert extract_final_answer(raw) == ("Tuğla", False)


def test_extract_closing_tag_only_when_template_opened_think():
    # Qwen3.x templates put "<think>\n" in the prompt, so outputs may hold only "</think>".
    assert extract_final_answer("düşünce...</think>\n\nAhşap") == ("Ahşap", False)


def test_extract_unclosed_think_signals_truncation():
    assert extract_final_answer("<think>Görselde birçok şey var ve") == ("", True)


def test_extract_with_think_parsing_disabled_returns_cleaned_text():
    assert extract_final_answer("<think>x</think> tuğla", allow_think_tags=False) == (
        "<think>x</think> tuğla",
        False,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1204 1349 - 1204 = 145 Cevap: 145", "145"),
        ("U Cevap: U", "U"),
        ("Görünüşteki yazı: ΑΛΛΗΛΟΓΡΑΦΙΑ Cevap: Yunan alfabesi", "Yunan alfabesi"),
        ("İşte görseldeki soruya en kısa doğrudan cevap: Cevap: İnci Not: Görseldeki kubbenin...", "İnci"),
        ("Tiyatro Soru: Yarım daire biçimindeki orkestra alanı...", "Tiyatro"),
        ('Sol tarafta, "GUSULHANE" levhası önünde. Cevap: Sol tarafta, "GUSULHANE" levhası önünde',
         'Sol tarafta, "GUSULHANE" levhası önünde'),
        ("Görseldeki bir yazı soruluyorsa ... Cevap: ELEVATO", "ELEVATO"),
        ("Soru: Görselin merkezinde...", "Soru: Görselin merkezinde"),
    ],
)
def test_clean_strips_fewshot_template_echoes_and_continuations(raw, expected):
    assert clean_tr_answer(raw) == expected
