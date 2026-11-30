"""Deterministic Turkish answer surface normalization.

The official metric (mmBERT-base L17 BERTScore-F1) loses about 10 points on a
trailing period and about 12 points on lowercasing (plan-review B1), so every run
is scored on the raw answer and on ``clean_tr_answer(raw)``.

Never call ``str.capitalize()`` here: it lowercases the rest of the string
(breaking all-caps golds such as ``YHT`` or ``KÖYÜ``) and maps ``i -> I``, which is
wrong in Turkish (``i -> İ``).
"""

from __future__ import annotations

import re

_TR_UPPER = {"i": "İ", "ı": "I"}
_TR_LOWER = {"İ": "i", "I": "ı"}

_PREFIX_RE = re.compile(r"^\s*(?:cevap|yanıt|yanit|answer)\s*[:：]\s*", re.IGNORECASE)
# Few-shot template echo / continuation markers observed in dynamic few-shot outputs:
# e.g. "1204 1349 - 1204 = 145 Cevap: 145" or "Tiyatro Soru: Yarım daire..." or "İnci Not: ...".
_EMBEDDED_ANSWER_RE = re.compile(r"(?:^|\s)(?:cevap|yanıt|yanit|answer)\s*[:：]\s*", re.IGNORECASE)
_TRAILING_CONT_RE = re.compile(r"\s+(?:soru|question|not|note|açıklama|aciklama)\s*[:：]", re.IGNORECASE)
_QUOTE_PAIRS = {'"': '"', "'": "'", "«": "»", "“": "”", "„": "“", "‘": "’", "`": "`"}

# Trailing periods that carry meaning and are kept (gold examples: "Tiffany & Co.").
_ABBREVIATIONS = {"co", "ltd", "inc", "corp", "jr", "sr", "st", "dr", "prof", "vb", "vs", "bkz", "no"}
# A Turkish ordinal list such as "2. ve 3.": another "<digits>." occurs before the end.
_ORDINAL_LIST_RE = re.compile(r"\d+\.\s+\S.*\d+\.$")

_NUMBER_WORDS = {
    "sıfır": 0, "bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7,
    "sekiz": 8, "dokuz": 9, "on": 10, "yirmi": 20,
}
for _word, _value in list(_NUMBER_WORDS.items()):
    if 1 <= _value <= 9:
        _NUMBER_WORDS[f"on {_word}"] = 10 + _value


def turkish_lower(text: str) -> str:
    """Lowercase with Turkish dotted/dotless I rules (``İ -> i``, ``I -> ı``)."""
    return "".join(_TR_LOWER.get(ch, ch) for ch in text).lower()


def turkish_upper_first(text: str) -> str:
    """Uppercase only the first character with Turkish rules; leave the rest untouched."""
    if not text:
        return text
    first = text[0]
    return _TR_UPPER.get(first, first.upper()) + text[1:]


def _strip_prefix(text: str) -> str:
    while True:
        stripped = _PREFIX_RE.sub("", text, count=1)
        if stripped == text:
            return text
        text = stripped


def _strip_template_echo(text: str) -> str:
    """Recover the answer when a few-shot prompt echoes ``Cevap:`` or hallucinates ``Soru:``/``Not:``."""
    matches = list(_EMBEDDED_ANSWER_RE.finditer(text))
    for match in reversed(matches):
        tail = text[match.end():].strip()
        if tail:
            text = tail
            break
    cont = _TRAILING_CONT_RE.search(text)
    if cont:
        head = text[:cont.start()].strip()
        if head:
            text = head
    return text


def _unwrap_quotes(text: str) -> str:
    while len(text) >= 2 and _QUOTE_PAIRS.get(text[0]) == text[-1]:
        inner = text[1:-1].strip()
        # Do not unwrap "'a' ve 'b'" style spans whose quotes are not one outer pair.
        if text[0] in inner:
            return text
        text = inner
    return text


def _keeps_trailing_period(text: str) -> bool:
    last_token = text.rstrip(".").split(" ")[-1].lower()
    if last_token in _ABBREVIATIONS and not text.endswith(".."):
        return True
    return bool(_ORDINAL_LIST_RE.search(text))


def _strip_trailing_periods(text: str) -> str:
    if not text.endswith(".") or _keeps_trailing_period(text):
        return text
    return text.rstrip(". ").rstrip()


def _number_word_to_digits(text: str) -> str:
    # All-caps tokens such as "ON" are written text in the image, not numerals.
    if text.isupper() and len(text) > 1:
        return text
    value = _NUMBER_WORDS.get(turkish_lower(text))
    return str(value) if value is not None else text


def clean_tr_answer(raw: str) -> str:
    """Normalize a model answer to the gold surface form of ``qa_turkey_tr``.

    Steps: collapse whitespace, strip ``Cevap:``/``Yanıt:``/``Answer:`` prefixes,
    unwrap one matched outer quote pair, strip trailing sentence periods (keeping
    abbreviations and ordinal lists), turn a whole-answer number word into digits,
    and uppercase the first character with Turkish casing.
    """
    if raw is None:
        return ""
    text = " ".join(str(raw).split())
    text = _strip_template_echo(text)
    text = _strip_prefix(text)
    text = _unwrap_quotes(text)
    text = _strip_trailing_periods(text)
    text = _unwrap_quotes(text)
    text = _number_word_to_digits(text)
    return turkish_upper_first(text)


def strip_think(raw: str) -> tuple[str, bool]:
    """Return ``(answer_text, truncated_think)`` without normalizing the answer.

    ``</think>`` present: the text after the last ``</think>``. ``<think>`` opened
    but never closed: ``("", True)``, so the caller runs a short no-think pass
    instead of emitting reasoning text as the answer (plan-review A9).
    """
    text = raw or ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip(), False
    if "<think>" in text:
        return "", True
    return text.strip(), False


def extract_final_answer(raw: str, *, allow_think_tags: bool = True) -> tuple[str, bool]:
    """Return ``(clean_answer, truncated_think)``.

    With ``allow_think_tags=False`` (non-reasoning models such as Qwen2.5-Omni) the
    raw text is cleaned as is and never reported as truncated.
    """
    if not allow_think_tags:
        return clean_tr_answer(raw), False
    text, truncated = strip_think(raw)
    if truncated:
        return "", True
    return clean_tr_answer(text), False
