"""SOV structural TF-IDF exemplar retriever for dynamic Turkish few-shot prompting.

Retrieves ``k`` text-only ``(question, answer)`` demonstrations from ``train_tr`` that
match the *syntactic template and expected answer shape* of a query question rather
than its visual subject, while preventing anchoring bias and data leakage:

1. **SOV tail weighting:** Turkish places the interrogative & answer-format cue at the
   end of the sentence (e.g. ``kaç adet minaresi görülmektedir?``, ``hangi kelime
   yazmaktadır?``). The last 6 words and last-3-word character 4-grams carry 3-4x weight.
2. **Structural signals:** Explicit indicators for multi-part questions (``sırasıyla``
   or ``ve`` joining >=2 interrogatives), counting, and OCR/written-text queries.
3. **Unique-answer diversity:** Greedy selection rejects duplicate normalized answers
   so counting/color queries receive diverse exemplars (e.g. ``6, 2, 4, 1`` instead of
   ``2, 2, 2, 2``).
4. **Leakage lock:** Never returns a training row matching the query's ``id``,
   ``image``, or normalized question text.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from .postprocess import turkish_lower

_WORD_RE = re.compile(r"[a-zçğıöşü0-9]+")
_INTERROGATIVE_RE = re.compile(
    r"\b(hangi\w*|nedir|ne\b|kaç\w*|nerede\w*|nereye|nasıl\w*|kim\w*|hangisi\w*)\b"
)
_COUNT_RE = re.compile(r"\b(kaç\w*|sayısı|adet|tane)\b")
_OCR_RE = re.compile(r"(yazmakta|yazılı|yazıyor|yazar|tabela|levha|plaka|kelime|harf|ifade|etiket)")
_OCR_ASK_RE = re.compile(
    r"(?:ne\s+yaz\w*|hangi\s+(?:\w+\s+){0,2}(?:yaz\w*|kelime\w*|harf\w*|ifade\w*|rakam\w*|sayı\w*|"
    r"metin\w*|marka\w*|şirket\w*|banka\w*|isim\w*|ad\w*|plaka\w*|kod\w*|numara\w*|kurum\w*|kısaltma\w*)"
    r"|(?:yazmakta\w*|yazılıdır|yazmaktadır|yazıyor\w*|yazar)\s*\??$"
    r"|(?:kelime\w*|harf\w*|ifade\w*|yazı\w*|metin\w*|plaka\w*|etiket\w*|lafız\w*|kod\w*|kısaltma\w*)\s+(?:nedir|nelerdir|hangisidir)\s*\??$"
    r"|(?:yazılmış|yazılı|yazan)\s+(?:olan\s+)?(?:\w+\s+){0,3}(?:isim\w*|ad\w*|kod\w*|numara\w*|lafız\w*|kelime\w*|ifade\w*|metin\w*|kısaltma\w*)(?:\s+\w+){0,4}\s+(?:nedir|nelerdir|hangisidir)\s*\??$"
    r"|(?:levha\w*|tabela\w*|pano\w*|etiket\w*|pankart\w*)\s+(?:\w+\s+){0,4}(?:isim\w*|ad\w*|kısaltma\w*|kod\w*)\s+(?:nedir|nelerdir|yer\s+almaktadır)\s*\??$)"
)
_OCR_TAIL_RE = re.compile(r"(yazmakta|yazıyor|yazılıdır|yazar|kelime|harf|ifade|plaka|kısaltma|lafız)")
_COUNT_TAIL_RE = re.compile(r"\b(?:kaç|sayısı)\b")
_COLOR_TAIL_RE = re.compile(r"\b(?:renk|rengi|rengindedir|renktedir)\b")
_SCHEMA_VERSION = "sov_tfidf_v1"


def is_ocr_question(question: str) -> bool:
    """True when a Turkish question asks to transcribe text/names printed in the image.

    Tail-aware and excludes count/color questions that merely mention a sign in the premise
    (93% precision for ``ocr_allcaps`` on ``dev_tr``). Used by OCR-routed few-shot presets to
    bypass text-only exemplars that otherwise cause ALL-CAPS contagion and brand-prior override.
    """
    ql = turkish_lower(question).strip()
    if _COUNT_TAIL_RE.search(ql[-60:]) or _COLOR_TAIL_RE.search(ql[-50:]):
        return False
    if _OCR_ASK_RE.search(ql):
        return True
    tail = " ".join(ql.split()[-7:])
    return bool(_OCR_TAIL_RE.search(tail))


def is_multi_part_question(question: str) -> bool:
    """True when a Turkish question asks for two or more ordered/compound sub-answers."""
    ql = turkish_lower(question)
    if "sırasıyla" in ql:
        return True
    q_words = _INTERROGATIVE_RE.findall(ql)
    if len(q_words) >= 2 and (" ve " in ql or ";" in ql or "," in ql):
        return True
    return False


def featurize_tr_question(question: str) -> Counter[str]:
    """Extract SOV tail-weighted structural TF features from a Turkish question."""
    ql = turkish_lower(question)
    words = _WORD_RE.findall(ql)
    feats: Counter[str] = Counter()
    for w in words:
        feats[f"w:{w}"] += 1.0
    for a, b in zip(words, words[1:]):
        feats[f"bg:{a}_{b}"] += 1.5

    tail = words[-6:]
    for w in tail:
        feats[f"tw:{w}"] += 3.0
    for a, b in zip(tail, tail[1:]):
        feats[f"tbg:{a}_{b}"] += 4.0

    tail_str = " ".join(words[-3:])
    for i in range(max(0, len(tail_str) - 3)):
        feats[f"c4:{tail_str[i:i + 4]}"] += 1.5

    if is_multi_part_question(question):
        feats["struct:multi_part"] += 5.0
    if "sırasıyla" in ql:
        feats["struct:ordered"] += 4.0
    if _COUNT_RE.search(ql):
        feats["struct:count"] += 3.0
    if _OCR_RE.search(ql):
        feats["struct:ocr"] += 3.0
    return feats


class QuestionTemplateRetriever:
    """Pure-stdlib sparse TF-IDF retriever with unique-answer diversity and leakage lock."""

    def __init__(self, train_rows: list[dict]):
        if not train_rows:
            raise ValueError("train_rows must be non-empty")
        self._rows: list[dict] = list(train_rows)
        self._norm_q: list[str] = [turkish_lower(str(r["question"]).strip()) for r in self._rows]
        self._norm_a: list[str] = [turkish_lower(str(r["answer"]).strip()) for r in self._rows]
        self._is_mp: list[bool] = [is_multi_part_question(str(r["question"])) for r in self._rows]

        raw_vecs = [featurize_tr_question(str(r["question"])) for r in self._rows]
        df: Counter[str] = Counter()
        for vec in raw_vecs:
            for term in vec:
                df[term] += 1
        n = len(self._rows)
        self._idf: dict[str, float] = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

        self._inv: dict[str, list[tuple[int, float]]] = {}
        for idx, raw in enumerate(raw_vecs):
            unit = self._to_unit(raw)
            for term, val in unit.items():
                self._inv.setdefault(term, []).append((idx, val))

        h = hashlib.sha256()
        h.update(_SCHEMA_VERSION.encode("utf-8"))
        h.update(f":{n}:".encode("utf-8"))
        for r in (self._rows[0], self._rows[n // 2], self._rows[-1]):
            h.update(str(r["id"]).encode("utf-8"))
        self.fingerprint: str = f"{_SCHEMA_VERSION}:{h.hexdigest()[:12]}"

    def _to_unit(self, raw: Counter[str]) -> dict[str, float]:
        weighted = {t: tf * self._idf[t] for t, tf in raw.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in weighted.values()))
        if norm == 0.0:
            return {}
        return {t: v / norm for t, v in weighted.items()}

    def retrieve(self, row: dict, k: int = 4, *, pool: int = 80) -> list[dict]:
        """Return up to ``k`` template-matched exemplars with strictly distinct answers."""
        if k <= 0:
            raise ValueError("k must be positive")
        query_q = str(row["question"])
        query_q_norm = turkish_lower(query_q.strip())
        query_id = str(row.get("id", ""))
        query_img = str(row.get("image", ""))
        qvec = self._to_unit(featurize_tr_question(query_q))

        scores: dict[int, float] = {}
        for term, qv in qvec.items():
            for idx, tv in self._inv.get(term, ()):
                scores[idx] = scores.get(idx, 0.0) + qv * tv

        # Deterministic sort: when the query is multi-part, prioritize multi-part templates first
        # so multi-part queries always demonstrate compound (A; B / A ve B) answer syntax.
        query_mp = is_multi_part_question(query_q)
        ranked = sorted(
            scores.items(),
            key=lambda item: (
                0 if (not query_mp or self._is_mp[item[0]]) else 1,
                -item[1],
                str(self._rows[item[0]]["id"]),
            ),
        )
        picked: list[dict] = []
        seen_answers: set[str] = set()
        for idx, _ in ranked[: max(pool, k * 10)]:
            cand = self._rows[idx]
            if query_id and str(cand.get("id", "")) == query_id:
                continue
            if query_img and str(cand.get("image", "")) == query_img:
                continue
            if self._norm_q[idx] == query_q_norm:
                continue
            ans_key = self._norm_a[idx]
            if not ans_key or ans_key in seen_answers:
                continue
            seen_answers.add(ans_key)
            picked.append(cand)
            if len(picked) == k:
                break

        # Rare fallback if cosine pool had fewer than k distinct non-leaking candidates.
        if len(picked) < k:
            picked_ids = {str(r["id"]) for r in picked}
            for idx, cand in enumerate(self._rows):
                if str(cand["id"]) in picked_ids:
                    continue
                if query_id and str(cand.get("id", "")) == query_id:
                    continue
                if query_img and str(cand.get("image", "")) == query_img:
                    continue
                if self._norm_q[idx] == query_q_norm:
                    continue
                ans_key = self._norm_a[idx]
                if not ans_key or ans_key in seen_answers:
                    continue
                seen_answers.add(ans_key)
                picked.append(cand)
                if len(picked) == k:
                    break
        return picked
