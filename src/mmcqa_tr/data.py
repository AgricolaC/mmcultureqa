"""``qa_turkey_tr`` rows, media, image hygiene, answer-type strata and floors."""

from __future__ import annotations

import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from .postprocess import clean_tr_answer

HF_REPO = "QCRI/MMCQA-SemEval27"
EXPECTED_COUNTS = {"train": 9868, "dev": 998, "devtest": 985}
ANSWER_TYPES = ("integer_count", "ocr_allcaps", "short_1word", "multi_word")

_INTEGER_RE = re.compile(r"\d+")
_TOKEN_RE = re.compile(r"[^\W\d_]+")
# The question asks about written text: quotes, or a word starting with yaz-/kelime/harf/metin.
_SCRIPT_QUESTION_RE = re.compile(r"[\"“”«»]|\b(?:yaz|kelime|harf|metin)", re.IGNORECASE)


def hf_paths_for_turkey(split: str) -> tuple[str, str]:
    """``(rows parquet, image zip)`` paths inside the HF dataset repository."""
    if split not in EXPECTED_COUNTS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(EXPECTED_COUNTS)}")
    return f"qa/turkey/{split}_tr.parquet", f"archives/images_turkey_tr_{split}.zip"


def load_rows(path: Path) -> list[dict]:
    """Rows from a ``.parquet`` or ``.jsonl`` file."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with path.open(encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _missing_images(rows: list[dict], root: Path) -> list[str]:
    return [r["image"] for r in rows if not (root / r["image"]).is_file()]


def download_turkey_split(split: str, root: Path, *, no_media: bool = False) -> Path:
    """Fetch the split's parquet (and image zip unless ``no_media``), unpack under ``root``.

    Idempotent: the archive is fetched and unpacked only when referenced images are
    missing. Raises when the row count differs from ``EXPECTED_COUNTS`` or when any
    referenced image is still missing after unpacking. Returns the local parquet path.
    """
    from huggingface_hub import hf_hub_download

    root = Path(root)
    rows_file, zip_file = hf_paths_for_turkey(split)
    parquet = Path(hf_hub_download(HF_REPO, rows_file, repo_type="dataset"))
    rows = load_rows(parquet)
    expected = EXPECTED_COUNTS[split]
    if len(rows) != expected:
        raise ValueError(f"{rows_file}: expected {expected} rows, found {len(rows)}")
    if no_media:
        return parquet
    if _missing_images(rows, root):
        archive = hf_hub_download(HF_REPO, zip_file, repo_type="dataset")
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)  # extractall drops absolute and ".." path components
    missing = _missing_images(rows, root)
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing under {root} (e.g. {missing[:3]})")
    return parquet


def load_image_clean(path: Path) -> Image.Image:
    """Open an image, apply its EXIF orientation defensively, and convert to RGB.

    Invalid orientation values (``0``, ``56624`` in ``dev_tr``) are ignored by Pillow;
    any EXIF parsing error falls back to the stored pixel orientation.
    """
    with Image.open(path) as img:
        img.load()
        try:
            oriented = ImageOps.exif_transpose(img)
        except Exception:  # noqa: BLE001 - malformed EXIF must never stop a run
            oriented = img
        return oriented.convert("RGB")


def _is_upper_token(token: str) -> bool:
    return len(token) >= 2 and token.upper() == token and token.lower() != token


def tag_answer_type(row: dict) -> str:
    """Deterministic answer-type stratum of a ``qa_turkey_tr`` row.

    ``integer_count``: the answer is a bare integer. ``ocr_allcaps``: the answer has an
    all-caps token of 2+ letters, or the question asks about written text (quotes,
    yaz-/kelime/harf/metin). ``short_1word``: one other token. ``multi_word``: 2+ tokens.
    """
    answer = str(row.get("answer") or "").strip()
    question = str(row.get("question") or "")
    if _INTEGER_RE.fullmatch(answer):
        return "integer_count"
    if any(_is_upper_token(t) for t in _TOKEN_RE.findall(answer)) or _SCRIPT_QUESTION_RE.search(question):
        return "ocr_allcaps"
    return "short_1word" if len(answer.split()) <= 1 else "multi_word"


def _buckets(rows: list[dict]) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: str(r["id"])):
        buckets[tag_answer_type(row)].append(row)
    return buckets


def build_stratified_subset(rows: list[dict], n: int = 330, seed: int = 42) -> list[dict]:
    """Proportional stratified sample of exactly ``n`` rows over ``tag_answer_type``.

    Allocation uses largest remainders (ties broken by bucket name); within a bucket
    rows are sorted by id and sampled with ``random.Random(seed)``. The result is
    sorted by id, so it does not depend on the input order.
    """
    if not 0 < n <= len(rows):
        raise ValueError(f"n must be in 1..{len(rows)}, got {n}")
    buckets = _buckets(rows)
    quotas = {b: n * len(items) / len(rows) for b, items in buckets.items()}
    alloc = {b: int(q) for b, q in quotas.items()}
    by_remainder = sorted(buckets, key=lambda b: (-(quotas[b] - alloc[b]), b))
    for b in by_remainder[: n - sum(alloc.values())]:
        alloc[b] += 1
    rng = random.Random(seed)
    picked: list[dict] = []
    for b in sorted(buckets):
        picked.extend(rng.sample(buckets[b], alloc[b]))
    return sorted(picked, key=lambda r: str(r["id"]))


def select_few_shot_examples(train_rows: list[dict], k: int = 4, seed: int = 42) -> list[dict]:
    """``k`` deterministic text-only exemplars, cycling one per answer-type bucket.

    Candidates already have the gold surface form (``clean_tr_answer(a) == a``) and at
    most four words, so the exemplars show the target answer shape.
    """
    eligible = [r for r in train_rows
                if clean_tr_answer(str(r["answer"])) == r["answer"] and len(str(r["answer"]).split()) <= 4]
    buckets = _buckets(eligible)
    rng = random.Random(seed)
    pools = {b: rng.sample(buckets[b], len(buckets[b])) for b in ANSWER_TYPES if buckets.get(b)}
    shots: list[dict] = []
    while len(shots) < k and any(pools.values()):
        for b in ANSWER_TYPES:
            if pools.get(b) and len(shots) < k:
                shots.append(pools[b].pop())
    return shots


def make_floor_predictions(rows: list[dict], mode: str = "two_rule") -> dict[str, str]:
    """``Run -1`` content-free floors: ``const_2`` or ``two_rule`` (``"2"`` if "kaç", else ``"Ahşap"``)."""
    if mode == "const_2":
        return {r["id"]: "2" for r in rows}
    if mode == "two_rule":
        return {r["id"]: "2" if "kaç" in str(r["question"]).lower() else "Ahşap" for r in rows}
    raise ValueError(f"unknown floor mode {mode!r}; expected 'const_2' or 'two_rule'")
