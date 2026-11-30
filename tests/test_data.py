import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from mmcqa_tr import data
from mmcqa_tr.data import (
    EXPECTED_COUNTS,
    HF_REPO,
    build_stratified_subset,
    download_turkey_split,
    hf_paths_for_turkey,
    load_image_clean,
    load_rows,
    make_floor_predictions,
    select_few_shot_examples,
    tag_answer_type,
)
from mmcqa_tr.postprocess import clean_tr_answer

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL = REPO_ROOT / "data" / "mmcqa"
DEV_JSONL = LOCAL / "rows" / "qa_turkey_dev_tr.jsonl"
TRAIN_JSONL = LOCAL / "rows" / "qa_turkey_train_tr.jsonl"
needs_data = pytest.mark.skipif(not DEV_JSONL.exists(), reason="data/mmcqa/ is absent (gitignored)")


# ----------------------------------------------------------------------------- constants & paths
def test_constants():
    assert HF_REPO == "QCRI/MMCQA-SemEval27"
    assert EXPECTED_COUNTS == {"train": 9868, "dev": 998, "devtest": 985}


@pytest.mark.parametrize("split", ["train", "dev", "devtest"])
def test_hf_paths_for_turkey(split):
    assert hf_paths_for_turkey(split) == (
        f"qa/turkey/{split}_tr.parquet",
        f"archives/images_turkey_tr_{split}.zip",
    )


def test_hf_paths_rejects_unknown_split():
    with pytest.raises(ValueError):
        hf_paths_for_turkey("test2")


# ----------------------------------------------------------------------------- load_rows
def _rows(n=3):
    return [{"id": f"id{i}", "image": f"images/id{i}.jpg", "question": f"Soru {i}?", "answer": f"Cevap{i}"}
            for i in range(n)]


def test_load_rows_jsonl_and_parquet_agree(tmp_path):
    rows = _rows()
    jl = tmp_path / "x.jsonl"
    jl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + "\n", encoding="utf-8")
    pqf = tmp_path / "x.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pqf)
    assert load_rows(jl) == rows
    assert load_rows(pqf) == rows


# ----------------------------------------------------------------------------- download
def _fake_remote(tmp_path, rows, *, include_images=True):
    remote = tmp_path / "remote"
    remote.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), remote / "dev_tr.parquet")
    with zipfile.ZipFile(remote / "images.zip", "w") as zf:
        for r in rows if include_images else rows[:-1]:
            zf.writestr(r["image"], b"jpeg-bytes")
    return remote


def _patch_hub(monkeypatch, remote, calls):
    import huggingface_hub

    def fake_download(repo_id, filename, repo_type=None, **kwargs):
        calls.append((repo_id, filename, repo_type))
        return str(remote / ("dev_tr.parquet" if filename.endswith(".parquet") else "images.zip"))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)


def test_download_turkey_split_fetches_unpacks_and_verifies(tmp_path, monkeypatch):
    rows = _rows()
    remote = _fake_remote(tmp_path, rows)
    calls = []
    _patch_hub(monkeypatch, remote, calls)
    monkeypatch.setitem(data.EXPECTED_COUNTS, "dev", 3)
    root = tmp_path / "media"

    path = download_turkey_split("dev", root)

    assert load_rows(path) == rows
    assert all((root / r["image"]).is_file() for r in rows)
    assert calls == [
        (HF_REPO, "qa/turkey/dev_tr.parquet", "dataset"),
        (HF_REPO, "archives/images_turkey_tr_dev.zip", "dataset"),
    ]
    # idempotent: the media is present, so the archive is not fetched again
    download_turkey_split("dev", root)
    assert [c[1] for c in calls].count("archives/images_turkey_tr_dev.zip") == 1


def test_download_turkey_split_no_media_skips_archive(tmp_path, monkeypatch):
    rows = _rows()
    calls = []
    _patch_hub(monkeypatch, _fake_remote(tmp_path, rows), calls)
    monkeypatch.setitem(data.EXPECTED_COUNTS, "dev", 3)
    download_turkey_split("dev", tmp_path / "media", no_media=True)
    assert [c[1] for c in calls] == ["qa/turkey/dev_tr.parquet"]


def test_download_turkey_split_raises_on_missing_image(tmp_path, monkeypatch):
    rows = _rows()
    _patch_hub(monkeypatch, _fake_remote(tmp_path, rows, include_images=False), [])
    monkeypatch.setitem(data.EXPECTED_COUNTS, "dev", 3)
    with pytest.raises(FileNotFoundError, match="1 images missing"):
        download_turkey_split("dev", tmp_path / "media")


def test_download_turkey_split_raises_on_row_count_mismatch(tmp_path, monkeypatch):
    rows = _rows()
    _patch_hub(monkeypatch, _fake_remote(tmp_path, rows), [])
    with pytest.raises(ValueError, match="expected 998 rows"):
        download_turkey_split("dev", tmp_path / "media")


# ----------------------------------------------------------------------------- images
def _save_with_orientation(path, mode, size, orientation):
    img = Image.new(mode, size, color=128 if mode == "L" else (10, 20, 30))
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    img.save(path, "JPEG", exif=exif.tobytes())


def test_load_image_clean_converts_grayscale_to_rgb(tmp_path):
    p = tmp_path / "g.jpg"
    _save_with_orientation(p, "L", (40, 20), None)
    img = load_image_clean(p)
    assert img.mode == "RGB"
    assert img.size == (40, 20)


@pytest.mark.parametrize(("orientation", "expected_size"), [(6, (20, 40)), (8, (20, 40)), (3, (40, 20)),
                                                           (0, (40, 20)), (56624, (40, 20))])
def test_load_image_clean_applies_valid_exif_and_ignores_invalid(tmp_path, orientation, expected_size):
    p = tmp_path / f"o{orientation}.jpg"
    _save_with_orientation(p, "RGB", (40, 20), orientation)
    img = load_image_clean(p)
    assert img.mode == "RGB"
    assert img.size == expected_size


def test_load_image_clean_survives_exif_transpose_errors(tmp_path, monkeypatch):
    p = tmp_path / "bad.jpg"
    _save_with_orientation(p, "L", (40, 20), 6)

    def boom(_img):
        raise SyntaxError("corrupt EXIF")

    monkeypatch.setattr(data.ImageOps, "exif_transpose", boom)
    img = load_image_clean(p)
    assert img.mode == "RGB"
    assert img.size == (40, 20)


# ----------------------------------------------------------------------------- answer types
@pytest.mark.parametrize(
    ("question", "answer", "expected"),
    [
        ("Görselde kaç kişi var?", "2", "integer_count"),
        ("Görselde kaç kişi var?", " 12 ", "integer_count"),
        ("Tabelada ne var?", "YHT", "ocr_allcaps"),
        ("Tabelada ne var?", "Ay-yıldız, TCDD, 2251", "ocr_allcaps"),
        ("Tabelada ne var?", "KÖYÜ", "ocr_allcaps"),
        ("Cezvenin üzerinde hangi kelime yazmaktadır?", "Zade", "ocr_allcaps"),
        ('Afişte "..." ifadesinden sonra ne gelir?', "Dondurma Dünyası", "ocr_allcaps"),
        ("Duvar hangi malzemeden yapılmıştır?", "Tuğla", "short_1word"),
        ("Beyaz binanın kapısı ne renktir?", "Mavi", "short_1word"),
        ("Hangi tarafta?", "Sol alt", "multi_word"),
        ("Hangi tarafta?", "Sol ve sağ", "multi_word"),
        ("Hangi tarafta?", "A", "short_1word"),
    ],
)
def test_tag_answer_type(question, answer, expected):
    assert tag_answer_type({"question": question, "answer": answer}) == expected


# ----------------------------------------------------------------------------- stratified subset
def _synthetic_rows(n=998, seed=0):
    rng = random.Random(seed)
    makers = [
        ("Kaç tane?", lambda i: str(i % 7)),
        ("Hangi yazı yazılıdır?", lambda i: f"Yazı{i}"),
        ("Ne renktir?", lambda i: f"Renk{i}"),
        ("Nerede?", lambda i: f"Sol alt {i}"),
    ]
    weights = [186, 300, 300, 212]
    rows = []
    for i in range(n):
        q, a = rng.choices(makers, weights=weights)[0]
        rows.append({"id": f"{rng.getrandbits(64):016x}", "question": q, "answer": a(i)})
    return rows


def test_build_stratified_subset_exact_size_and_deterministic():
    rows = _synthetic_rows()
    a = build_stratified_subset(rows, 330, seed=42)
    b = build_stratified_subset(list(reversed(rows)), 330, seed=42)
    assert len(a) == 330
    assert len({r["id"] for r in a}) == 330
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert [r["id"] for r in a] != [r["id"] for r in build_stratified_subset(rows, 330, seed=7)]


def test_build_stratified_subset_is_proportional():
    rows = _synthetic_rows()
    full = Counter(tag_answer_type(r) for r in rows)
    sub = Counter(tag_answer_type(r) for r in build_stratified_subset(rows, 330))
    for bucket, count in full.items():
        assert abs(sub[bucket] - count * 330 / len(rows)) < 1.0


def test_build_stratified_subset_rejects_oversized_n():
    with pytest.raises(ValueError):
        build_stratified_subset(_synthetic_rows(10), 11)


# ----------------------------------------------------------------------------- few-shot & floors
def test_select_few_shot_examples_one_per_bucket_and_clean_surface():
    rows = _synthetic_rows(400) + [{"id": "dirty", "question": "Ne renktir?", "answer": "kırmızı."}]
    shots = select_few_shot_examples(rows, k=4, seed=42)
    assert len(shots) == 4
    assert sorted(tag_answer_type(r) for r in shots) == sorted(
        ["integer_count", "ocr_allcaps", "short_1word", "multi_word"])
    assert all(clean_tr_answer(r["answer"]) == r["answer"] for r in shots)
    assert [r["id"] for r in shots] == [r["id"] for r in select_few_shot_examples(rows, k=4, seed=42)]


def test_make_floor_predictions():
    rows = [{"id": "a", "question": "Görselde KAÇ kişi var?", "answer": "3"},
            {"id": "b", "question": "Duvar neden yapılmıştır?", "answer": "Tuğla"}]
    assert make_floor_predictions(rows, "const_2") == {"a": "2", "b": "2"}
    assert make_floor_predictions(rows, "two_rule") == {"a": "2", "b": "Ahşap"}
    assert make_floor_predictions(rows) == {"a": "2", "b": "Ahşap"}
    with pytest.raises(ValueError):
        make_floor_predictions(rows, "oracle")


# ----------------------------------------------------------------------------- real data (skipped without data/)
@needs_data
def test_real_dev_rows_and_dev330_proportions():
    rows = load_rows(DEV_JSONL)
    assert len(rows) == EXPECTED_COUNTS["dev"]
    full = Counter(tag_answer_type(r) for r in rows)
    assert set(full) == {"integer_count", "ocr_allcaps", "short_1word", "multi_word"}
    sub = build_stratified_subset(rows, 330, seed=42)
    assert len(sub) == 330
    counts = Counter(tag_answer_type(r) for r in sub)
    for bucket, count in full.items():
        assert abs(counts[bucket] / 330 - count / len(rows)) <= 0.02


def _image(prefix):
    matches = sorted((LOCAL / "images").glob(f"{prefix}*.jpg"))
    assert len(matches) == 1, prefix
    return matches[0]


EXIF_TAGGED = {  # prefix -> orientation (6x8, 3x3, 8x2)
    "14e8473e": 6, "358106c0": 6, "385a9684": 6, "70a60165": 6, "9c41f9a7": 6, "af54ccc2": 6,
    "b533294e": 6, "e65c5c14": 6, "23b9253d": 3, "563eaf00": 3, "5e9c9d97": 3, "3905df32": 8, "47119e4f": 8,
}
INVALID_EXIF = ["154afe07", "94bb70a8", "b187d135"]  # orientation 0, 0, 56624
GRAYSCALE = ["20411dd3", "84727975", "8e058173", "9b0d5e8f", "bd2bcaab"]


@needs_data
@pytest.mark.parametrize("prefix", sorted(EXIF_TAGGED) + INVALID_EXIF + GRAYSCALE)
def test_real_images_load_clean_rgb(prefix):
    path = _image(prefix)
    with Image.open(path) as raw:
        raw_size, raw_mode = raw.size, raw.mode
    img = load_image_clean(path)
    assert img.mode == "RGB"
    if EXIF_TAGGED.get(prefix) in (6, 8):
        assert img.size == (raw_size[1], raw_size[0])
    else:
        assert img.size == raw_size
    if prefix in GRAYSCALE:
        assert raw_mode == "L"


@needs_data
def test_real_orient6_image_becomes_portrait():
    img = load_image_clean(_image("358106c0"))
    assert img.size == (1536, 2048)


@needs_data
@pytest.mark.skipif(not TRAIN_JSONL.exists(), reason="train_tr rows are absent")
def test_real_few_shot_from_train():
    shots = select_few_shot_examples(load_rows(TRAIN_JSONL), k=4, seed=42)
    assert len(shots) == 4
    assert len({tag_answer_type(r) for r in shots}) == 4
