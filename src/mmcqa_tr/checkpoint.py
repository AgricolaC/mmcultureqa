"""Crash-safe resumable JSONL checkpoints and strict submission export.

A Colab disconnect can leave a truncated last line, and a retried item appends a
second line with the same id; a duplicate id is a hard rejection on the leaderboard
(plan-review A7). Loading therefore skips corrupt lines and compacts by id, and
export writes exactly the expected ids once each.
"""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

from .postprocess import clean_tr_answer


def _answer_text(record: dict) -> str:
    for key in ("raw_answer", "clean_answer", "answer"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def load_checkpoint_jsonl(path: Path) -> tuple[dict[str, dict], int]:
    """Return ``(records_by_id, n_dropped)``.

    Lines that are not JSON objects with an ``id`` are dropped and counted. For a
    repeated id the latest non-empty record wins; a later empty record never erases
    an earlier answer, and an id with only empty records keeps its latest record.
    """
    path = Path(path)
    records: dict[str, dict] = {}
    dropped = 0
    if not path.exists():
        return records, dropped
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1
                continue
            if not isinstance(record, dict) or "id" not in record:
                dropped += 1
                continue
            rid = str(record["id"])
            previous = records.get(rid)
            if previous is None or _answer_text(record) or not _answer_text(previous):
                records[rid] = record
    return records, dropped


def append_checkpoint_record(path: Path, record: dict) -> None:
    """Append one JSON line, then ``flush`` and ``fsync``.

    If the file ends without a newline (a truncated write), a newline is written
    first so the new record never fuses with the corrupt fragment.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("ab+") as fh:
        fh.seek(0, os.SEEK_END)
        if fh.tell() > 0:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                line = "\n" + line
        fh.write(line.encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())


def _submission_answer(record: dict, use_cleaned: bool) -> str:
    raw = record.get("raw_answer")
    if raw is None:
        raw = record.get("answer")
    if not use_cleaned:
        return str(raw or "")
    if raw is not None:
        return clean_tr_answer(str(raw))
    return clean_tr_answer(str(record.get("clean_answer") or ""))


def export_submission(records_by_id: dict[str, dict], expected_ids: list[str], out_jsonl: Path, *,
                      use_cleaned: bool = True, make_zip: bool = True) -> Path:
    """Write ``{"id", "answer", "lang": "tr"}`` lines in ``expected_ids`` order.

    Raises ``ValueError`` before writing anything if ``expected_ids`` has duplicates or
    if any id is missing from or extra to ``records_by_id``. With ``make_zip`` the file
    is also packed as ``prediction.jsonl`` inside ``<out_jsonl.stem>.zip``, and the zip
    path is returned; otherwise the jsonl path is returned.
    """
    out_jsonl = Path(out_jsonl)
    expected = [str(i) for i in expected_ids]
    if len(set(expected)) != len(expected):
        raise ValueError(f"expected_ids has {len(expected) - len(set(expected))} duplicate ids")
    missing = [i for i in expected if i not in records_by_id]
    extra = sorted(set(records_by_id) - set(expected))
    if missing or extra:
        raise ValueError(f"id mismatch: missing={len(missing)} (e.g. {missing[:3]}), "
                         f"extra={len(extra)} (e.g. {extra[:3]})")
    lines = [json.dumps({"id": i, "answer": _submission_answer(records_by_id[i], use_cleaned), "lang": "tr"},
                        ensure_ascii=False) + "\n" for i in expected]
    empty = sum(1 for i in expected if not _submission_answer(records_by_id[i], use_cleaned).strip())
    if empty:
        print(f"[export] WARNING: {empty} empty answers; each scores 0")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_name(out_jsonl.name + ".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp, out_jsonl)
    if not make_zip:
        return out_jsonl
    zpath = out_jsonl.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_jsonl, arcname="prediction.jsonl")
    return zpath
