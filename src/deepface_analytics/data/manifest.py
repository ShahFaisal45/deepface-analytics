from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from deepface_analytics.data.schema import SampleRecord


def load_manifest(path: str | Path) -> list[SampleRecord]:
    records: list[SampleRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(SampleRecord.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"Invalid manifest record at line {line_number}: {exc}") from exc
    return records


def write_manifest(records: Iterable[SampleRecord], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")


def manifest_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_no_group_leakage(records: Iterable[SampleRecord]) -> list[str]:
    group_splits: dict[str, set[str]] = {}
    for record in records:
        for group in (record.identity_id, record.duplicate_group_id):
            if group:
                group_splits.setdefault(group, set()).add(record.split.value)
    return [
        f"Group {group!r} occurs in splits {sorted(splits)}"
        for group, splits in group_splits.items()
        if len(splits) > 1
    ]


def write_manifest_metadata(path: str | Path, metadata: dict[str, object]) -> None:
    Path(path).write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

