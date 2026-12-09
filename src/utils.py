"""Shared application helpers."""

from __future__ import annotations

from io import BytesIO
from typing import Iterable

from src.ranker import CandidateResult, results_dataframe


def prepare_uploads(
    uploads: Iterable[tuple[str, bytes]],
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Remove duplicate uploads by content hash and report duplicate filenames."""
    unique_uploads: list[tuple[str, bytes]] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    from hashlib import sha256

    for filename, content in uploads:
        content_hash = sha256(content).hexdigest()
        if content_hash in seen:
            duplicates.append(filename)
            continue
        seen.add(content_hash)
        unique_uploads.append((filename, content))
    return unique_uploads, duplicates


def csv_bytes(candidates: Iterable[CandidateResult]) -> bytes:
    """Serialize candidate ranking as UTF-8 CSV bytes."""
    return results_dataframe(candidates).to_csv(index=False).encode("utf-8-sig")


def excel_bytes(candidates: Iterable[CandidateResult]) -> bytes:
    """Serialize candidate ranking as an Excel workbook."""
    output = BytesIO()
    results_dataframe(candidates).to_excel(output, index=False, engine="openpyxl")
    return output.getvalue()
