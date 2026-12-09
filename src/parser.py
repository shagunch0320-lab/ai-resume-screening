"""Document text extraction for job descriptions and resumes."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re


class ResumeParseError(ValueError):
    """Raised when an uploaded document cannot provide usable text."""


@dataclass(frozen=True)
class ParsedDocument:
    """A document's source metadata and extracted plain text."""

    filename: str
    text: str
    lowercase_text: str
    content_hash: str


def clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters while preserving lines."""
    without_controls = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    normalized_lines = [
        re.sub(r"[^\S\n]+", " ", line).strip()
        for line in without_controls.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    return "\n".join(line for line in normalized_lines if line)


def extract_document_text(filename: str, content: bytes) -> ParsedDocument:
    """Extract text from a supported PDF, DOCX, or TXT document."""
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".pdf":
            import pdfplumber

            with pdfplumber.open(BytesIO(content)) as pdf:
                text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        elif suffix == ".docx":
            from docx import Document

            document = Document(BytesIO(content))
            paragraphs = [paragraph.text for paragraph in document.paragraphs]
            tables = [
                cell.text
                for table in document.tables
                for row in table.rows
                for cell in row.cells
            ]
            text = "\n".join(paragraphs + tables)
        elif suffix == ".txt":
            text = content.decode("utf-8-sig", errors="replace")
        else:
            raise ResumeParseError(f"Unsupported file type: {suffix or 'unknown'}")
    except ResumeParseError:
        raise
    except Exception as error:
        raise ResumeParseError(f"Could not read {filename}: {error}") from error

    normalized = clean_text(text)
    if not normalized:
        if suffix == ".pdf":
            raise ResumeParseError(
                f"{filename} contains no selectable text; it may be scanned. "
                "Use a text-based PDF or OCR it before uploading."
            )
        raise ResumeParseError(f"{filename} is empty or contains no readable text.")

    return ParsedDocument(
        filename=filename,
        text=normalized,
        lowercase_text=normalized.casefold(),
        content_hash=sha256(content).hexdigest(),
    )
