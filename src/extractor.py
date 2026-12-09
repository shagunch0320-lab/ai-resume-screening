"""Resume and job-description information extraction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re
from typing import Any

import spacy
from spacy.matcher import PhraseMatcher
from spacy.language import Language


DEFAULT_SKILLS_PATH = Path(__file__).resolve().parents[1] / "data" / "skills.json"
EDUCATION_LEVELS = {"Diploma": 1, "Bachelor": 2, "Master": 3, "PhD": 4}
EXPERIENCE_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?"
    r"(?:(?:professional|relevant|related|industry|work)\s+)*(?:work\s+)?experience\b",
    re.IGNORECASE,
)
ROLE_MARKER_PATTERN = re.compile(
    r"\b(engineer|developer|scientist|analyst|manager|architect|designer|"
    r"consultant|administrator|specialist|director|lead|intern|researcher|"
    r"technician|product owner|scrum master)\b",
    re.IGNORECASE,
)
NON_NAME_PATTERN = re.compile(
    r"\b(?:resume|curriculum|linkedin|github|bachelor|master|ph\.?\s*d|"
    r"diploma|science|degree|education|experience|professional|skills|summary|profile)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedProfile:
    """Structured information extracted from one text document."""

    name: str
    email: str
    phone: str
    skills: tuple[str, ...]
    education: str
    years_experience: float
    job_titles: tuple[str, ...]


class SkillExtractor:
    """Extract canonical skills with spaCy's case-insensitive PhraseMatcher."""

    def __init__(self, nlp: Language, taxonomy_path: Path = DEFAULT_SKILLS_PATH) -> None:
        """Build a phrase matcher from a canonical-skill-to-aliases JSON taxonomy."""
        self._nlp = nlp
        self._matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
        self._canonical_by_match_id: dict[int, str] = {}
        try:
            taxonomy: dict[str, list[str]] = json.loads(taxonomy_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Unable to load skills taxonomy at {taxonomy_path}: {error}") from error

        for canonical, aliases in taxonomy.items():
            ambiguous_single_word = {"go", "r"}
            patterns = [
                phrase
                for phrase in [canonical, *aliases]
                if not (canonical in ambiguous_single_word and phrase.casefold() == canonical)
            ]
            self._matcher.add(canonical, [nlp.make_doc(alias) for alias in patterns if alias.strip()])
            self._canonical_by_match_id[nlp.vocab.strings[canonical]] = canonical

    def extract(self, text: str) -> tuple[str, ...]:
        """Return de-duplicated canonical skills found in text."""
        doc = self._nlp(text)
        matches = self._matcher(doc)
        return tuple(sorted({self._canonical_by_match_id[match_id] for match_id, _, _ in matches}))


def load_spacy_model() -> Language:
    """Load en_core_web_sm, downloading it automatically if it is not installed."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download

        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


def extract_profile(text: str, skills: SkillExtractor, nlp: Language | None = None) -> ExtractedProfile:
    """Extract contact fields, skills, education, experience, and job titles."""
    clean = re.sub(r"\s+", " ", text).strip()
    doc = (nlp or skills._nlp)(text)
    return ExtractedProfile(
        name=_extract_name(text, doc),
        email=_first_match(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", clean),
        phone=_extract_phone(clean),
        skills=skills.extract(text),
        education=_extract_education(text),
        years_experience=_extract_years_experience(text),
        job_titles=_extract_job_titles(text),
    )


def extract_required_years(text: str) -> float:
    """Extract the largest explicit experience-duration requirement in a JD."""
    values = [float(match.group(1)) for match in EXPERIENCE_PATTERN.finditer(text)]
    return max(values, default=0.0)


def _extract_name(text: str, doc: Any) -> str:
    """Prefer a short PERSON entity near the beginning of the document."""
    for entity in doc.ents:
        if entity.label_ == "PERSON" and entity.start_char < 250:
            candidate = entity.text.strip()
            if (
                1 <= len(candidate.split()) <= 4
                and not re.search(r"\d|@", candidate)
                and not ROLE_MARKER_PATTERN.search(candidate)
                and not NON_NAME_PATTERN.search(candidate)
            ):
                return candidate
    for line in text.splitlines()[:5]:
        candidate = line.strip()
        if (
            1 <= len(candidate.split()) <= 4
            and len(candidate) < 60
            and not re.search(r"[@\d]", candidate)
            and not ROLE_MARKER_PATTERN.search(candidate)
            and not NON_NAME_PATTERN.search(candidate)
        ):
            return candidate
    return ""


def _extract_education(text: str) -> str:
    """Return the highest education level explicitly mentioned."""
    patterns = {
        "PhD": r"\b(?:ph\.?\s*d\.?|doctorate|doctoral)\b",
        "Master": (
            r"\b(?:master'?s?\s+(?:degree|of|in)|m\.?\s*s\.?|m\.?\s*sc\.?|"
            r"mba|m\.?\s*eng\.?)\b"
        ),
        "Bachelor": (
            r"\b(?:bachelor'?s?\s+(?:degree|of|in)|b\.?\s*s\.?|b\.?\s*sc\.?|"
            r"b\.?\s*eng\.?|undergraduate)\b"
        ),
        "Diploma": r"\b(?:diploma|associate'?s?\s+degree)\b",
    }
    for level in ("PhD", "Master", "Bachelor", "Diploma"):
        if re.search(patterns[level], text, re.IGNORECASE):
            return level
    return ""


def _extract_years_experience(text: str) -> float:
    """Estimate experience as the greater of explicit years or merged work-date spans."""
    explicit = [float(match.group(1)) for match in EXPERIENCE_PATTERN.finditer(text)]
    date_total = _sum_date_ranges(text)
    return round(max(max(explicit, default=0.0), date_total), 1)


def _sum_date_ranges(text: str) -> float:
    """Merge overlapping year/month date ranges and return total calendar years."""
    month_names = (
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    )
    date_token = rf"(?:(?:{month_names})\s+)?(?:19|20)\d{{2}}"
    range_pattern = re.compile(
        rf"\b({date_token})\s*(?:-|–|—|to)\s*({date_token}|present|current|now)\b",
        re.IGNORECASE,
    )
    intervals: list[tuple[int, int]] = []
    current_year = date.today().year
    for match in range_pattern.finditer(text):
        start = _date_to_month(match.group(1), current_year)
        end = _date_to_month(match.group(2), current_year)
        if start is not None and end is not None and start <= end:
            intervals.append((start, end))
    if not intervals:
        return 0.0
    intervals.sort()
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    total_months = sum(end - start for start, end in merged)
    return total_months / 12


def _date_to_month(token: str, current_year: int) -> int | None:
    """Convert a year or month-year token to a comparable month index."""
    if token.lower() in {"present", "current", "now"}:
        return current_year * 12 + date.today().month - 1
    match = re.search(r"(19|20)\d{2}", token)
    if not match:
        return None
    year = int(match.group())
    month = 1
    month_match = re.match(r"([A-Za-z]+)", token.strip())
    if month_match:
        name = month_match.group(1)[:3].title()
        month = {
            "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
            "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
        }.get(name, 1)
    return year * 12 + month - 1


def _extract_job_titles(text: str) -> tuple[str, ...]:
    """Collect likely role titles from lines containing common title indicators."""
    titles: list[str] = []
    for line in text.splitlines():
        candidate = re.sub(r"^[\W\d_]+|[\W\d_]+$", "", line.strip())
        if candidate and len(candidate) <= 90 and ROLE_MARKER_PATTERN.search(candidate):
            if not re.search(r"\b(experience|responsibilities|skills|summary|seeking)\b", candidate, re.I):
                title = candidate.split("|", maxsplit=1)[0].strip()
                titles.append(title)
    return tuple(dict.fromkeys(titles))


def _extract_phone(text: str) -> str:
    """Find a phone-like sequence containing at least seven digits."""
    for match in re.finditer(r"(?<!\w)(?:\+?\d[\d().\-\s]{5,}\d)(?!\w)", text):
        candidate = match.group().strip()
        if 7 <= sum(character.isdigit() for character in candidate) <= 15:
            return candidate
    return ""


def _first_match(pattern: str, text: str) -> str:
    """Return the first case-insensitive regular-expression match."""
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(0) if match else ""
