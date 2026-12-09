"""Ranking, filtering, and export-friendly candidate results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from src.extractor import ExtractedProfile
from src.matcher import MatchBreakdown


@dataclass(frozen=True)
class CandidateResult:
    """A ranked candidate's extracted profile and match explanation."""

    filename: str
    profile: ExtractedProfile
    breakdown: MatchBreakdown
    matched_skills: tuple[str, ...]
    missing_skills: tuple[str, ...]


def rank_candidates(candidates: Iterable[CandidateResult]) -> list[CandidateResult]:
    """Sort candidates by score descending, with name and filename tie-breakers."""
    return sorted(
        candidates,
        key=lambda item: (-item.breakdown.total, item.profile.name.casefold(), item.filename.casefold()),
    )


def filter_candidates(
    candidates: Iterable[CandidateResult],
    minimum_score: float = 0.0,
    required_skills: set[str] | None = None,
    minimum_experience: float = 0.0,
) -> list[CandidateResult]:
    """Filter ranked candidates by score, must-have skills, and experience."""
    must_have = required_skills or set()
    return [
        candidate
        for candidate in candidates
        if candidate.breakdown.total >= minimum_score
        and must_have.issubset(set(candidate.profile.skills))
        and candidate.profile.years_experience >= minimum_experience
    ]


def results_dataframe(candidates: Iterable[CandidateResult]) -> pd.DataFrame:
    """Convert candidates to the user-facing and CSV/Excel export columns."""
    rows = []
    for rank, candidate in enumerate(candidates, start=1):
        rows.append(
            {
                "Rank": rank,
                "Name": candidate.profile.name or "Not detected",
                "Score": candidate.breakdown.total,
                "Matched Skills": ", ".join(candidate.matched_skills),
                "Missing Skills": ", ".join(candidate.missing_skills),
                "Years of Experience": candidate.profile.years_experience,
                "Education": candidate.profile.education or "Not detected",
                "Job Titles": ", ".join(candidate.profile.job_titles),
                "Resume": candidate.filename,
            }
        )
    return pd.DataFrame(rows)


def breakdown_dict(breakdown: MatchBreakdown) -> dict[str, float]:
    """Return component percentages for visualization."""
    return {
        "Skills": breakdown.skills,
        "TF-IDF": breakdown.tfidf,
        "Semantic": breakdown.semantic,
        "Experience": breakdown.experience,
        "Education": breakdown.education,
    }
