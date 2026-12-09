"""Application-level screening workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from src.extractor import (
    ExtractedProfile,
    SkillExtractor,
    extract_profile,
    extract_required_years,
    load_spacy_model,
)
from src.matcher import (
    DEFAULT_WEIGHTS,
    MatchBreakdown,
    calculate_match,
    load_embedding_model,
    semantic_similarity,
)
from src.parser import ParsedDocument, ResumeParseError, clean_text, extract_document_text
from src.ranker import CandidateResult, rank_candidates
from src.utils import prepare_uploads


class ScreeningError(RuntimeError):
    """Raised when a screening run cannot be completed."""


def analyze_screening(
    job_description: str,
    uploads: Sequence[tuple[str, bytes]],
    weights: Mapping[str, float] | None = None,
    skills_path: Path | None = None,
) -> tuple[list[CandidateResult], list[str], list[str]]:
    """Parse, extract, score, and rank uploaded resumes against one job description."""
    if not job_description.strip():
        raise ScreeningError("Add a job description before starting screening.")
    normalized_job_description = clean_text(job_description)
    unique_uploads, duplicate_names = prepare_uploads(uploads)
    if not unique_uploads:
        if duplicate_names:
            raise ScreeningError(
                "Every uploaded resume was a duplicate. Select distinct resume files."
            )
        raise ScreeningError("Upload at least one non-duplicate resume.")

    try:
        nlp = load_spacy_model()
        skill_extractor = SkillExtractor(nlp, skills_path) if skills_path else SkillExtractor(nlp)
        jd_profile = extract_profile(normalized_job_description, skill_extractor, nlp)
        model = load_embedding_model()
    except (OSError, ValueError, ImportError) as error:
        raise ScreeningError(f"Could not initialize screening models: {error}") from error

    rejected: list[str] = []
    accepted: list[tuple[ParsedDocument, ExtractedProfile]] = []
    for filename, content in unique_uploads:
        try:
            document = extract_document_text(filename, content)
            accepted.append((document, extract_profile(document.text, skill_extractor, nlp)))
        except ResumeParseError as error:
            rejected.append(str(error))

    if not accepted:
        raise ScreeningError("No readable resumes were found. " + " ".join(rejected))

    required_years = extract_required_years(normalized_job_description)
    required_skills = set(jd_profile.skills)
    required_education = jd_profile.education
    scoring_weights = weights or DEFAULT_WEIGHTS
    results: list[CandidateResult] = []
    for document, profile in accepted:
        semantic_score = semantic_similarity(
            model,
            normalized_job_description.casefold(),
            document.lowercase_text,
        )
        breakdown: MatchBreakdown = calculate_match(
            job_description=normalized_job_description.casefold(),
            resume_text=document.lowercase_text,
            required_skills=required_skills,
            candidate_skills=profile.skills,
            required_years=required_years,
            candidate_years=profile.years_experience,
            required_education=required_education,
            candidate_education=profile.education,
            semantic_score=semantic_score,
            weights=scoring_weights,
        )
        results.append(
            CandidateResult(
                filename=document.filename,
                profile=profile,
                breakdown=breakdown,
                matched_skills=tuple(sorted(required_skills & set(profile.skills))),
                missing_skills=tuple(sorted(required_skills - set(profile.skills))),
            )
        )

    return rank_candidates(results), rejected, duplicate_names
