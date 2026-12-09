"""Focused tests for skills, education, and experience extraction."""

from pathlib import Path

import spacy

from src.extractor import (
    SkillExtractor,
    _extract_job_titles,
    _extract_years_experience,
    extract_profile,
    extract_required_years,
)


def _extractor() -> SkillExtractor:
    """Create an extractor with a small deterministic taxonomy."""
    return SkillExtractor(
        spacy.blank("en"),
        Path(__file__).parents[1] / "data" / "skills.json",
    )


def test_skill_aliases_are_canonicalized() -> None:
    """Acronyms and canonical skill names resolve to the same taxonomy labels."""
    found = _extractor().extract("Built ML models in Python and used sklearn.")

    assert {"machine learning", "python", "scikit-learn"}.issubset(found)


def test_profile_extracts_education_and_contact() -> None:
    """Profiles include contact information and the highest education level."""
    profile = extract_profile(
        "Morgan Reed\nmorgan@example.test\nMaster of Science\nPython developer",
        _extractor(),
        spacy.blank("en"),
    )

    assert profile.name == "Morgan Reed"
    assert profile.email == "morgan@example.test"
    assert profile.education == "Master"
    assert "python" in profile.skills


def test_experience_merges_overlapping_date_ranges() -> None:
    """Overlapping jobs do not double count calendar experience."""
    years = _extract_years_experience(
        "Engineer | Jan 2018 - Dec 2020\nConsultant | Jan 2020 - Jan 2022"
    )

    assert 4.0 <= years <= 4.2


def test_master_data_management_is_not_an_education_credential() -> None:
    """A technical use of 'master' does not create an education requirement."""
    profile = extract_profile("Master data management and Python", _extractor(), spacy.blank("en"))

    assert profile.education == ""


def test_common_go_verb_is_not_detected_as_programming_skill() -> None:
    """The ambiguous language name is only matched in programming contexts."""
    extractor = _extractor()

    assert "go" not in extractor.extract("We go to market after launch.")
    assert "go" in extractor.extract("Go programming experience.")


def test_required_years_supports_relevant_work_experience_wording() -> None:
    """The job-description extractor recognizes common qualified experience phrasing."""
    assert extract_required_years("At least 5+ years of relevant work experience") == 5


def test_job_title_extraction_omits_employer_and_dates() -> None:
    """Pipe-separated resume entries yield the title segment, not the full line."""
    titles = _extract_job_titles("Senior Data Scientist | Acme Analytics | 2020 - Present")

    assert titles == ("Senior Data Scientist",)


def test_job_title_and_education_are_not_fallback_names() -> None:
    """A missing person name does not get replaced by a role or degree heading."""
    profile = extract_profile(
        "Senior Data Scientist\nMaster of Science\nPython skills",
        _extractor(),
        spacy.blank("en"),
    )

    assert profile.name == ""
