"""Focused tests for weighted candidate matching."""

import pytest

from src.matcher import calculate_match, normalize_weights


def test_match_score_is_bounded_and_respects_required_skills() -> None:
    """A complete skill match produces a finite normalized score."""
    result = calculate_match(
        job_description="Python machine learning engineer",
        resume_text="Python machine learning engineer with experience",
        required_skills={"python", "machine learning"},
        candidate_skills={"python", "machine learning"},
        required_years=5,
        candidate_years=5,
        required_education="Master",
        candidate_education="PhD",
        semantic_score=0.9,
    )

    assert result.skills == 100
    assert 0 <= result.total <= 100
    assert result.total > 75


def test_weights_normalize_to_one_hundred() -> None:
    """Unequal weights preserve their ratio while totaling one hundred."""
    weights = normalize_weights({"Skills": 2, "TF-IDF": 1})

    assert sum(weights.values()) == pytest.approx(100)
    assert weights["Skills"] == pytest.approx(200 / 3)


def test_empty_skill_requirement_scores_zero_skills_component() -> None:
    """Missing JD skills are handled without division errors."""
    result = calculate_match(
        "Role with no taxonomy hits",
        "Resume text",
        set(),
        {"python"},
        0,
        1,
        "",
        "Bachelor",
        0.4,
    )

    assert result.skills == 0
    assert result.total >= 0
