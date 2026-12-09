"""Candidate-to-job scoring and local semantic similarity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

import numpy as np
from numpy.typing import NDArray
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.extractor import EDUCATION_LEVELS


DEFAULT_WEIGHTS: dict[str, float] = {
    "Skills": 40.0,
    "TF-IDF": 25.0,
    "Semantic": 25.0,
    "Experience": 5.0,
    "Education": 5.0,
}


class EmbeddingModel(Protocol):
    """The subset of SentenceTransformer used by this application."""

    def encode(self, sentences: list[str], **kwargs: object) -> NDArray[np.float32]:
        """Encode sentences as vectors."""


@dataclass(frozen=True)
class MatchBreakdown:
    """Normalized component scores and final weighted score."""

    total: float
    skills: float
    tfidf: float
    semantic: float
    experience: float
    education: float


@st.cache_resource(show_spinner="Loading the local semantic model…")
def load_embedding_model() -> EmbeddingModel:
    """Load and cache the local all-MiniLM-L6-v2 sentence-transformer."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def semantic_similarity(model: EmbeddingModel, job_description: str, resume_text: str) -> float:
    """Compute cosine similarity from local sentence-transformer embeddings."""
    embeddings = model.encode([job_description, resume_text], convert_to_numpy=True)
    return _cosine(embeddings[0], embeddings[1])


def tfidf_similarity(job_description: str, resume_text: str) -> float:
    """Compute word-level TF-IDF cosine similarity, returning zero for empty vocabularies."""
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(
            [job_description, resume_text]
        )
    except ValueError:
        return 0.0
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])


def calculate_match(
    job_description: str,
    resume_text: str,
    required_skills: set[str] | tuple[str, ...],
    candidate_skills: set[str] | tuple[str, ...],
    required_years: float,
    candidate_years: float,
    required_education: str,
    candidate_education: str,
    semantic_score: float,
    weights: Mapping[str, float] | None = None,
) -> MatchBreakdown:
    """Calculate an adjustable, normalized 0–100 weighted match score."""
    selected_weights = normalize_weights(weights or DEFAULT_WEIGHTS)
    required = set(required_skills)
    candidate = set(candidate_skills)
    skills_score = len(required & candidate) / len(required) if required else 0.0
    experience_score = (
        min(candidate_years / required_years, 1.0) if required_years > 0 else 1.0
    )
    required_level = EDUCATION_LEVELS.get(required_education, 0)
    candidate_level = EDUCATION_LEVELS.get(candidate_education, 0)
    education_score = (
        float(candidate_level >= required_level) if required_level else 1.0
    )
    tfidf_score = tfidf_similarity(job_description, resume_text)
    bounded_semantic = min(max(float(semantic_score), 0.0), 1.0)

    components = {
        "Skills": skills_score,
        "TF-IDF": tfidf_score,
        "Semantic": bounded_semantic,
        "Experience": experience_score,
        "Education": education_score,
    }
    total = sum(components[name] * selected_weights[name] for name in components)
    return MatchBreakdown(
        total=round(total, 2),
        skills=round(skills_score * 100, 2),
        tfidf=round(tfidf_score * 100, 2),
        semantic=round(bounded_semantic * 100, 2),
        experience=round(experience_score * 100, 2),
        education=round(education_score * 100, 2),
    )


def normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Normalize component weights to a 100-point total."""
    values = {name: max(float(weights.get(name, 0.0)), 0.0) for name in DEFAULT_WEIGHTS}
    total = sum(values.values())
    if total <= 0:
        raise ValueError("At least one scoring weight must be greater than zero.")
    return {name: value * 100 / total for name, value in values.items()}


def _cosine(left: object, right: object) -> float:
    """Compute cosine similarity for two embedding vectors."""
    import numpy as np

    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    denominator = float(np.linalg.norm(left_array) * np.linalg.norm(right_array))
    if denominator == 0:
        return 0.0
    return min(max(float(np.dot(left_array, right_array) / denominator), 0.0), 1.0)
