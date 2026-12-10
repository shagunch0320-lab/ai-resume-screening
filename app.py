"""Streamlit user interface for ShortlistAI."""

from __future__ import annotations

from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from src.parser import ResumeParseError, extract_document_text
from src.ranker import CandidateResult, filter_candidates, results_dataframe
from src.service import ScreeningError, analyze_screening
from src.utils import csv_bytes, excel_bytes


def main() -> None:
    """Render the recruiter screening page."""
    st.set_page_config(page_title="ShortlistAI", page_icon="📄", layout="wide")
    st.title("ShortlistAI")
    st.caption("Rank the right candidates first.")
    st.caption("A local decision-support tool for comparing resumes with one job description.")

    with st.sidebar:
        st.header("Scoring weights")
        weights = {
            "Skills": st.slider("Skill overlap", 0, 100, 40, 1, help="Matched JD skills divided by required skills."),
            "TF-IDF": st.slider("TF-IDF similarity", 0, 100, 25, 1),
            "Semantic": st.slider("Semantic similarity", 0, 100, 25, 1),
            "Experience": st.slider("Experience fit", 0, 100, 5, 1),
            "Education": st.slider("Education fit", 0, 100, 5, 1),
        }
        total_weight = sum(weights.values())
        if total_weight:
            st.caption(f"Current weights normalize to 100% (raw total: {total_weight}).")
        else:
            st.warning("Increase at least one scoring weight.")

    jd_text = st.text_area("Job description", height=220, placeholder="Paste the full job description here…")
    jd_file = st.file_uploader("Or upload a job description", type=["pdf", "docx", "txt"], key="jd_upload")
    resumes = st.file_uploader(
        "Upload resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="resume_upload",
    )
    run_clicked = st.button("Screen resumes", type="primary", disabled=not total_weight)

    if run_clicked:
        st.session_state.pop("screening_report", None)
        try:
            selected_jd = jd_text
            if jd_file is not None:
                selected_jd = extract_document_text(jd_file.name, jd_file.getvalue()).text
            uploaded_files = [(file.name, file.getvalue()) for file in resumes]
            candidates, rejected, duplicates = analyze_screening(
                selected_jd,
                uploaded_files,
                weights=weights,
            )
            st.session_state["screening_report"] = {
                "candidates": candidates,
                "rejected": rejected,
                "duplicates": duplicates,
            }
        except (ScreeningError, ResumeParseError) as error:
            st.error(str(error))

    report = st.session_state.get("screening_report")
    if report:
        _render_report(report["candidates"], report["rejected"], report["duplicates"])


def _render_report(
    candidates: list[CandidateResult],
    rejected: list[str],
    duplicates: list[str],
) -> None:
    """Render screening warnings, filters, ranking, explanations, and downloads."""
    for message in rejected:
        st.warning(message)
    if duplicates:
        st.info("Skipped duplicate file content: " + ", ".join(duplicates))
    if not any(candidate.matched_skills or candidate.missing_skills for candidate in candidates):
        st.warning("No skills were detected in the job description. Skill overlap scores are zero.")

    required_skills = sorted(
        {
            skill
            for candidate in candidates
            for skill in (*candidate.matched_skills, *candidate.missing_skills)
        }
    )
    first, second, third = st.columns(3)
    minimum_score = first.slider("Minimum score", 0, 100, 0, 1, key="minimum_score")
    minimum_experience = second.number_input(
        "Minimum experience (years)", min_value=0.0, max_value=60.0, value=0.0, step=1.0
    )
    must_have_skills = third.multiselect("Must-have skills", required_skills)
    filtered = filter_candidates(
        candidates,
        minimum_score=minimum_score,
        required_skills=set(must_have_skills),
        minimum_experience=minimum_experience,
    )
    st.subheader(f"Ranked candidates ({len(filtered)} of {len(candidates)})")
    st.dataframe(results_dataframe(filtered), hide_index=True, use_container_width=True)

    csv_column, excel_column, _ = st.columns([1, 1, 4])
    csv_column.download_button(
        "Download CSV",
        data=csv_bytes(filtered),
        file_name="resume_screening_results.csv",
        mime="text/csv",
    )
    excel_column.download_button(
        "Download Excel",
        data=excel_bytes(filtered),
        file_name="resume_screening_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    for rank, candidate in enumerate(filtered, start=1):
        name = candidate.profile.name or "Not detected"
        with st.expander(f"#{rank} · {name} · {candidate.breakdown.total:.1f}/100"):
            chart_data = pd.DataFrame(
                {
                    "Component": ["Skills", "TF-IDF", "Semantic", "Experience", "Education"],
                    "Score (%)": [
                        candidate.breakdown.skills,
                        candidate.breakdown.tfidf,
                        candidate.breakdown.semantic,
                        candidate.breakdown.experience,
                        candidate.breakdown.education,
                    ],
                }
            )
            chart = px.bar(
                chart_data,
                x="Score (%)",
                y="Component",
                orientation="h",
                range_x=[0, 100],
                color="Score (%)",
                color_continuous_scale=["#f87171", "#fbbf24", "#34d399"],
            )
            chart.update_layout(height=250, margin=dict(l=5, r=5, t=10, b=5), coloraxis_showscale=False)
            st.plotly_chart(chart, use_container_width=True)
            _render_skill_chips("Matched", candidate.matched_skills, "#dcfce7", "#166534")
            _render_skill_chips("Missing", candidate.missing_skills, "#fee2e2", "#991b1b")
            st.write(
                f"Matched {len(candidate.matched_skills)} of "
                f"{len(candidate.matched_skills) + len(candidate.missing_skills)} detected JD skills; "
                f"{candidate.profile.years_experience:g} years of experience; "
                f"{candidate.profile.education or 'education not detected'}."
            )
            if candidate.profile.job_titles:
                st.caption("Job titles: " + ", ".join(candidate.profile.job_titles))
            if candidate.profile.email or candidate.profile.phone:
                contact = " · ".join(
                    value
                    for value in (candidate.profile.email, candidate.profile.phone)
                    if value
                )
                st.caption("Contact: " + contact)
            st.caption(f"Source file: {candidate.filename}")


def _render_skill_chips(label: str, skills: tuple[str, ...], background: str, foreground: str) -> None:
    """Render escaped skill labels as accessible colored chips."""
    chip_markup = " ".join(
        f'<span style="display:inline-block;background:{background};color:{foreground};'
        f'padding:4px 9px;border-radius:14px;margin:2px">{escape(skill)}</span>'
        for skill in skills
    )
    st.markdown(f"**{label}:** {chip_markup or 'None'}", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
