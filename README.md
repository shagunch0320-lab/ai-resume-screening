# ShortlistAI

**Rank the right candidates first.**

ShortlistAI is a Streamlit decision-support application that compares a single
job description with multiple PDF, DOCX, and TXT resumes. It extracts structured
candidate information, scores candidates against the job requirements, explains
the score components, and exports a ranked shortlist.

**Live demo:** https://shortlist-ai-2005.streamlit.app

## Requirements and setup

- Python 3.11
- The packages pinned in `requirements.txt`
- Internet access on first use to download the spaCy English model and the
  SentenceTransformer model; resume contents are processed locally.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app automatically installs `en_core_web_sm` the first time it is needed.
The `all-MiniLM-L6-v2` embedding model is downloaded and cached on first use.
Both models run locally after download. Neither resume nor job-description text
is submitted to an external inference service.

### Docker

```bash
docker build -t shortlistai .
docker run --rm -p 8501:8501 shortlistai
```

## Using the application

1. Paste a job description or upload a PDF, DOCX, or TXT job-description file.
2. Upload one or more PDF, DOCX, or TXT resumes.
3. Adjust the five scoring weights in the sidebar. They are normalized to 100%.
4. Start screening, then filter the ranked results and download CSV or Excel.

The project includes a sample JD at `data/sample_jd.txt` and five fictional
resumes in `data/sample_resumes/`.

## Architecture

- `app.py` contains only Streamlit widgets and result presentation.
- `src/parser.py` extracts and normalizes PDF, DOCX, and TXT content and reports
  empty, unreadable, or scanned PDFs.
- `src/extractor.py` uses spaCy and the phrase-matcher taxonomy in
  `data/skills.json` for names, contact details, skills, education, experience,
  and job-title extraction.
- `src/matcher.py` computes skill overlap, TF-IDF cosine similarity, local
  sentence-transformer similarity, experience fit, and education fit.
- `src/ranker.py` ranks, filters, and converts candidates to exportable tables.
- `src/service.py` orchestrates the end-to-end screening workflow.
- `src/utils.py` handles duplicate upload detection and export serialization.
- `tests/` contains focused extractor and matcher tests.

## Scoring

Each component is a value from 0 to 1, combined into a 0–100 score using the
sidebar's normalized weights. Defaults are 40% skill overlap, 25% TF-IDF,
25% semantic similarity, 5% experience fit, and 5% education fit. Skill overlap
is matched detected JD skills divided by all detected JD skills. If the JD has
no detectable taxonomy skills, the skill component is zero and the app warns
the recruiter. Experience fit is capped at full credit at the required years;
when the JD does not specify years, that component receives full credit.
Education fit receives full credit for the required level or a higher level;
when the JD does not specify education, that component receives full credit.

## Testing

```bash
pytest -q
```

## Screenshots

Add application screenshots here after launching the app (for example, the
ranked-candidate table and an expanded candidate explanation).

## Fairness and privacy

This tool assists recruiters and does not replace human decisions. Scores are
recommendations for review, not hiring decisions; verify extracted details and
consider candidates fairly and consistently. Names and contact details are
extracted for identification but do not contribute to match scores. Resume
content is not sent to external inference services.
