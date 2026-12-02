# Enterprise AI Platform

A Python starter repository for enterprise data ingestion, analytics, NLP, document analysis, retrieval-augmented generation (RAG), and API services.

## Getting started

Requires Python 3.10 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.api:app --reload
```

The API is available at `http://127.0.0.1:8000`; its interactive API documentation is at `http://127.0.0.1:8000/docs`. The initial API exposes `GET /health`.

## Project layout

- `data/raw/` — source datasets; keep real or confidential data out of version control.
- `data/processed/` — generated, cleaned datasets.
- `data/golden_questions.json` — starter location for curated evaluation questions.
- `documents/` — source documents, organized by business function.
- `resumes/` — candidate resumes; contents are ignored by Git.
- `notebooks/` — exploratory and prototyping notebooks.
- `src/` — reusable ingestion, analytics, ML, NLP, document analysis, RAG, agent, security, and database code.
- `app/` — API entry point.
- `tests/` — automated tests.
- `ui/` — user interface.
- `models/`, `reports/`, and `artifacts/` — generated outputs; contents are ignored by Git.

The raw dataset files are small synthetic examples. Replace them with authorized source data before using the platform for real analysis.

## Configuration and data handling

Copy `.env.example` to `.env` for local configuration. Never commit `.env`, credentials, customer data, employee data, or resumes. Add new dependencies to `requirements.txt` and document any required environment variables here.
