# Enterprise AI Platform

An enterprise-focused AI platform combining customer analytics, machine learning, natural language processing (NLP), document intelligence, Retrieval-Augmented Generation (RAG), and AI-powered operational workflows.

The platform provides a FastAPI backend, PostgreSQL persistence, and a React frontend. It integrates NVIDIA LLM services to support intelligent document analysis, knowledge-based question answering, and agent-assisted operations.

## Key Features

### 1. Data Engineering and Analytics
- Synthetic customer, employee, sales, and support-ticket datasets.
- Data ingestion from CSV, Excel, and JSON.
- Data cleaning, transformation, and enrichment.
- Inner, left, and outer dataset joins.
- Customer and business analytics.

### 2. Machine Learning
- Customer churn prediction.
- Customer spending/revenue prediction.
- Customer segmentation.
- Ticket classification.
- Ticket priority, sentiment, and intent prediction.
- Scikit-learn and PyTorch model implementations.
- Transformer-based ticket classification using DistilBERT.

### 3. NLP and Document Intelligence
- Document analysis using an NVIDIA LLM.
- PDF, DOCX, and TXT document processing.
- Structured information extraction.
- Ticket text classification and analysis.
- Resume analysis and candidate evaluation.

### 4. Advanced Retrieval-Augmented Generation
- Document ingestion and chunking.
- Semantic retrieval using Sentence Transformers.
- Qdrant vector database.
- BM25 keyword retrieval.
- Hybrid retrieval with Reciprocal Rank Fusion.
- Cross-encoder reranking.
- Query rewriting and Hypothetical Document Embeddings (HyDE).
- Context-aware responses with source citations.
- Conversation persistence and summarization.
- Streaming responses and token usage tracking.

### 5. AI Agent and Human Approval
A ReAct-based agent with six registered tools:

1. `search_documents`
2. `predict_churn`
3. `classify_ticket`
4. `analyze_document`
5. `calculate`
6. `draft_email`

Additional capabilities:
- Multi-step agent reasoning and tool execution.
- Human-in-the-loop approval for email drafts.
- Approval and rejection workflows.
- Agent execution history and audit events.
- Draft creation without automatically sending emails.

### 6. Backend and Frontend
- FastAPI REST API.
- User authentication and access controls.
- PostgreSQL database persistence.
- Usage and token-cost tracking.
- React 19 frontend.
- Vite development and production build tooling.
- Interactive API documentation through Swagger UI.

## Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python 3.14, FastAPI, Uvicorn, Pydantic |
| Database | PostgreSQL, SQLAlchemy, pgvector |
| Data processing | NumPy, Pandas, OpenPyXL |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch, Transformers, DistilBERT |
| NLP | TF-IDF, Sentence Transformers |
| RAG | Qdrant, BM25, hybrid retrieval, cross-encoder |
| LLM | NVIDIA API, Nemotron |
| Evaluation | RAGAS, pytest |
| Frontend | React 19, Vite 8, JavaScript, CSS |
| Infrastructure | Docker Desktop |

## Project Structure

```text
Enterprise-AI-Platform/
├── app/
│   └── api.py
├── artifacts/
│   ├── document_analysis/
│   ├── ml/
│   └── rag/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── external/
│   └── golden_questions.json
├── documents/
├── models/
│   ├── classification/
│   ├── clustering/
│   ├── regression/
│   ├── nlp/
│   └── distilbert_ticket_classifier/
├── notebooks/
├── reports/
├── scripts/
├── src/
│   ├── agent/
│   ├── analytics/
│   ├── database/
│   ├── document_analyzer/
│   ├── ingestion/
│   ├── ml/
│   ├── nlp/
│   ├── rag/
│   └── security/
├── tests/
├── ui/
├── .env.example
├── .gitignore
├── requirements.txt
├── docker-compose.yml
└── README.md
```

## Prerequisites

- Python 3.14
- Node.js and npm
- Docker Desktop
- PostgreSQL (through the supplied Docker configuration)
- NVIDIA API credentials for LLM-powered functionality

## Installation and Setup

### 1. Clone the repository

```powershell
git clone https://github.com/Srinivasan217/Enterprise-AI-Platform.git

cd Enterprise-AI-Platform
```

### 2. Create and activate a virtual environment

```powershell
py -3.14 -m venv venv

.\venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Configure the required API credentials and database settings in `.env`.

Never commit `.env` or expose API keys in source code.

### 5. Start PostgreSQL

If using the supplied Docker Compose configuration:

```powershell
docker compose up -d
```

Ensure the database is healthy before starting the backend.

### 6. Start the FastAPI backend

From the project root:

```powershell
python -m uvicorn app.api:app --reload --host 127.0.0.1 --port 8000
```

Backend:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs

### 7. Start the React frontend

Open another PowerShell terminal:

```powershell
cd ui

npm install

npm run dev
```

Open the URL displayed by Vite, normally:

http://localhost:5173

## Frontend Validation

Production build:

```powershell
npm run build
```

Lint:

```powershell
npm run lint
```

## Backend Testing

From the project root:

```powershell
python -m pytest -v
```

Check dependency consistency:

```powershell
python -m pip check
```

## Evaluation Results

### RAG Evaluation

The recorded RAGAS evaluation achieved:

| Metric | Result |
|---|---:|
| Faithfulness | 0.8903 |
| Answer relevancy | 0.8565 |
| Context precision | 1.0000 |
| Context recall | 1.0000 |

These results are from the project's recorded evaluation run.

### Automated Testing

Latest verified backend test run:

- 23 tests passed.
- 20 warnings.
- No test failures.

Latest verified frontend production build completed successfully.

### Machine Learning

The recorded churn model evaluation selected Logistic Regression:

| Metric | Result |
|---|---:|
| F1 score | 0.4588 |
| Accuracy | 0.5400 |
| ROC-AUC | 0.5774 |

Refer to the model metadata and evaluation artifacts for additional results.

## Important Model Artifact Note

The DistilBERT model weights file:

`models/distilbert_ticket_classifier/model.safetensors`

is approximately 255 MB and is excluded from the standard GitHub repository because it exceeds GitHub's ordinary 100 MB file limit.

The model configuration and tokenizer files are retained. The weights must be obtained or regenerated separately before running inference with this saved model.

Other smaller model artifacts are maintained in the `models/` directory.

## Security and Configuration

- Keep credentials in environment variables.
- Never commit `.env` or database backup files.
- Do not upload confidential customer or employee information.
- Use appropriate authentication and authorization.
- Review agent actions and approval decisions.
- Validate all inputs and external integrations before production use.

## Project Status

This project is developed as an enterprise AI learning and demonstration platform. It integrates data engineering, machine learning, NLP, document analysis, RAG, and agentic AI workflows into a unified application.

Deployment and production hosting are outside the scope of this submission.
