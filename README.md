# Enterprise AI Platform

An enterprise-focused AI platform for document processing, analytics, natural language processing (NLP), and Retrieval-Augmented Generation (RAG). It provides a FastAPI backend and a React-based user interface for interacting with enterprise knowledge.

## Key Features

- Document ingestion and analysis.
- Support for PDF, DOCX, and TXT documents.
- Retrieval-Augmented Generation (RAG) for knowledge-based question answering.
- Hybrid search and document retrieval.
- Conversation storage and history.
- Token usage tracking.
- NVIDIA LLM integration.
- REST API with interactive Swagger documentation.
- React and Vite frontend.

## Technology Stack

**Backend**
- Python 3.14
- FastAPI
- Uvicorn
- Pydantic
- SQLAlchemy / PostgreSQL dependencies
- NVIDIA LLM API

**AI and Data Processing**
- NumPy and Pandas
- Scikit-learn
- Transformers
- Sentence Transformers
- Qdrant
- RAG evaluation tools

**Frontend**
- React 19
- Vite 8
- JavaScript and CSS

## Project Structure

```text
Enterprise-AI-Platform/
├── app/                  # FastAPI application
├── data/                 # Datasets and evaluation data
├── docker/               # Docker configuration
├── documents/            # Enterprise knowledge documents
├── models/               # Generated models
├── notebooks/            # Data exploration notebooks
├── reports/              # Project reports
├── resumes/              # Resume-related resources
├── scripts/              # Utility and testing scripts
├── src/
│   ├── analytics/        # Usage and token tracking
│   ├── database/         # Database models and connection
│   ├── document_analyzer/# Document analysis
│   ├── ml/               # Machine learning
│   ├── nlp/              # NLP components
│   └── rag/              # RAG pipeline
├── tests/                # Automated tests
├── ui/                   # React frontend
├── .env.example          # Environment template
├── requirements.txt      # Python dependencies
└── docker-compose.yml    # Docker services
```

## Prerequisites

- Python 3.14 (or a compatible supported version)
- Node.js and npm
- NVIDIA API credentials for LLM functionality
- Docker Desktop if using the containerized database

## Backend Setup (Windows PowerShell)

Open PowerShell in the project root:

```powershell
cd "D:\Office project training\Enterprise-AI-Platform"
```

Activate the existing virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Configure environment variables using the example file:

```powershell
Copy-Item .env.example .env
```

Add the required API credentials and configuration to `.env`. Never commit this file.

Start the backend:

```powershell
python -m uvicorn app.api:app --reload --host 127.0.0.1 --port 8000
```

Backend URL:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

## Frontend Setup

Open a second PowerShell terminal:

```powershell
cd "D:\Office project training\Enterprise-AI-Platform\ui"
```

Install frontend dependencies:

```powershell
npm install
```

Start the development server:

```powershell
npm run dev
```

Open the local URL displayed by Vite, normally:

http://localhost:5173

### Frontend Production Build

```powershell
npm run build
```

### Frontend Lint

```powershell
npm run lint
```

## API Endpoints

The FastAPI application provides endpoints for application health, document search, chat, and usage-related operations.

Visit `/docs` while the backend is running to see the actual available endpoints and request schemas.

## Testing

Activate the Python virtual environment from the project root.

Run automated tests:

```powershell
python -m pytest -v
```

Run JSON extraction checks:

```powershell
python .\test_json_parser.py
```

Check NVIDIA API connectivity:

```powershell
python .\scripts\test_nvidia_chat.py
```

Build the frontend:

```powershell
cd .\ui
npm run build
```

## Configuration and Security

- Keep API keys and credentials in `.env`.
- Never commit `.env` to Git.
- Use `.env.example` to document required configuration variables without exposing secrets.
- Do not commit confidential employee, customer, or business data.
- Use authorized data sources for document ingestion and analysis.

## Notes

This project is intended as an enterprise AI learning and development platform. Validate security, access control, data privacy, and deployment configuration before production use.