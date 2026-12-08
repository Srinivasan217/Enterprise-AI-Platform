
import json
import re
import uuid
import tempfile
import shutil

from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Form,
    Depends,
    status,
)
from fastapi.security import OAuth2PasswordRequestForm

from src.authentication import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user,
)
from src.document_analyzer.analyzer import analyze_resume

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.database.models import (
    User,
    Conversation,
    Message,
    TokenUsage,
    AgentRun,
    AgentApproval,
    AgentAuditLog,
)

from src.agent.react_agent import run_agent
from src.agent.tools import TOOL_REGISTRY
from src.database.connection import SessionLocal,get_db

from src.rag.hybrid_search import HybridSearch
from src.rag.advanced_answer import advanced_rag
from src.rag.conversation_summarizer import summarize_conversation


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CHURN_MODEL_PATH = (
    ROOT / "models" / "classification" / "best_churn_model.joblib"
)

CHURN_METADATA_PATH = (
    ROOT / "artifacts" / "ml" / "churn_model_metadata.json"
)

CUSTOMER_DATA_PATH = (
    ROOT / "data" / "processed" / "customers_clean.csv"
)

MAX_HISTORY_MESSAGES = 10
SUMMARY_TRIGGER_MESSAGES = 12


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Enterprise AI Platform",
    description="API services for the Enterprise AI Platform.",
    version="0.5.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# --------------------------------------------------
# AUTHENTICATION REQUEST AND RESPONSE MODELS
# --------------------------------------------------

class UserRegisterRequest(BaseModel):
    email: str
    password: str


class UserResponse(BaseModel):
    id: int
    email: str
    is_active: bool

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str
# --------------------------------------------------
# USER AUTHENTICATION ENDPOINTS
# --------------------------------------------------

@app.post(
    "/auth/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    request: UserRegisterRequest,
    db: Session = Depends(get_db),
):
    email = request.email.strip().lower()

    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid email address.",
        )

    existing_user = (
        db.query(User)
        .filter(User.email == email)
        .first()
    )

    if existing_user:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        )

    user = User(
        email=email,
        hashed_password=hash_password(request.password),
        is_active=True,
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


@app.post("/auth/login", response_model=TokenResponse)
def login_user(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    email = form_data.username.strip().lower()

    user = (
        db.query(User)
        .filter(User.email == email)
        .first()
    )

    if (
        not user
        or not verify_password(
            form_data.password,
            user.hashed_password,
        )
        or not user.is_active
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        data={"sub": str(user.id)}
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
    }


@app.get("/auth/me", response_model=UserResponse)
def get_my_account(
    current_user: User = Depends(get_current_user),
):
    return current_user


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class ChatRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    conversation_id: str | None = None

class AgentRunRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    conversation_id: str | None = None


class AgentApprovalRequest(BaseModel):
    approved: bool
    decision_note: str | None = None

class ChurnPredictionRequest(BaseModel):
    age: float = Field(ge=0, le=120)

    country: str = Field(min_length=1, max_length=100)
    region: str = Field(min_length=1, max_length=100)

    subscription_type: str = Field(
        min_length=1,
        max_length=100,
    )

    monthly_spend: float = Field(ge=0)

    signup_date: date

    # These fields were completely empty in the
    # current training dataset.
    capital: str | None = None
    world_region: str | None = None
    population: float | None = Field(
        default=None,
        ge=0,
    )


# --------------------------------------------------
# LOAD CHURN MODEL AND TRAINING METADATA
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_churn_resources():
    """
    Load the saved churn model and metadata once.

    Also determine the training reference date and
    identify features that were completely empty.
    """

    if not CHURN_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Churn model file was not found."
        )

    if not CHURN_METADATA_PATH.exists():
        raise FileNotFoundError(
            "Churn metadata file was not found."
        )

    if not CUSTOMER_DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed customer dataset was not found."
        )

    model = joblib.load(CHURN_MODEL_PATH)

    with open(
        CHURN_METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    features = metadata["features"]

    training_dates = pd.read_csv(
        CUSTOMER_DATA_PATH,
        usecols=["signup_date"],
    )

    training_dates["signup_date"] = pd.to_datetime(
        training_dates["signup_date"],
        errors="coerce",
    )

    reference_date = training_dates["signup_date"].max()

    if pd.isna(reference_date):
        raise ValueError(
            "Unable to determine training reference date."
        )

    training_features = [
        feature
        for feature in features
        if feature != "tenure_days"
    ]

    available_columns = pd.read_csv(
        CUSTOMER_DATA_PATH,
        nrows=0,
    ).columns.tolist()

    columns_to_check = [
        feature
        for feature in training_features
        if feature in available_columns
    ]

    training_data = pd.read_csv(
        CUSTOMER_DATA_PATH,
        usecols=columns_to_check,
    )

    unavailable_features = [
        column
        for column in columns_to_check
        if training_data[column].isna().all()
    ]

    return (
        model,
        metadata,
        reference_date,
        unavailable_features,
    )


# --------------------------------------------------
# CHURN PREDICTION
# --------------------------------------------------

def perform_churn_prediction(request: ChurnPredictionRequest):
    """
    Prepare customer features and predict churn
    using the existing saved model.
    """

    (
        model,
        metadata,
        reference_date,
        unavailable_features,
    ) = load_churn_resources()

    features = metadata["features"]

    # Use the same reference-date logic as training.
    signup_timestamp = pd.Timestamp(request.signup_date)

    tenure_days = max(
        0,
        (reference_date.date() - signup_timestamp.date()).days,
    )

    feature_values = {
        "age": request.age,
        "country": request.country,
        "region": request.region,
        "subscription_type": request.subscription_type,
        "monthly_spend": request.monthly_spend,
        "capital": request.capital,
        "world_region": request.world_region,
        "population": request.population,
        "tenure_days": tenure_days,
    }
    # Ignore features that were completely empty
    # in the training dataset.
    for feature in unavailable_features:
        if feature in feature_values:
            feature_values[feature] = float("nan")

    missing_features = [
        feature
        for feature in features
        if feature not in feature_values
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    # Preserve the exact feature order used during training.
    input_data = pd.DataFrame(
        [
            {
                feature: feature_values[feature]
                for feature in features
            }
        ]
    )

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    classes = [
        int(value)
        for value in model.classes_
    ]

    probability_map = {
        class_label: float(probability)
        for class_label, probability in zip(
            classes,
            probabilities,
        )
    }

    if 0 not in probability_map or 1 not in probability_map:
        raise ValueError(
            "The saved model does not contain both expected classes."
        )

    churn_probability = probability_map[1]
    no_churn_probability = probability_map[0]

    return {
        "prediction": prediction,
        "prediction_label": (
            "Churn" if prediction == 1 else "No Churn"
        ),
        "churn_probability": round(
            churn_probability,
            4,
        ),
        "no_churn_probability": round(
            no_churn_probability,
            4,
        ),
        "tenure_days": tenure_days,
        "training_reference_date": str(
            reference_date.date()
        ),
        "model_name": metadata.get("best_model"),
        "features_used": features,
        "unavailable_training_features": unavailable_features,
        "warning": (
            "Some model features had no observed values "
            "during training and therefore provide no "
            "useful predictive information."
            if unavailable_features
            else None
        ),
    }


@app.post(
    "/predict/churn",
    tags=["machine-learning"],
)
async def predict_churn(request: ChurnPredictionRequest,
                        current_user: User = Depends(get_current_user),):
    """
    Predict customer churn using the saved ML model.
    """

    try:
        result = await run_in_threadpool(
            perform_churn_prediction,
            request,
        )

        return result

    except HTTPException:
        raise

    except Exception as error:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Churn prediction failed: {str(error)}",
        )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health", tags=["health"])
async def health_check():
    return {"status": "ok"}


# --------------------------------------------------
# TICKET CLASSIFICATION API
# --------------------------------------------------

class TicketPredictionRequest(BaseModel):
    ticket_text: str = Field(
        min_length=5,
        max_length=5000,
    )


@lru_cache(maxsize=1)
def load_ticket_model():
    """Load the saved ticket classification model once."""

    ticket_model_path = (
        ROOT
        / "models"
        / "classification"
        / "ticket_classifier.joblib"
    )

    if not ticket_model_path.exists():
        raise FileNotFoundError(
            "Ticket classification model was not found."
        )

    return joblib.load(ticket_model_path)


def perform_ticket_prediction(request: TicketPredictionRequest):
    """Predict the category of a support ticket."""

    model = load_ticket_model()

    ticket_text = request.ticket_text.strip()

    if not ticket_text:
        raise ValueError("Ticket text cannot be empty.")

    prediction = str(model.predict([ticket_text])[0])

    probabilities = model.predict_proba([ticket_text])[0]

    classes = [str(value) for value in model.classes_]

    probability_map = {
        category: round(float(probability), 4)
        for category, probability in zip(
            classes,
            probabilities,
        )
    }

    confidence = probability_map[prediction]

    return {
        "ticket_text": ticket_text,
        "predicted_category": prediction,
        "confidence": confidence,
        "probabilities": probability_map,
        "model_name": "TF-IDF + Logistic Regression",
    }


@app.post(
    "/predict/ticket",
    tags=["machine-learning"],
)
async def predict_ticket(request: TicketPredictionRequest,    current_user: User = Depends(get_current_user),
):
    """Predict a support ticket category."""

    try:
        result = await run_in_threadpool(
            perform_ticket_prediction,
            request,
        )

        return result

    except HTTPException:
        raise

    except Exception as error:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Ticket prediction failed: {str(error)}",
        )

# --------------------------------------------------
# DOCUMENT SEARCH
# --------------------------------------------------

def perform_search(query: str, top_k: int):
    search_engine = HybridSearch()

    try:
        results = search_engine.search(
            query,
            top_k=top_k,
        )

        return [
            {
                "source": result["source"],
                "category": result.get("category"),
                "page": result.get("page"),
                "text": result["text"],
                "score": float(result.get("score", 0.0)),
            }
            for result in results
        ]

    finally:
        search_engine.client.close()


@app.post("/search", tags=["rag"])
async def search_documents(request: SearchRequest, current_user: User = Depends(get_current_user),):
    try:
        results = await run_in_threadpool(
            perform_search,
            request.query,
            request.top_k,
        )

        return {
            "query": request.query,
            "total_results": len(results),
            "results": results,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document search failed: {str(error)}",
        )


# --------------------------------------------------
# CONVERSATION SUMMARIZATION
# --------------------------------------------------

def summarize_older_messages(
    conversation_id: str,
    user_id: int,
):
    """
    Summarize older messages while retaining the latest
    MAX_HISTORY_MESSAGES as short-term conversation memory.
    """

    db = SessionLocal()

    try:
        conversation = (
            db.query(Conversation)
            .filter_by(
                conversation_id=conversation_id,
                user_id=user_id,
              )
            .with_for_update()
            .first()
               )

        if conversation is None:
            return

        messages = (
            db.query(Message)
            .filter(
                Message.conversation_id == conversation_id,
                Message.id > (
                    conversation.summary_through_message_id or 0
                ),
            )
            .order_by(Message.id.asc())
            .all()
        )

        if len(messages) <= SUMMARY_TRIGGER_MESSAGES:
            return

        messages_to_summarize = messages[:-MAX_HISTORY_MESSAGES]

        if not messages_to_summarize:
            return

        summary_input = [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in messages_to_summarize
        ]

        new_summary = summarize_conversation(
            conversation.summary,
            summary_input,
            conversation_id=conversation_id,
            user_id=user_id,
           )

        conversation.summary = new_summary

        conversation.summary_through_message_id = (
            messages_to_summarize[-1].id
        )

        conversation.updated_at = datetime.now(timezone.utc)

        db.commit()

        print(
            "Conversation summary updated. "
            f"Messages summarized: {len(messages_to_summarize)}"
        )

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


# --------------------------------------------------
# CONVERSATION CONTEXT
# --------------------------------------------------

def get_conversation_context(conversation_id: str,user_id:int,):
    """
    Retrieve the saved summary and the latest 10 messages.
    """

    db = SessionLocal()

    try:
        conversation = (
            db.query(Conversation)
            .filter_by(conversation_id=conversation_id,user_id=user_id,)
            .first()
        )

        if conversation is None:
            raise ValueError("Conversation not found.")

        messages = (
            db.query(Message)
            .filter_by(conversation_id=conversation_id)
            .order_by(Message.id.desc())
            .limit(MAX_HISTORY_MESSAGES)
            .all()
        )

        messages.reverse()

        history = [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in messages
        ]

        return conversation.summary, history

    finally:
        db.close()


# --------------------------------------------------
# CHAT PROCESSING
# --------------------------------------------------

def process_chat(query: str, requested_conversation_id: str | None,user_id: int,):
    """
    Save the user message, update long-term summary when needed,
    retrieve recent history and generate a context-aware answer.
    """

    if requested_conversation_id:
        try:
            conversation_id = str(
                uuid.UUID(requested_conversation_id)
            )

        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid conversation ID. A valid UUID is required.",
            )

    else:
        conversation_id = str(uuid.uuid4())

    db = SessionLocal()

    try:
        conversation = (
            db.query(Conversation)
            .filter_by(
               conversation_id=conversation_id,
               user_id=user_id,
             )
            .first()
           )

        if conversation is None:

            if requested_conversation_id:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )

            conversation = Conversation(
                conversation_id=conversation_id,
                title=query[:255],
                user_id=user_id,
            )

            db.add(conversation)
            db.flush()

        db.add(
            Message(
                conversation_id=conversation_id,
                role="user",
                content=query,
            )
        )

        conversation.updated_at = datetime.now(timezone.utc)

        db.commit()

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()

    summarize_older_messages(conversation_id,user_id,)

    conversation_summary, conversation_history = (
        get_conversation_context(conversation_id,user_id,)
    )

    print(
        f"\nConversation memory: "
        f"{len(conversation_history)} recent messages retrieved."
    )

    print(
        "Long-term summary: "
        + (
            "Available"
            if conversation_summary
            else "Not created yet"
        )
    )

    answer = advanced_rag(
        query,
        conversation_history=conversation_history,
        conversation_summary=conversation_summary,
        conversation_id=conversation_id,
        user_id=user_id,
    )

    db = SessionLocal()

    try:
        db.add(
            Message(
                conversation_id=conversation_id,
                role="assistant",
                content=answer,
            )
        )

        conversation = (
            db.query(Conversation)
            .filter_by(conversation_id=conversation_id)
            .first()
        )

        conversation.updated_at = datetime.now(timezone.utc)

        db.commit()

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()

    return conversation_id, answer


# --------------------------------------------------
# CHAT API
# --------------------------------------------------

@app.post("/chat", tags=["rag"])
async def chat(request: ChatRequest,current_user: User = Depends(get_current_user),):
    try:
        conversation_id, answer = await run_in_threadpool(
            process_chat,
            request.query,
            request.conversation_id,
            current_user.id,
           )

        return StreamingResponse(
            stream_answer(answer, conversation_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"RAG chat failed: {str(error)}",
        )


# --------------------------------------------------
# STREAMING RESPONSE
# --------------------------------------------------

def stream_answer(answer: str, conversation_id: str):

    yield (
        "data: "
        + json.dumps(
            {"conversation_id": conversation_id}
        )
        + "\n\n"
    )

    chunks = re.findall(
        r".{1,60}(?:\s+|$)",
        answer,
    )

    for chunk in chunks:
        yield (
            "data: "
            + json.dumps({"delta": chunk})
            + "\n\n"
        )

    yield 'data: {"done": true}\n\n'


# --------------------------------------------------
# CONVERSATION HISTORY API
# --------------------------------------------------

@app.get(
    "/conversations/{conversation_id}",
    tags=["conversations"],
)
async def get_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
):
    """
    Retrieve a conversation only if it belongs to
    the authenticated user.
    """

    try:
        conversation_id = str(
            uuid.UUID(conversation_id)
        )

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID.",
        )

    db = SessionLocal()

    try:
        # Verify that this conversation belongs to
        # the authenticated user.
        owned_run = (
            db.query(AgentRun)
            .filter(
                AgentRun.conversation_id == conversation_id,
                AgentRun.user_id == str(current_user.id),
            )
            .first()
        )

        if owned_run is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        # Retrieve the conversation after ownership
        # has been verified.
        conversation = (
            db.query(Conversation)
            .filter_by(
                conversation_id=conversation_id
            )
            .first()
        )

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        return {
            "conversation_id": conversation.conversation_id,
            "title": conversation.title,
            "summary": conversation.summary,
            "summary_through_message_id": (
                conversation.summary_through_message_id
            ),
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "total_messages": len(conversation.messages),
            "messages": [
                {
                    "role": message.role,
                    "content": message.content,
                    "created_at": message.created_at,
                }
                for message in conversation.messages
            ],
        }

    finally:
        db.close()

# --------------------------------------------------
# TOKEN USAGE API
# --------------------------------------------------

@app.get("/usage", tags=["monitoring"])
def get_usage(
    current_user: User = Depends(get_current_user),
):
    db = SessionLocal()

    try:
        # Only retrieve usage records belonging to this user.
        user_usage = db.query(TokenUsage).filter(
            TokenUsage.user_id == current_user.id
        )

        # Overall usage totals for the authenticated user.
        totals = user_usage.with_entities(
            func.count(TokenUsage.id).label("total_operations"),
            func.coalesce(
                func.sum(TokenUsage.prompt_tokens),
                0,
            ).label("prompt_tokens"),
            func.coalesce(
                func.sum(TokenUsage.completion_tokens),
                0,
            ).label("completion_tokens"),
            func.coalesce(
                func.sum(TokenUsage.total_tokens),
                0,
            ).label("total_tokens"),
        ).one()

        # Usage grouped by operation for this user.
        grouped_usage = (
            user_usage.with_entities(
                TokenUsage.operation,
                func.count(TokenUsage.id).label("operations"),
                func.coalesce(
                    func.sum(TokenUsage.prompt_tokens),
                    0,
                ).label("prompt_tokens"),
                func.coalesce(
                    func.sum(TokenUsage.completion_tokens),
                    0,
                ).label("completion_tokens"),
                func.coalesce(
                    func.sum(TokenUsage.total_tokens),
                    0,
                ).label("total_tokens"),
            )
            .group_by(TokenUsage.operation)
            .all()
        )

        # Latest 20 usage records belonging to this user.
        recent_records = (
            user_usage
            .order_by(TokenUsage.created_at.desc())
            .limit(20)
            .all()
        )

        return {
            "summary": {
                "total_operations": totals.total_operations,
                "prompt_tokens": totals.prompt_tokens,
                "completion_tokens": totals.completion_tokens,
                "total_tokens": totals.total_tokens,
            },
            "by_operation": [
                {
                    "operation": row.operation,
                    "operations": row.operations,
                    "prompt_tokens": row.prompt_tokens,
                    "completion_tokens": row.completion_tokens,
                    "total_tokens": row.total_tokens,
                }
                for row in grouped_usage
            ],
            "recent_records": [
                {
                    "id": record.id,
                    "conversation_id": record.conversation_id,
                    "model": record.model,
                    "operation": record.operation,
                    "prompt_tokens": record.prompt_tokens,
                    "completion_tokens": record.completion_tokens,
                    "total_tokens": record.total_tokens,
                    "usage_source": record.usage_source,
                    "estimated_cost_usd": (
                        float(record.estimated_cost_usd)
                        if record.estimated_cost_usd is not None
                        else None
                    ),
                    "created_at": record.created_at,
                }
                for record in recent_records
            ],
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve usage statistics: {str(error)}",
        )

    finally:
        db.close()

# --------------------------------------------------
# DOCUMENT ANALYSER API
# --------------------------------------------------

@app.post("/analyze/document", tags=["document-analysis"])
async def analyze_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),

):
    """Analyze an uploaded PDF, DOCX or TXT resume."""

    allowed_extensions = {".pdf", ".docx", ".txt"}

    file_extension = Path(file.filename or "").suffix.lower()

    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX and TXT files are supported.",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 10 MB.",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=file_extension,
            delete=False,
        ) as temp_file:
            temp_file.write(contents)
            temp_path = Path(temp_file.name)

        result, analysis_method = await run_in_threadpool(
            analyze_resume,
            temp_path,
        )

        return {
            "filename": Path(file.filename).name,
            "analysis_method": analysis_method,
            "candidate_analysis": result.model_dump(),
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document analysis failed: {str(error)}",
        )

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

        await file.close()


# --------------------------------------------------
# REACT AGENT API
# --------------------------------------------------


@app.post("/agent/run", tags=["agent"])
async def execute_agent(
    request: AgentRunRequest,
    current_user: User = Depends(get_current_user),
):
    """Run the enterprise ReAct agent with persistent conversations."""

    history = []
    conversation_summary = None
    conversation_id = request.conversation_id

    try:
        db = SessionLocal()

        try:
            # ------------------------------------------
            # CREATE OR LOAD CONVERSATION
            # ------------------------------------------

            if conversation_id:
                conversation = (
                    db.query(Conversation)
                    .filter(
                        Conversation.conversation_id == conversation_id
                    )
                    .first()
                )

                if conversation is None:
                    raise HTTPException(
                        status_code=404,
                        detail="Conversation not found.",
                    )
                    owned_run = (
                        db.query(AgentRun)
                        .filter(
                            AgentRun.conversation_id == conversation_id,
                            AgentRun.user_id == str(current_user.id),
                        )
                        .first()
                        )

                    if not owned_run:
                        raise HTTPException(
                            status_code=404,
                            detail="Conversation not found.",
                          )
            else:
                conversation_id = str(uuid4())

                conversation = Conversation(
                    conversation_id=conversation_id,
                    title=request.query[:255],
                )

                db.add(conversation)
                db.commit()
                db.refresh(conversation)

            # ------------------------------------------
            # LONG-TERM MEMORY
            # ------------------------------------------

            conversation_summary = conversation.summary

            # ------------------------------------------
            # SHORT-TERM MEMORY
            # ------------------------------------------

            recent_messages = (
                db.query(Message)
                .filter(
                    Message.conversation_id == conversation_id
                )
                .order_by(
                    Message.created_at.desc(),
                    Message.id.desc(),
                )
                .limit(10)
                .all()
            )

            recent_messages.reverse()

            history = [
                {
                    "role": message.role,
                    "content": message.content,
                }
                for message in recent_messages
                if message.role in ("user", "assistant")
            ]

        finally:
            db.close()

        # ------------------------------------------
        # EXECUTE AGENT
        # ------------------------------------------

        result = await run_in_threadpool(
            run_agent,
            request.query,
            conversation_id,
            str(current_user.id),
            history=history,
            conversation_summary=conversation_summary,
           )

        # ------------------------------------------
        # UPDATE CONVERSATION TIMESTAMP
        # ------------------------------------------

        db = SessionLocal()

        try:
            conversation = (
                db.query(Conversation)
                .filter(
                    Conversation.conversation_id == conversation_id
                )
                .first()
            )

            if conversation:
                conversation.updated_at = datetime.now(timezone.utc)
                db.commit()

        finally:
            db.close()

        # Return conversation ID to frontend.
        if isinstance(result, dict):
            result["conversation_id"] = conversation_id

        return result

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Agent execution failed: {str(error)}",
        )


# --------------------------------------------------
# LIST SAVED AGENT CONVERSATIONS
# --------------------------------------------------


@app.get("/agent/conversations", tags=["agent"])
def get_agent_conversations(
    current_user: User = Depends(get_current_user),
):
    """Return saved agent conversations for the authenticated user."""
    db = SessionLocal()

    try:
        authenticated_user_id = str(current_user.id)

        conversation_ids = [
            row[0]
            for row in (
                db.query(AgentRun.conversation_id)
                .filter(
                    AgentRun.user_id == authenticated_user_id,
                    AgentRun.conversation_id.isnot(None),
                )
                .distinct()
                .all()
            )
        ]

        if not conversation_ids:
            return {
                "user_id": authenticated_user_id,
                "total_conversations": 0,
                "conversations": [],
            }

        conversations = (
            db.query(Conversation)
            .filter(
                Conversation.conversation_id.in_(conversation_ids)
            )
            .order_by(Conversation.updated_at.desc())
            .all()
        )

        results = []

        for conversation in conversations:
            message_count = (
                db.query(Message)
                .filter(
                    Message.conversation_id
                    == conversation.conversation_id
                )
                .count()
            )

            results.append({
                "conversation_id": conversation.conversation_id,
                "title": conversation.title,
                "summary": conversation.summary,
                "total_messages": message_count,
                "created_at": conversation.created_at,
                "updated_at": conversation.updated_at,
            })

        return {
            "user_id": authenticated_user_id,
            "total_conversations": len(results),
            "conversations": results,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load agent conversations: {str(error)}",
        )

    finally:
        db.close()



# --------------------------------------------------
# HUMAN APPROVAL API
# --------------------------------------------------

@app.post("/agent/approve/{action_id}", tags=["agent"])
def approve_agent_action(
    action_id: str,
    request: AgentApprovalRequest,
    current_user: User = Depends(get_current_user),
):

    """Approve or reject a pending agent action."""

    db = SessionLocal()

    try:
        approval = (
            db.query(AgentApproval)
            .filter(
                AgentApproval.action_id == action_id
            )
            .with_for_update()
            .first()
        )

        if not approval:
            raise HTTPException(
                status_code=404,
                detail="Approval action not found.",
            )

        if approval.status != "pending":
            raise HTTPException(
                status_code=409,
                detail=f"Action already processed: {approval.status}",
            )

        run = (
            db.query(AgentRun)
            .filter(
                AgentRun.run_id == approval.run_id
            )
            .first()
        )

        if not run:
            raise HTTPException(
                status_code=404,
                detail="Associated agent run not found.",
            )
        if run.user_id != str(current_user.id):
            raise HTTPException(
                status_code=404,
                detail="Approval action not found.",
          )
        approval.decided_by = str(current_user.id)
        approval.decision_note = request.decision_note
        approval.decided_at = datetime.now(timezone.utc)

        # ------------------------------------------
        # REJECT ACTION
        # ------------------------------------------

        if not request.approved:

            approval.status = "rejected"

            run.status = "rejected"
            run.final_output = "The requested action was rejected."

            if run.conversation_id:
                db.add(
                    Message(
                        conversation_id=run.conversation_id,
                        role="assistant",
                        content="The requested action was rejected.",
                    )
                )

                conversation = (
                    db.query(Conversation)
                    .filter(
                        Conversation.conversation_id
                        == run.conversation_id
                    )
                    .first()
                )

                if conversation:
                    conversation.updated_at = datetime.now(timezone.utc)

            db.add(
                AgentAuditLog(
                    run_id=approval.run_id,
                    actor=str(current_user.id),
                    event_type="approval_rejected",
                    details=json.dumps({
                        "action_id": action_id,
                        "decision_note": request.decision_note,
                    }),
                )
            )

            db.commit()

            return {
                "action_id": action_id,
                "status": "rejected",
                "message": "The action was rejected.",
            }

        # ------------------------------------------
        # APPROVE ACTION
        # ------------------------------------------

        tool_name = approval.action_type

        if tool_name not in TOOL_REGISTRY:
            raise HTTPException(
                status_code=400,
                detail="Approved tool is not registered.",
            )

        tool = TOOL_REGISTRY[tool_name]

        if not tool.get("requires_approval"):
            raise HTTPException(
                status_code=400,
                detail="This tool does not require approval.",
            )

        action_payload = json.loads(
            approval.action_payload
        )

        # Execute only after explicit human approval.
        # draft_email creates a draft; it does not send email.
        tool_result = tool["function"](**action_payload)

        approval.status = "approved"

        run.status = "completed"
        run.final_output = json.dumps(
            tool_result,
            default=str,
        )

        if run.conversation_id:
            db.add(
                Message(
                    conversation_id=run.conversation_id,
                    role="assistant",
                    content=json.dumps(tool_result, default=str),
                )
            )

            conversation = (
                db.query(Conversation)
                .filter(
                    Conversation.conversation_id
                    == run.conversation_id
                )
                .first()
            )

            if conversation:
                conversation.updated_at = datetime.now(timezone.utc)

        db.add(
            AgentAuditLog(
                run_id=approval.run_id,
                actor=str(current_user.id),
                event_type="approval_granted",
                details=json.dumps({
                    "action_id": action_id,
                    "tool_name": tool_name,
                    "result": tool_result,
                }, default=str),
            )
        )

        db.commit()

        return {
            "action_id": action_id,
            "status": "approved",
            "tool_result": tool_result,
            "message": "The approved action was executed successfully.",
        }

    except HTTPException:
        db.rollback()
        raise

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Approval processing failed: {str(error)}",
        )

    finally:
        db.close()
