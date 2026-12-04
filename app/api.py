
import json
import re
import uuid

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from sqlalchemy import func

from src.database.models import Conversation, Message, TokenUsage
from src.rag.hybrid_search import HybridSearch
from src.rag.advanced_answer import advanced_rag
from src.rag.conversation_summarizer import summarize_conversation

from src.database.connection import SessionLocal
from src.database.models import Conversation, Message


MAX_HISTORY_MESSAGES = 10
SUMMARY_TRIGGER_MESSAGES = 12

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

class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class ChatRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    conversation_id: str | None = None



@app.get("/health", tags=["health"])
async def health_check():
    return {"status": "ok"}


def perform_search(query: str, top_k: int):
    search_engine = HybridSearch()

    try:
        results = search_engine.search(query, top_k=top_k)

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
async def search_documents(request: SearchRequest):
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


def summarize_older_messages(conversation_id: str):
    """
    Summarize older messages while retaining the latest
    MAX_HISTORY_MESSAGES as short-term conversation memory.
    """

    db = SessionLocal()

    try:
        conversation = (
            db.query(Conversation)
            .filter_by(conversation_id=conversation_id)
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

        # Keep the latest 10 messages outside the summary.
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


def get_conversation_context(conversation_id: str):
    """
    Retrieve the saved summary and the latest 10 messages.
    """

    db = SessionLocal()

    try:
        conversation = (
            db.query(Conversation)
            .filter_by(conversation_id=conversation_id)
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


def process_chat(query: str, requested_conversation_id: str | None):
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
            .filter_by(conversation_id=conversation_id)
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

    # Update the summary if enough older messages exist.
    summarize_older_messages(conversation_id)

    # Retrieve saved summary and recent conversation messages.
    conversation_summary, conversation_history = (
        get_conversation_context(conversation_id)
    )

    print(
        f"\nConversation memory: "
        f"{len(conversation_history)} recent messages retrieved."
    )

    print(
        "Long-term summary: "
        + ("Available" if conversation_summary else "Not created yet")
    )

    answer = advanced_rag(
       query,
       conversation_history=conversation_history,
       conversation_summary=conversation_summary,
       conversation_id=conversation_id,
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


@app.post("/chat", tags=["rag"])
async def chat(request: ChatRequest):
    try:
        conversation_id, answer = await run_in_threadpool(
            process_chat,
            request.query,
            request.conversation_id,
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


def stream_answer(answer: str, conversation_id: str):
    yield (
        "data: "
        + json.dumps({"conversation_id": conversation_id})
        + "\n\n"
    )

    chunks = re.findall(r".{1,60}(?:\s+|$)", answer)

    for chunk in chunks:
        yield (
            "data: "
            + json.dumps({"delta": chunk})
            + "\n\n"
        )

    yield 'data: {"done": true}\n\n'


@app.get("/conversations/{conversation_id}", tags=["conversations"])
async def get_conversation(conversation_id: str):
    try:
        conversation_id = str(uuid.UUID(conversation_id))
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID.",
        )

    db = SessionLocal()

    try:
        conversation = (
            db.query(Conversation)
            .filter_by(conversation_id=conversation_id)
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

@app.get("/usage", tags=["monitoring"])
def get_usage():
    db = SessionLocal()

    try:
        # Overall token totals
        totals = db.query(
            func.count(TokenUsage.id).label("total_operations"),
            func.coalesce(
                func.sum(TokenUsage.prompt_tokens), 0
            ).label("prompt_tokens"),
            func.coalesce(
                func.sum(TokenUsage.completion_tokens), 0
            ).label("completion_tokens"),
            func.coalesce(
                func.sum(TokenUsage.total_tokens), 0
            ).label("total_tokens"),
        ).one()

        # Usage grouped by operation
        grouped_usage = db.query(
            TokenUsage.operation,
            func.count(TokenUsage.id).label("operations"),
            func.coalesce(
                func.sum(TokenUsage.prompt_tokens), 0
            ).label("prompt_tokens"),
            func.coalesce(
                func.sum(TokenUsage.completion_tokens), 0
            ).label("completion_tokens"),
            func.coalesce(
                func.sum(TokenUsage.total_tokens), 0
            ).label("total_tokens"),
        ).group_by(TokenUsage.operation).all()

        # Latest 20 usage records
        recent_records = (
            db.query(TokenUsage)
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
