
import tiktoken

from src.database.connection import SessionLocal
from src.database.models import TokenUsage


def estimate_tokens(text, model):
    """Estimate token count using tiktoken."""

    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fallback for NVIDIA model names not recognized by tiktoken.
        encoding = tiktoken.get_encoding("cl100k_base")

    return len(encoding.encode(text or ""))

def save_token_usage(
    conversation_id,
    model,
    operation,
    prompt,
    completion,
    api_usage=None,
    user_id=None,
):
    """
    Save actual NVIDIA token usage when available.
    Otherwise, save tiktoken estimates.
    Cost remains NULL until verified model pricing is configured.
    """

    api_usage = api_usage or {}

    if (
        api_usage.get("prompt_tokens") is not None
        and api_usage.get("completion_tokens") is not None
    ):
        prompt_tokens = int(api_usage["prompt_tokens"])
        completion_tokens = int(api_usage["completion_tokens"])
        usage_source = "actual"
    else:
        prompt_tokens = estimate_tokens(prompt, model)
        completion_tokens = estimate_tokens(completion, model)
        usage_source = "estimated"

    total_tokens = (
        int(api_usage["total_tokens"])
        if api_usage.get("total_tokens") is not None
        else prompt_tokens + completion_tokens
    )

    db = SessionLocal()

    try:
        record = TokenUsage(
            conversation_id=conversation_id,
            user_id=int(user_id) if user_id is not None else None,
            model=model,
            operation=operation,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            usage_source=usage_source,
            estimated_cost_usd=None,
        )

        db.add(record)
        db.commit()

        print(
            f"Token usage saved: {total_tokens} tokens "
            f"({usage_source})."
        )

    except Exception as error:
        db.rollback()
        print(f"Token usage recording failed: {error}")

    finally:
        db.close()
