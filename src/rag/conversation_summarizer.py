
import os
import requests

from pathlib import Path
from dotenv import load_dotenv

from src.analytics.token_tracker import save_token_usage


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

API_KEY = os.getenv("NVIDIA_API_KEY")

MODEL = os.getenv(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def summarize_conversation(
    existing_summary,
    messages,
    conversation_id=None,
    user_id=None,
):
    """
    Summarize older conversation messages and record token usage.
    """

    if not API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing.")

    if not messages:
        return existing_summary or ""

    conversation_text = "\n\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in messages
        if message.get("role") in ("user", "assistant")
        and message.get("content")
    )

    if not conversation_text:
        return existing_summary or ""

    prompt = f"""
You are summarizing an enterprise AI conversation.

PREVIOUS SUMMARY:

{existing_summary or "No previous summary."}

NEW OLDER MESSAGES:

{conversation_text}

Create an updated concise summary.

Preserve:
1. Important user questions and topics.
2. Confirmed facts and decisions.
3. Important numerical values and dates.
4. User requirements and constraints.
5. Unresolved questions and follow-up context.

Rules:
- Do not invent information.
- Distinguish confirmed facts from assumptions.
- Do not treat assistant statements as verified company policy.
- Keep the summary concise and useful for future conversation.
- Return only the summary text.
"""

    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": 0.1,
            "max_tokens": 800,
            "reasoning_budget": 0,
            "stream": False,
        },
        timeout=120,
    )

    response.raise_for_status()

    data = response.json()

    summary = data["choices"][0]["message"].get("content", "")

    if not summary.strip():
        raise ValueError(
            "NVIDIA returned an empty conversation summary."
        )

    summary = summary.strip()

    # Record NVIDIA token usage.
    usage = data.get("usage") or {}

    save_token_usage(
    conversation_id=conversation_id,
    model=MODEL,
    operation="conversation_summary",
    prompt=prompt,
    completion=summary,
    api_usage=usage,
    user_id=user_id,
)

    return summary
