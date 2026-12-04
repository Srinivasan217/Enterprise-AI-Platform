
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.rag.hybrid_search import HybridSearch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_MODEL = os.getenv(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b"
)

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def generate_answer(query, results):
    if not NVIDIA_API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    if not results:
        return "I could not find relevant information in the knowledge base."

    context_parts = []

    for result in results:
        source = result["source"]
        page = result.get("page")

        citation = (
            f"[Source: {source}, Page {page}]"
            if page is not None
            else f"[Source: {source}]"
        )

        context_parts.append(
            f"{citation}\n{result['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
Answer the question using only the supplied documents.

Rules:
1. Do not invent facts.
2. Cite factual statements using the supplied source labels.
3. Do not invent page numbers.
4. If the answer is unavailable, say so.
5. Keep the answer clear and concise.

DOCUMENTS:
{context}

QUESTION:
{query}
"""

    payload = {
        "model": NVIDIA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an enterprise knowledge assistant. "
                    "Answer using only the supplied document context."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.1,
        "max_tokens": 1500,
        "reasoning_budget": 0,
        "stream": False
    }

    response = requests.post(
        NVIDIA_URL,
        headers={
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("choices"):
        raise ValueError(
            f"NVIDIA returned no choices: {data}"
        )

    choice = data["choices"][0]
    message = choice.get("message") or {}

    answer = message.get("content")

    if isinstance(answer, list):
        answer = "\n".join(
            item.get("text", "")
            for item in answer
            if isinstance(item, dict)
        )

    if not answer or not answer.strip():
        reasoning = message.get("reasoning_content") or ""

        raise ValueError(
            "NVIDIA returned empty final answer content. "
            f"Finish reason: {choice.get('finish_reason')}. "
            f"Reasoning characters: {len(reasoning)}. "
            f"Usage: {data.get('usage')}"
        )

    return answer.strip()


def main():
    query = "What is the employee leave policy?"

    print("\nENTERPRISE RAG QUESTION ANSWERING")
    print("=" * 55)
    print(f"Question: {query}")

    search_engine = HybridSearch()

    try:
        results = search_engine.search(query, top_k=5)

        print("\nGenerating answer using NVIDIA LLM...")

        answer = generate_answer(query, results)

        print("\nANSWER")
        print("=" * 55)
        print(answer)

    finally:
        search_engine.client.close()


if __name__ == "__main__":
    main()
