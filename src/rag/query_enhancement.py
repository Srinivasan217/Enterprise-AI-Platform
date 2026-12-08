
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.rag.hybrid_search import HybridSearch
from src.rag.reranker import DocumentReranker
from src.analytics.token_tracker import save_token_usage


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

API_KEY = os.getenv("NVIDIA_API_KEY")
MODEL = os.getenv(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b"
)

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def call_nvidia(prompt, operation, conversation_id=None,user_id=None,):
    if not API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing.")

    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.1,
            "max_tokens": 500,
            "reasoning_budget": 0,
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()

    data = response.json()
    answer = data["choices"][0]["message"].get("content")

    if not answer or not answer.strip():
        raise ValueError("NVIDIA returned an empty response.")

    answer = answer.strip()

    # Save actual NVIDIA usage, or estimated usage if unavailable.
    usage = data.get("usage") or {}


    save_token_usage(
        conversation_id=conversation_id,
        model=MODEL,
        operation=operation,
        prompt=prompt,
        completion=answer,
        api_usage=usage,
        user_id=user_id,
    )
    return answer


def rewrite_query(query, conversation_id=None, user_id=None):
    prompt = f"""
Rewrite this enterprise knowledge-base question
as a concise search query.

Preserve its original meaning.
Return only the rewritten query.

Question: {query}
"""

    return call_nvidia(
        prompt,
        operation="query_rewrite",
        conversation_id=conversation_id,
        user_id=user_id,
    )


def generate_hyde_document(query, conversation_id=None, user_id=None):
    prompt = f"""
Write a short hypothetical knowledge-base passage
that could answer this enterprise question.

Do not claim that the passage is an actual company policy.
Return only the hypothetical passage.

Question: {query}
"""

    return call_nvidia(
        prompt,
        operation="hyde_generation",
        conversation_id=conversation_id,
        user_id=user_id,
    )


def main():
    original_query = "What is the employee leave policy?"

    print("\nQUERY ENHANCEMENT")
    print("=" * 55)
    print(f"Original question: {original_query}")

    rewritten_query = rewrite_query(original_query)
    print(f"\nRewritten query: {rewritten_query}")

    hyde_document = generate_hyde_document(original_query)
    print(f"\nHyDE passage:\n{hyde_document}")

    search_engine = HybridSearch()
    reranker = DocumentReranker()

    try:
        original_results = search_engine.search(
            original_query,
            top_k=10
        )

        rewritten_results = search_engine.search(
            rewritten_query,
            top_k=10
        )

        hyde_results = search_engine.semantic_search(
            hyde_document,
            top_k=10
        )

        candidates = {}

        for result in (
            original_results
            + rewritten_results
            + hyde_results
        ):
            candidates[result["chunk_id"]] = result

        combined_results = list(candidates.values())

        reranked_results = reranker.rerank(
            original_query,
            combined_results,
            top_k=5
        )

        print("\nENHANCED RETRIEVAL RESULTS")
        print("=" * 55)

        for index, result in enumerate(
            reranked_results,
            start=1
        ):
            print(f"\nResult {index}")
            print(f"Source: {result['source']}")
            print(f"Category: {result['category']}")
            print(
                f"Rerank score: {result['rerank_score']:.4f}"
            )
            print(f"Content: {result['text'][:400]}")

    finally:
        search_engine.client.close()


if __name__ == "__main__":
    main()
