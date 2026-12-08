
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.rag.hybrid_search import HybridSearch
from src.rag.reranker import DocumentReranker
from src.rag.query_enhancement import (
    rewrite_query,
    generate_hyde_document,
)
from src.analytics.token_tracker import save_token_usage


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

API_KEY = os.getenv("NVIDIA_API_KEY")
MODEL = os.getenv(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

MAX_HISTORY_MESSAGES = 10

NO_INFO_MESSAGE = (
    "I could not find sufficient information "
    "in the company knowledge base to answer this question."
)


def remove_duplicate_documents(results):
    unique = {}

    for result in results:
        key = Path(result["source"]).stem.lower()

        if key not in unique:
            unique[key] = result

    return list(unique.values())


def build_source_label(result):
    source = result["source"]
    page = result.get("page")

    if page is not None:
        return f"[Source: {source}, Page {page}]"

    return f"[Source: {source}]"


def validate_citations(answer, allowed_citations):
    citations = re.findall(
        r"\[Source:\s*([^\]]+)\]",
        answer,
    )

    if not citations:
        raise ValueError(
            "Citation validation failed: "
            "the generated answer contains no inline citations."
        )

    allowed_labels = {
        label[len("[Source: "):-1]
        for label in allowed_citations
    }

    for citation in citations:
        if citation.strip() not in allowed_labels:
            raise ValueError(
                "Citation validation failed: "
                f"unsupported source citation: {citation}"
            )

    return True


def format_conversation_history(conversation_history):
    if not conversation_history:
        return "No previous conversation."

    recent_messages = conversation_history[-MAX_HISTORY_MESSAGES:]

    formatted = []

    for message in recent_messages:
        role = message.get("role", "unknown")
        content = message.get("content", "")

        if role not in ("user", "assistant") or not content:
            continue

        formatted.append(
            f"{role.upper()}: {content}"
        )

    if not formatted:
        return "No previous conversation."

    return "\n\n".join(formatted)


def generate_grounded_answer(
    query,
    results,
    conversation_history=None,
    conversation_summary=None,
    conversation_id=None,
    user_id=None,
):
    if not results:
        return NO_INFO_MESSAGE

    context = []
    allowed_citations = []

    for result in results:
        citation = build_source_label(result)
        allowed_citations.append(citation)

        context.append(
            f"{citation}\n{result['text']}"
        )

    history_text = format_conversation_history(
        conversation_history
    )

    summary_text = (
        conversation_summary.strip()
        if conversation_summary
        else "No previous conversation summary."
    )

    prompt = f"""
You are an enterprise knowledge assistant.

Use the supplied company documents as the only factual
evidence for company policies and business information.

LONG-TERM CONVERSATION SUMMARY:

{summary_text}

RECENT CONVERSATION HISTORY:

{history_text}

CURRENT QUESTION:

{query}

STRICT RULES:

1. Use only facts explicitly supported by the supplied documents
   as factual evidence about company policies and business data.
2. Never invent policies, numbers, dates or requirements.
3. Use the conversation summary and recent history only to
   understand context and resolve references.
4. Previous assistant answers are not independent factual evidence.
5. Cite every factual bullet or paragraph using an exact
   source label from the supplied documents.
6. Use this citation format:
   [Source: filename.txt]
7. Preserve supplied page numbers exactly:
   [Source: filename.pdf, Page 2]
8. Never invent filenames or page numbers.
9. Ignore unrelated documents.
10. If documents do not contain enough information,
    clearly state that the knowledge base lacks sufficient information.
11. Clearly distinguish annual leave, casual leave and sick leave.
12. Keep the answer concise and structured.
13. Do not add an unsupported source list at the end.

DOCUMENT CONTEXT:

{chr(10).join(context)}

ANSWER:
"""

    system_prompt = (
        "You are a factual enterprise knowledge assistant. "
        "Use supplied company documents as factual evidence. "
        "Conversation history and summaries are context only. "
        "Every factual claim must have an exact inline citation."
    )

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
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": 0.1,
            "max_tokens": 1200,
            "reasoning_budget": 0,
            "stream": False,
        },
        timeout=120,
    )

    response.raise_for_status()

    data = response.json()

    answer = data["choices"][0]["message"].get("content")

    if not answer or not answer.strip():
        raise ValueError("NVIDIA returned an empty answer.")

    answer = answer.strip()

    # Record actual NVIDIA usage, or estimates if usage is unavailable.
    usage = data.get("usage") or {}

    save_token_usage(
        conversation_id=conversation_id,
        model=MODEL,
        operation="rag_answer",
        prompt=system_prompt + "\n\n" + prompt,
        completion=answer,
        api_usage=usage,
        user_id=user_id,
    )

    validate_citations(answer, allowed_citations)

    return answer


def advanced_rag(
    query,
    conversation_history=None,
    conversation_summary=None,
    conversation_id=None,
    user_id=None,
):
    if not API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing.")

    conversation_history = conversation_history or []

    history_text = format_conversation_history(
        conversation_history
    )

    summary_text = (
        conversation_summary.strip()
        if conversation_summary
        else ""
    )

    retrieval_context = []

    if summary_text:
        retrieval_context.append(
            "Previous conversation summary:\n" + summary_text
        )

    if conversation_history:
        retrieval_context.append(
            "Recent conversation:\n" + history_text
        )

    retrieval_context.append(
        "Current question:\n" + query
    )

    retrieval_query = "\n\n".join(retrieval_context)

    print("\nSTEP 1: QUERY REWRITING")

    rewritten = rewrite_query(retrieval_query, 
                conversation_id=conversation_id,user_id=user_id,)
    print(rewritten)

    print("\nSTEP 2: HYDE GENERATION")

    hyde = generate_hyde_document(retrieval_query,
                        conversation_id=conversation_id,user_id=user_id,)
    print("Hypothetical document generated.")

    search_engine = HybridSearch()
    reranker = DocumentReranker()

    try:
        print("\nSTEP 3: HYBRID RETRIEVAL")

        original_results = search_engine.search(
            retrieval_query,
            top_k=10,
        )

        rewritten_results = search_engine.search(
            rewritten,
            top_k=10,
        )

        hyde_results = search_engine.semantic_search(
            hyde,
            top_k=10,
        )

        candidates = {}

        for result in (
            original_results
            + rewritten_results
            + hyde_results
        ):
            candidates[result["chunk_id"]] = result

        combined = list(candidates.values())

        print(
            f"Unique retrieval candidates: {len(combined)}"
        )
        print("\nDEBUG: ALL RETRIEVED CANDIDATES")

        for result in combined:
            print(
               f"Source: {result['source']} | "
               f"Category: {result.get('category')} | "
               f"Chunk ID: {result['chunk_id']}"
            )
            print(f"Text: {result['text'][:250]}")
            print("-" * 70)
            print("\nSTEP 4: CROSS-ENCODER RERANKING")

        reranked = reranker.rerank(
            retrieval_query,
            combined,
            top_k=10,
        )

        final_results = remove_duplicate_documents(
            reranked
        )

        final_results = final_results[:5]

        print("Final source documents:")
        print("\nDEBUG: FINAL RERANKED RESULTS")

        for result in final_results:
            print(
                f"Source: {result['source']} | "
                f"Score: {result.get('rerank_score')}"
              )
            print(f"Text: {result['text'][:250]}")
            print("-" * 70)
        for result in final_results:
            print("-", result["source"])

        print("\nSTEP 5: GROUNDED ANSWER GENERATION")

        answer = generate_grounded_answer(
            query,
            final_results,
            conversation_history,
            conversation_summary,
            conversation_id,
            user_id,
            )

        print("Citation validation: PASSED")

        return answer

    finally:
        search_engine.client.close()


def main():
    query = "What is the employee leave policy?"

    print("\nADVANCED ENTERPRISE RAG")
    print("=" * 60)
    print("Question:", query)

    answer = advanced_rag(query)

    print("\nFINAL ANSWER")
    print("=" * 60)
    print(answer)


if __name__ == "__main__":
    main()
