
import asyncio
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)

from src.rag.hybrid_search import HybridSearch
from src.rag.reranker import DocumentReranker
from src.rag.query_enhancement import (
    rewrite_query,
    generate_hyde_document,
)
from src.rag.advanced_answer import generate_grounded_answer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

GOLDEN_FILE = PROJECT_ROOT / "data" / "golden_questions.json"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "rag"

MODEL = os.getenv(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)

API_KEY = os.getenv("NVIDIA_API_KEY")
API_BASE = "https://integrate.api.nvidia.com/v1"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_ragas_metrics():
    """Create modern RAGAS LLM and embedding integrations."""

    if not API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    # NVIDIA uses an OpenAI-compatible API.
    client = OpenAI(
        api_key=API_KEY,
        base_url=API_BASE,
    )

    llm = llm_factory(
        model=MODEL,
        provider="openai",
        client=client,
        temperature=0,
        max_tokens=8192,
    )

    # Use the same local embedding model as the retrieval pipeline.
    embeddings = HuggingFaceEmbeddings(
        model=EMBEDDING_MODEL,
        device="cpu",
        normalize_embeddings=True,
    )

    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(
            llm=llm,
            embeddings=embeddings,
        ),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    print("Modern RAGAS LLM integration: READY")
    print("Local embedding integration: READY")

    return metrics


def load_questions():
    if not GOLDEN_FILE.exists():
        raise FileNotFoundError(GOLDEN_FILE)

    with GOLDEN_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Golden questions file is empty or invalid.")

    for index, item in enumerate(questions, start=1):
        if not item.get("question") or not item.get("expected_answer"):
            raise ValueError(
                f"Invalid question record: {index}"
            )

    return questions


def retrieve_contexts(query, search_engine, reranker):
    """Run enhanced hybrid retrieval and reranking."""

    rewritten = rewrite_query(query)
    hyde = generate_hyde_document(query)

    original_results = search_engine.search(
        query,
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

    reranked = reranker.rerank(
        query,
        list(candidates.values()),
        top_k=10,
    )

    # Avoid counting TXT, PDF and DOCX copies of the same document.
    unique = {}

    for result in reranked:
        key = Path(result["source"]).stem.lower()

        if key not in unique:
            unique[key] = result

    return list(unique.values())[:5]


async def score_metric(
    metric,
    question,
    answer,
    contexts,
    reference,
):
    """Pass only the arguments required by each metric."""

    if isinstance(metric, Faithfulness):
        result = await metric.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
        )

    elif isinstance(metric, AnswerRelevancy):
        result = await metric.ascore(
            user_input=question,
            response=answer,
        )

    elif isinstance(metric, ContextPrecision):
        result = await metric.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts,
        )

    elif isinstance(metric, ContextRecall):
        result = await metric.ascore(
            user_input=question,
            retrieved_contexts=contexts,
            reference=reference,
        )

    else:
        raise ValueError(f"Unsupported metric: {metric.name}")

    return float(result.value)


async def evaluate_one(
    index,
    total,
    item,
    search_engine,
    reranker,
    metrics,
):
    question = item["question"]
    reference = item["expected_answer"]

    print(f"\nEvaluating {index}/{total}: {question}")

    contexts_results = retrieve_contexts(
        question,
        search_engine,
        reranker,
    )

    contexts = [
        result["text"]
        for result in contexts_results
    ]

    if contexts:
        answer = generate_grounded_answer(
            question,
            contexts_results,
        )
    else:
        answer = (
            "I could not find sufficient information "
            "in the company knowledge base to answer this question."
        )

    row = {
        "question": question,
        "reference": reference,
        "answer": answer,
        "contexts": json.dumps(
            contexts,
            ensure_ascii=False,
        ),
        "sources": ", ".join(
            result["source"]
            for result in contexts_results
        ),
    }

    for metric in metrics:
        try:
            score = await score_metric(
                metric,
                question,
                answer,
                contexts,
                reference,
            )

            row[metric.name] = score

        except Exception as error:
            print(f"  {metric.name} failed: {error}")
            row[metric.name] = None

    print("  Scores:")

    for name in [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]:
        print(f"    {name}: {row.get(name)}")

    return row


async def main():
    questions = load_questions()

    print("\nENTERPRISE RAGAS EVALUATION")
    print("=" * 60)
    print("Questions:", len(questions))
    print("Evaluation model:", MODEL)
    print("Embedding model:", EMBEDDING_MODEL)

    metrics = build_ragas_metrics()

    search_engine = HybridSearch()
    reranker = DocumentReranker()

    results = []

    try:
        for index, item in enumerate(questions, start=1):
            row = await evaluate_one(
                index,
                len(questions),
                item,
                search_engine,
                reranker,
                metrics,
            )

            results.append(row)

    finally:
        search_engine.client.close()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = pd.DataFrame(results)

    csv_path = OUTPUT_DIR / "ragas_evaluation_results.csv"
    json_path = OUTPUT_DIR / "ragas_evaluation_summary.json"

    dataframe.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    summary = {
        "evaluation": "RAGAS",
        "question_count": len(results),
        "evaluation_model": MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "metrics": {},
    }

    for name in metric_names:
        values = pd.to_numeric(
            dataframe[name],
            errors="coerce",
        ).dropna()

        summary["metrics"][name] = {
            "average": (
                round(float(values.mean()), 4)
                if len(values)
                else None
            ),
            "successful": int(len(values)),
            "failed": int(len(results) - len(values)),
        }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION SUMMARY")
    print("=" * 60)

    for name, values in summary["metrics"].items():
        print(
            f"{name}: {values['average']} "
            f"({values['successful']}/{len(results)} successful)"
        )

    print("\nSaved CSV:", csv_path)
    print("Saved JSON:", json_path)


if __name__ == "__main__":
    asyncio.run(main())

