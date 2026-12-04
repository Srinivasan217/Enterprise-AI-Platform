
import json
import csv
from pathlib import Path

from src.rag.hybrid_search import HybridSearch


PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUESTIONS_FILE = PROJECT_ROOT / "data" / "golden_questions.json"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "rag"
RESULTS_FILE = OUTPUT_DIR / "evaluation_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "evaluation_summary.json"


def normalize(text):
    return " ".join(
        str(text).lower().strip().split()
    )


def evaluate_question(search_engine, item):
    question = item["question"]
    expected = item["expected_answer"]

    results = search_engine.search(
        question,
        top_k=5
    )

    retrieved_text = " ".join(
        result["text"] for result in results
    )

    normalized_expected = normalize(expected)
    normalized_retrieved = normalize(retrieved_text)

    # Basic lexical coverage indicator, not a semantic
    # faithfulness or answer-quality metric.
    expected_terms = set(normalized_expected.split())

    matched_terms = [
        term for term in expected_terms
        if term in normalized_retrieved
    ]

    coverage = (
        len(matched_terms) / len(expected_terms)
        if expected_terms else 0
    )

    sources = list(dict.fromkeys(
        result["source"] for result in results
    ))

    return {
        "question": question,
        "expected_answer": expected,
        "retrieved_count": len(results),
        "retrieved_sources": "; ".join(sources),
        "expected_term_coverage": round(coverage, 4),
        "retrieval_found": bool(results)
    }


def main():
    print("\nENTERPRISE RAG EVALUATION")
    print("=" * 60)

    with QUESTIONS_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Golden questions file is empty or invalid."
        )

    for index, item in enumerate(questions, start=1):
        if not item.get("question") or not item.get("expected_answer"):
            raise ValueError(
                f"Question {index} is missing a question or expected answer."
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    search_engine = HybridSearch()

    results = []

    try:
        for index, item in enumerate(questions, start=1):
            print(
                f"Evaluating {index}/{len(questions)}: "
                f"{item['question']}"
            )

            result = evaluate_question(
                search_engine,
                item
            )

            results.append(result)

    finally:
        search_engine.client.close()

    with RESULTS_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    total = len(results)

    retrieval_rate = sum(
        result["retrieval_found"]
        for result in results
    ) / total

    average_coverage = sum(
        result["expected_term_coverage"]
        for result in results
    ) / total

    summary = {
        "total_questions": total,
        "retrieval_success_rate": round(
            retrieval_rate, 4
        ),
        "average_expected_term_coverage": round(
            average_coverage, 4
        ),
        "evaluation_method": (
            "Hybrid retrieval and lexical expected-answer "
            "term coverage. Not a semantic faithfulness score."
        )
    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nEVALUATION SUMMARY")
    print("=" * 60)
    print("Questions:", total)
    print(
        "Retrieval success rate:",
        f"{retrieval_rate * 100:.2f}%"
    )
    print(
        "Average expected-term coverage:",
        f"{average_coverage * 100:.2f}%"
    )

    print("\nSaved files:")
    print(RESULTS_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
