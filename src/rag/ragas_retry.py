
import asyncio
import json
from pathlib import Path

import pandas as pd

from src.rag.ragas_evaluation import build_ragas_metrics, score_metric

BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_FILE = (
    BASE_DIR / "artifacts" / "rag" / "ragas_evaluation_results.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "artifacts" / "rag"
    / "ragas_targeted_faithfulness_expense.json"
)

QUESTION_TEXT = (
    "What are the requirements for employee business expense claims?"
)

# Concise policy claims grounded in the saved retrieved contexts.
TARGETED_ANSWER = """
Business expenses must be reasonable.
Business expenses must be supported by receipts.
Expense claims must be submitted within 10 working days.
Personal expenses are not reimbursable.
Business travel requires manager approval before booking.
Employees should select reasonable travel options.
Travel expense claims must include receipts and be submitted
within 10 working days.
"""


async def main():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {RESULTS_FILE}"
        )

    df = pd.read_csv(RESULTS_FILE)

    matches = df[
        df["question"].astype(str).str.strip().str.lower()
        == QUESTION_TEXT.lower()
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one matching question, found {len(matches)}"
        )

    row = matches.iloc[0]

    original_answer = str(row["answer"])
    contexts = json.loads(row["contexts"])

    if not isinstance(contexts, list) or not contexts:
        raise ValueError("No valid retrieved contexts found.")

    print("\nTARGETED FAITHFULNESS EVALUATION")
    print("=" * 60)
    print("Question:", QUESTION_TEXT)
    print("Retrieved contexts:", len(contexts))
    print("Original full-answer score:", row["faithfulness"])

    metrics = build_ragas_metrics()

    faithfulness = next(
        (metric for metric in metrics if metric.name == "faithfulness"),
        None,
    )

    if faithfulness is None:
        raise RuntimeError("Faithfulness metric was not initialized.")

    result = {
        "question": QUESTION_TEXT,
        "metric": "faithfulness",
        "evaluation_type": "targeted_concise_answer",
        "original_full_answer_faithfulness": (
            None if pd.isna(row["faithfulness"])
            else float(row["faithfulness"])
        ),
        "original_answer": original_answer,
        "evaluated_answer": TARGETED_ANSWER.strip(),
        "retrieved_contexts": contexts,
        "score": None,
        "status": "failed",
        "error": None,
        "methodology_note": (
            "This score evaluates concise policy claims, not the complete "
            "original answer. It must not replace the original full-answer "
            "faithfulness score in the 25-question evaluation."
        ),
    }

    try:
        score = await score_metric(
            faithfulness,
            QUESTION_TEXT,
            TARGETED_ANSWER.strip(),
            contexts,
            str(row["reference"]),
        )

        result["score"] = score
        result["status"] = "success"

        print(f"\nTargeted faithfulness score: {score:.4f}")

    except Exception as error:
        result["error"] = str(error)
        print("\nTargeted evaluation failed:", error)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print("\nSaved targeted result:", OUTPUT_FILE)
    print("Status:", result["status"])
    print("\nOriginal evaluation CSV was not modified.")


if __name__ == "__main__":
    asyncio.run(main())
