
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "support_tickets_clean.csv"
MODEL_DIR = ROOT / "models" / "classification"
REPORT_DIR = ROOT / "reports" / "day2"
ARTIFACT_DIR = ROOT / "artifacts" / "nlp"

for folder in [MODEL_DIR, REPORT_DIR, ARTIFACT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def train_ticket_classifier():
    print("\nSUPPORT TICKET NLP CLASSIFICATION")
    print("=" * 55)

    df = pd.read_csv(DATA_FILE)

    required_columns = ["ticket_text", "category"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    df = df.dropna(subset=required_columns).copy()

    df["ticket_text"] = df["ticket_text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    df = df[
        (df["ticket_text"] != "") &
        (df["category"] != "")
    ]

    X = df["ticket_text"]
    y = df["category"]

    if y.nunique() < 2:
        raise ValueError("At least two ticket categories are required.")

    print("Total tickets:", len(df))
    print("\nCategory distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    print("\nTraining TF-IDF + Logistic Regression...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    f1 = f1_score(y_test, predictions,average="weighted",zero_division=0,)

    print("\nMODEL PERFORMANCE")
    print("-" * 55)
    print("Accuracy:", round(accuracy, 4))
    print("Weighted F1-score:", round(f1, 4))

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    labels = model.classes_

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels,
    )

    display.plot(
        xticks_rotation=45,
        cmap="Blues",
    )

    plt.title("Support Ticket Category Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "ticket_category_confusion_matrix.png",
        dpi=150,
    )

    plt.close()

    joblib.dump(
        model,
        MODEL_DIR / "ticket_classifier.joblib",
    )

    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "target": "category",
        "total_tickets": len(df),
        "training_tickets": len(X_train),
        "testing_tickets": len(X_test),
        "accuracy": float(accuracy),
        "weighted_f1_score": float(f1),
        "classification_report": report,
        "categories": labels.tolist(),
    }

    with open(
        ARTIFACT_DIR / "ticket_classifier_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved model:")
    print(MODEL_DIR / "ticket_classifier.joblib")

    print("\nSaved confusion matrix:")
    print(REPORT_DIR / "ticket_category_confusion_matrix.png")

    print("\nTicket classification completed successfully.")


if __name__ == "__main__":
    train_ticket_classifier()
