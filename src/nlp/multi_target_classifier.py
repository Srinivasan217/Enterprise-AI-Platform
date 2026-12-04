from pathlib import Path
import json

import joblib
import pandas as pd


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score,classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "support_tickets_clean.csv"
MODEL_DIR = ROOT /"models"/"classification"
REPORT_DIR = ROOT / "reports" / "day2"

MODEL_DIR.mkdir(parents=True,exist_ok=True)
REPORT_DIR.mkdir(parents=True,exist_ok=True)


def train_models():
    print("\nMULTI-TARGET TICKET CLASSIFICATION")
    print("=" * 55)

    df = pd.read_csv(DATA_FILE)

    targets = ["category", "priority", "sentiment", "intent"]

    required = ["ticket_text"] + targets
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    df = df.dropna(subset=required).copy()
    df["ticket_text"] = df["ticket_text"].astype(str).str.strip()

    df = df[df["ticket_text"] != ""]

    print("Total usable tickets:", len(df))

    results = {}

    for target in targets:
        print(f"\n{'=' * 55}")
        print(f"TRAINING TARGET: {target.upper()}")
        print("=" * 55)

        X = df["ticket_text"]
        y = df[target].astype(str).str.strip()

        counts = y.value_counts()

        print("\nClass distribution:")
        print(counts)

        if len(counts) < 2 or counts.min() < 2:
            print(f"Skipping {target}: insufficient examples per class.")
            continue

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

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        print("\nAccuracy:", round(accuracy, 4))
        print("Weighted F1:", round(weighted_f1, 4))

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        joblib.dump(
            model,
            MODEL_DIR / f"ticket_{target}_model.joblib",
        )

        results[target] = {
            "accuracy": float(accuracy),
            "weighted_f1": float(weighted_f1),
            "classes": model.classes_.tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0,
            ),
        }

    with open(
        REPORT_DIR / "multi_target_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    print("\nSaved models in:", MODEL_DIR)
    print("Saved metrics in:", REPORT_DIR / "multi_target_metrics.json")
    print("\nMulti-target classification completed.")


if __name__ == "__main__":
    train_models()
