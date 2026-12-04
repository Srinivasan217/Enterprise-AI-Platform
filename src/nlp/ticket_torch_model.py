
from pathlib import Path
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "support_tickets_clean.csv"
MODEL_DIR = ROOT / "models" / "nlp"
REPORT_DIR = ROOT / "reports" / "day2"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
MAX_FEATURES = 5000

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


class TicketDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


class TicketNeuralNetwork(nn.Module):
    def __init__(self, input_size, number_of_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, number_of_classes),
        )

    def forward(self, x):
        return self.network(x)


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    actual = []
    predicted = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(outputs, dim=1)

            actual.extend(labels.cpu().numpy())
            predicted.extend(predictions.cpu().numpy())

    average_loss = total_loss / len(loader.dataset)

    return average_loss, actual, predicted


def main():
    print("\nPYTORCH SUPPORT TICKET NEURAL NETWORK")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)
    print("PyTorch version:", torch.__version__)

    df = pd.read_csv(DATA_FILE)

    required = ["ticket_text", "category"]

    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    df = df.dropna(subset=required).copy()
    df["ticket_text"] = df["ticket_text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    df = df[
        (df["ticket_text"] != "") &
        (df["category"] != "")
    ]

    X = df["ticket_text"].tolist()
    y = df["category"].tolist()

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    class_counts = pd.Series(y_encoded).value_counts()

    if len(class_counts) < 2 or class_counts.min() < 3:
        raise ValueError(
            "Each category needs at least 3 examples for this train/validation/test split."
        )

    print("Total tickets:", len(df))
    print("Categories:", list(encoder.classes_))

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y_encoded,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )

    # Fit TF-IDF only on training text to avoid test-data leakage.
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )

    X_train_features = vectorizer.fit_transform(X_train).toarray()
    X_val_features = vectorizer.transform(X_val).toarray()
    X_test_features = vectorizer.transform(X_test).toarray()

    print("\nFeature count:", X_train_features.shape[1])
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    train_dataset = TicketDataset(X_train_features, y_train)
    val_dataset = TicketDataset(X_val_features, y_val)
    test_dataset = TicketDataset(X_test_features, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = TicketNeuralNetwork(
        input_size=X_train_features.shape[1],
        number_of_classes=len(encoder.classes_),
    ).to(device)

    # Give less frequent categories greater weight during training.
    counts = np.bincount(y_train, minlength=len(encoder.classes_))
    class_weights = len(y_train) / (len(counts) * counts)
    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_loss = float("inf")
    checkpoint_path = MODEL_DIR / "ticket_neural_network.pth"

    print("\nStarting training...")

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(features)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        val_loss, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": X_train_features.shape[1],
                    "number_of_classes": len(encoder.classes_),
                    "classes": encoder.classes_.tolist(),
                },
                checkpoint_path,
            )

    # Evaluate the best validation checkpoint on the held-out test set.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    _, actual, predicted = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    accuracy = accuracy_score(actual, predicted)
    weighted_f1 = f1_score(
        actual,
        predicted,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_.tolist(),
        output_dict=True,
        zero_division=0,
    )

    print("\nTEST RESULTS")
    print("=" * 60)
    print("Accuracy:", round(accuracy, 4))
    print("Weighted F1:", round(weighted_f1, 4))

    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=list(range(len(encoder.classes_))),
            target_names=encoder.classes_.tolist(),
            zero_division=0,
        )
    )

    # Save preprocessing information for future predictions.
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classes": encoder.classes_.tolist(),
        },
        MODEL_DIR / "ticket_neural_network_preprocessor.joblib",
    )

    metrics = {
        "model": "PyTorch Feed-Forward Neural Network",
        "target": "category",
        "total_tickets": len(df),
        "training_tickets": len(X_train),
        "validation_tickets": len(X_val),
        "testing_tickets": len(X_test),
        "accuracy": float(accuracy),
        "weighted_f1": float(weighted_f1),
        "classes": encoder.classes_.tolist(),
        "classification_report": report,
    }

    with open(
        REPORT_DIR / "ticket_neural_network_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved neural network:", checkpoint_path)
    print("Saved preprocessor:", MODEL_DIR / "ticket_neural_network_preprocessor.joblib")
    print("Saved metrics:", REPORT_DIR / "ticket_neural_network_metrics.json")
    print("\nPyTorch neural network training completed.")


if __name__ == "__main__":
    main()

