
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/processed/support_tickets_clean.csv"
MODEL_DIR = ROOT / "models/distilbert_ticket_classifier"
REPORT_DIR = ROOT / "reports/day2"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 64
BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 0.001
MAX_SAMPLES = 600
SEED = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

class TicketDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item


def predict(model, loader, device):
    model.eval()
    actual, predicted = [], []

    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }
            labels = batch.pop("labels")
            outputs = model(**batch)
            predictions = outputs.logits.argmax(dim=1)

            actual.extend(labels.cpu().tolist())
            predicted.extend(predictions.cpu().tolist())

    return actual, predicted


def main():
    print("\nCPU-FRIENDLY DISTILBERT CLASSIFICATION")
    print("=" * 55)

    device = torch.device("cpu")
    torch.set_num_threads(2)

    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=["ticket_text", "category"]).copy()

    df["ticket_text"] = df["ticket_text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[df["ticket_text"] != ""]

    encoder = LabelEncoder()
    df["label"] = encoder.fit_transform(df["category"])

    # Stratified subset so every category is represented.
    subset_size = min(MAX_SAMPLES, len(df))
    subset, _ = train_test_split(
        df,
        train_size=subset_size,
        random_state=SEED,
        stratify=df["label"]
    )

    train_df, test_df = train_test_split(
        subset,
        test_size=0.20,
        random_state=SEED,
        stratify=subset["label"]
    )

    print("Training tickets:", len(train_df))
    print("Testing tickets:", len(test_df))
    print("Categories:", encoder.classes_.tolist())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(encoder.classes_)
    )

    # Freeze the pretrained DistilBERT transformer.
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False

    model.to(device)

    train_dataset = TicketDataset(
        train_df["ticket_text"].tolist(),
        train_df["label"].tolist(),
        tokenizer
    )
    test_dataset = TicketDataset(
        test_df["ticket_text"].tolist(),
        test_df["label"].tolist(),
        tokenizer
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )

    print("\nTraining classification head...")
    model.train()

    total_batches = len(train_loader)

    for epoch in range(EPOCHS):
        total_loss = 0

        for batch_number, batch in enumerate(train_loader, start=1):
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_number % 10 == 0 or batch_number == total_batches:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_number}/{total_batches} | "
                    f"Loss: {loss.item():.4f}",
                    flush=True
                )

        print(
            "Average training loss:",
            round(total_loss / total_batches, 4)
        )

    actual, predicted = predict(model, test_loader, device)

    accuracy = accuracy_score(actual, predicted)
    weighted_f1 = f1_score(
        actual,
        predicted,
        average="weighted",
        zero_division=0
    )

    print("\nTEST RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Weighted F1:", round(weighted_f1, 4))

    print(
        classification_report(
            actual,
            predicted,
            labels=list(range(len(encoder.classes_))),
            target_names=encoder.classes_.tolist(),
            zero_division=0
        )
    )

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    metrics = {
        "model": "DistilBERT frozen encoder",
        "training_method": "Classification head training",
        "training_samples": len(train_df),
        "testing_samples": len(test_df),
        "accuracy": float(accuracy),
        "weighted_f1": float(weighted_f1),
        "categories": encoder.classes_.tolist()
    }

    with open(
        REPORT_DIR / "distilbert_ticket_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved model:", MODEL_DIR)
    print("Saved metrics:", REPORT_DIR / "distilbert_ticket_metrics.json")
    print("\nDistilBERT experiment completed.")


if __name__ == "__main__":
    main()
