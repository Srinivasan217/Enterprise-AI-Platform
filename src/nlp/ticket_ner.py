from pathlib import Path
import re
import json


import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "support_tickets_clean.csv"

OUTPUT_DIR = ROOT / "reports" / "day2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "PHONE": r"\b(?:\+?\d{1,3}[-.\s]?)?\d{10}\b",
    "CUSTOMER_ID": r"\bCUST[-_]?\d{3,}\b",
    "ORDER_ID": r"\b(?:ORD|ORDER)[-_]?\d{3,}\b",
    "TICKET_ID": r"\b(?:TKT|TICKET)[-_]?\d{3,}\b",
    "DATE": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
}


def extract_entities(text):
    entities = {}

    for entity_type, pattern in PATTERNS.items():
        matches = re.findall(pattern, str(text), flags=re.IGNORECASE)

        if matches:
            entities[entity_type] = list(set(matches))

    return entities


def main():
    print("\nSUPPORT TICKET NAMED ENTITY RECOGNITION")
    print("=" * 55)

    df = pd.read_csv(DATA_FILE)

    if "ticket_text" not in df.columns:
        raise ValueError("ticket_text column is missing.")

    df["extracted_entities"] = df["ticket_text"].apply(
        lambda text: json.dumps(extract_entities(text))
    )

    output_file = OUTPUT_DIR / "ticket_ner_results.csv"

    df.to_csv(output_file, index=False)

    entity_counts = {}

    for entities_json in df["extracted_entities"]:
        entities = json.loads(entities_json)

        for entity_type, values in entities.items():
            entity_counts[entity_type] = (
                entity_counts.get(entity_type, 0) + len(values)
            )

    print("Tickets processed:", len(df))
    print("\nExtracted entity counts:")

    if entity_counts:
        for entity_type, count in entity_counts.items():
            print(f"{entity_type}: {count}")
    else:
        print("No matching entities found in the ticket text.")

    print("\nSaved results:", output_file)
    print("\nNER extraction completed successfully.")


if __name__ == "__main__":
    main()
