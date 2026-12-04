
import csv
import json
from pathlib import Path

import pdfplumber
from docx import Document


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = PROJECT_ROOT / "documents"
OUTPUT_FILE = PROJECT_ROOT / "artifacts" / "rag" / "chunks.jsonl"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def extract_pdf(path):
    records = []

    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                records.append({
                    "text": text,
                    "page": page_number
                })

    return records


def extract_docx(path):
    doc = Document(path)
    text = "\n".join(
        paragraph.text for paragraph in doc.paragraphs
        if paragraph.text.strip()
    )

    for table in doc.tables:
        for row in table.rows:
            text += "\n" + " | ".join(cell.text for cell in row.cells)

    return [{"text": text, "page": None}]


def extract_txt(path):
    return [{
        "text": path.read_text(encoding="utf-8", errors="ignore"),
        "page": None
    }]


def extract_csv(path):
    records = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row_number, row in enumerate(reader, start=1):
            content = " | ".join(
                f"{key}: {value}" for key, value in row.items()
                if value is not None
            )

            if content.strip():
                records.append({
                    "text": content,
                    "page": None,
                    "row": row_number
                })

    return records


def extract_document(path):
    extension = path.suffix.lower()

    if extension == ".pdf":
        return extract_pdf(path)
    if extension == ".docx":
        return extract_docx(path)
    if extension == ".txt":
        return extract_txt(path)
    if extension == ".csv":
        return extract_csv(path)

    return []


def chunk_text(text):
    text = " ".join(text.split())
    chunks = []

    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def ingest_documents():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    document_count = 0
    supported_extensions = {".pdf", ".docx", ".txt", ".csv"}

    for path in DOCUMENTS_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in supported_extensions:
            continue

        category = path.parent.name
        records = extract_document(path)

        for record in records:
            chunks = chunk_text(record["text"])

            for index, chunk in enumerate(chunks):
                all_chunks.append({
                    "chunk_id": f"{path.stem}_{len(all_chunks) + 1}",
                    "text": chunk,
                    "source": path.name,
                    "category": category,
                    "file_type": path.suffix.lower(),
                    "page": record.get("page"),
                    "row": record.get("row"),
                    "chunk_index": index
                })

        if records:
            document_count += 1

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print("\nRAG DOCUMENT INGESTION")
    print("=" * 45)
    print(f"Documents processed: {document_count}")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    ingest_documents()
