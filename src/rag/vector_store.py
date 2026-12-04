import json
from pathlib import Path


from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = PROJECT_ROOT / "artifacts"/"rag"/"chunks.jsonl"
VECTOR_DB_PATH = PROJECT_ROOT / "artifacts" / "rag" / "qdrant_db"

COLLECTION_NAME = "enterprise_documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32
VECTOR_SIZE = 384


def load_chunks():
    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def create_vector_store():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_FILE}"
        )

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No document chunks found.")

    print(f"Loaded {len(chunks)} chunks.")

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Generating embeddings...")

    client = QdrantClient(path=str(VECTOR_DB_PATH))

    # Recreate the collection to avoid duplicate records on reruns.
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        texts = [item["text"] for item in batch]

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True
        )

        points = []

        for index, (chunk, embedding) in enumerate(
            zip(batch, embeddings)
        ):
            point_id = start + index + 1

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding.tolist(),
                    payload=chunk
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )

        print(
            f"Stored {min(start + len(batch), len(chunks))}"
            f" / {len(chunks)} chunks"
        )

    info = client.get_collection(COLLECTION_NAME)

    print("\nVECTOR DATABASE SUMMARY")
    print("=" * 45)
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Vector dimensions: {VECTOR_SIZE}")
    print(f"Stored vectors: {info.points_count}")
    print(f"Database location: {VECTOR_DB_PATH}")

    client.close()


if __name__ == "__main__":
    create_vector_store()
