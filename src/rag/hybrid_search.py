
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = PROJECT_ROOT / "artifacts" / "rag" / "chunks.jsonl"
VECTOR_DB_PATH = PROJECT_ROOT / "artifacts" / "rag" / "qdrant_db"

COLLECTION_NAME = "enterprise_documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RRF_K = 60


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


class HybridSearch:

    def __init__(self):
        with CHUNKS_FILE.open("r", encoding="utf-8") as file:
            self.chunks = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        if not self.chunks:
            raise ValueError("No document chunks available.")

        self.model = SentenceTransformer(MODEL_NAME)

        self.client = QdrantClient(
            path=str(VECTOR_DB_PATH)
        )

        self.bm25 = BM25Okapi([
            tokenize(chunk["text"])
            for chunk in self.chunks
        ])

    def semantic_search(self, query, top_k=10):
        query_vector = self.model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True
        ).points

        return [
            {
                "chunk_id": str(result.payload["chunk_id"]),
                "text": result.payload["text"],
                "source": result.payload["source"],
                "category": result.payload["category"],
                "page": result.payload.get("page"),
                "score": float(result.score)
            }
            for result in results
        ]

    def keyword_search(self, query, top_k=10):
        scores = self.bm25.get_scores(tokenize(query))

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:
            if scores[index] <= 0:
                continue

            chunk = self.chunks[index]

            results.append({
                "chunk_id": str(chunk["chunk_id"]),
                "text": chunk["text"],
                "source": chunk["source"],
                "category": chunk["category"],
                "page": chunk.get("page"),
                "score": float(scores[index])
            })

        return results

    def search(self, query, top_k=5):
        semantic_results = self.semantic_search(
            query,
            top_k=10
        )

        keyword_results = self.keyword_search(
            query,
            top_k=10
        )

        fused_scores = {}
        result_lookup = {}

        for ranked_results in (
            semantic_results,
            keyword_results
        ):
            for rank, result in enumerate(
                ranked_results,
                start=1
            ):
                chunk_id = result["chunk_id"]

                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0)
                    + 1 / (RRF_K + rank)
                )

                result_lookup[chunk_id] = result

        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        final_results = []

        for chunk_id in ranked_ids[:top_k]:
            result = result_lookup[chunk_id].copy()
            result["rrf_score"] = fused_scores[chunk_id]
            final_results.append(result)

        return final_results


def main():
    search_engine = HybridSearch()

    query = "What is the employee leave policy?"

    print("\nENTERPRISE HYBRID SEARCH")
    print("=" * 55)
    print(f"Query: {query}\n")

    results = search_engine.search(query, top_k=5)

    if not results:
        print("No matching documents found.")
        return

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("-" * 45)
        print(f"Source: {result['source']}")
        print(f"Category: {result['category']}")
        print(f"Page: {result['page']}")
        print(f"RRF score: {result['rrf_score']:.6f}")
        print(f"Content: {result['text'][:500]}")

    search_engine.client.close()


if __name__ == "__main__":
    main()
