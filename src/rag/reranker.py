
from sentence_transformers import CrossEncoder

from src.rag.hybrid_search import HybridSearch


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class DocumentReranker:

    def __init__(self):
        print("Loading cross-encoder model...")
        self.model = CrossEncoder(MODEL_NAME)

    def rerank(self, query, documents, top_k=5):
        if not documents:
            return []

        pairs = [
            (query, document["text"])
            for document in documents
        ]

        scores = self.model.predict(pairs)

        reranked = []

        for document, score in zip(documents, scores):
            item = document.copy()
            item["rerank_score"] = float(score)
            reranked.append(item)

        reranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked[:top_k]


def main():
    query = "What is the employee leave policy?"

    search_engine = HybridSearch()
    reranker = DocumentReranker()

    try:
        print("\nHYBRID SEARCH + CROSS-ENCODER RERANKING")
        print("=" * 55)

        candidates = search_engine.search(query, top_k=10)
        results = reranker.rerank(
            query,
            candidates,
            top_k=5
        )

        for index, result in enumerate(results, start=1):
            print(f"\nResult {index}")
            print("-" * 45)
            print(f"Source: {result['source']}")
            print(f"Category: {result['category']}")
            print(f"Rerank score: {result['rerank_score']:.4f}")
            print(f"Content: {result['text'][:400]}")

    finally:
        search_engine.client.close()


if __name__ == "__main__":
    main()
