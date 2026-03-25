from app.services.embeddings import EmbeddingService
from app.services.qdrant_store import QdrantStore

class DenseRetriever:
    def __init__(self):
        self.embedder = EmbeddingService()
        self.store = QdrantStore()

    def retrieve(self, query: str, top_k: int = 5):
        query_vector = self.embedder.embed_query(query)
        results = self.store.search(query_vector=query_vector, limit=top_k)

        output = []
        for r in results:
            payload = r.payload
            output.append({
                "score": r.score,
                "chunk_id": payload["chunk_id"],
                "doc_id": payload["doc_id"],
                "title": payload["title"],
                "text": payload["text"],
                "metadata": payload["metadata"]
            })
        return output