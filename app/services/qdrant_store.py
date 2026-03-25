from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

class QdrantStore:
    def __init__(self, url: str = "http://localhost:6335", collection_name: str = "cmrc_zh_chunks"):
        self.client = QdrantClient(url=url)
        self.collection_name = collection_name

    def recreate_collection(self, vector_size: int):
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )

    def upsert_points(self, points):
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, query_vector, limit=5):
        return self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit
        )

    def build_point(self, idx: int, chunk: dict, vector: list):
        return PointStruct(
            id=idx,
            vector=vector,
            payload={
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "text": chunk["text"],
                "metadata": chunk["metadata"]
            }
        )