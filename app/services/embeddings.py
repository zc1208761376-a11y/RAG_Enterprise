from sentence_transformers import SentenceTransformer
from typing import List
import torch

class EmbeddingService:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"EmbeddingService 使用设备: {device}")
        self.model = SentenceTransformer(model_name, device=device)

    def embed_passages(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> List[float]:
        instruction = "为这个句子生成表示以用于检索相关文章："
        text = instruction + query
        vector = self.model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]
        return vector.tolist()