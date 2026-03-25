import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class RerankerService:
    def __init__(self, model_name: str = "BAAI/bge-reranker-large"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"RerankerService 使用设备: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def score_pairs(self, query: str, passages: list[str], max_length: int = 512) -> list[float]:
        """
        输入一个 query 和多个 passage，返回每个 (query, passage) 的 rerank 分数。
        """
        if not passages:
            return []

        pairs = [[query, p] for p in passages]

        with torch.inference_mode():
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            logits = self.model(**inputs, return_dict=True).logits.view(-1).float()

        return logits.detach().cpu().tolist()

    def rerank(self, query: str, candidates: list[dict], top_n: int | None = None) -> list[dict]:
        """
        对 DenseRetriever 返回的候选做重排。
        candidates 每项至少包含:
            - text
            - score（dense retrieval score）
        """
        if not candidates:
            return []

        passages = [c["text"] for c in candidates]
        rerank_scores = self.score_pairs(query, passages)

        reranked = []
        for c, rs in zip(candidates, rerank_scores):
            item = dict(c)
            item["rerank_score"] = float(rs)
            reranked.append(item)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)

        if top_n is not None:
            reranked = reranked[:top_n]

        return reranked