import orjson
from pathlib import Path
from statistics import mean
from tqdm import tqdm

from app.services.retrieve_dense import DenseRetriever

def load_eval_dataset(path: str):
    with open(path, "rb") as f:
        for line in f:
            yield orjson.loads(line)

def hit_at_k(retrieved_doc_ids, gold_doc_id, k):
    return 1.0 if gold_doc_id in retrieved_doc_ids[:k] else 0.0

def main():
    retriever = DenseRetriever()
    eval_path = Path("../data/processed/eval_dataset.jsonl")

    recall1_scores = []
    recall3_scores = []
    recall5_scores = []

    bad_cases = []

    for sample in tqdm(load_eval_dataset(eval_path), desc="retrieval eval"):
        question = sample["question"]
        gold_doc_id = sample["gold_doc_id"]

        results = retriever.retrieve(question, top_k=5)
        retrieved_doc_ids = [r["doc_id"] for r in results]

        r1 = hit_at_k(retrieved_doc_ids, gold_doc_id, 1)
        r3 = hit_at_k(retrieved_doc_ids, gold_doc_id, 3)
        r5 = hit_at_k(retrieved_doc_ids, gold_doc_id, 5)

        recall1_scores.append(r1)
        recall3_scores.append(r3)
        recall5_scores.append(r5)

        if r5 == 0:
            bad_cases.append({
                "question": question,
                "gold_doc_id": gold_doc_id,
                "retrieved_doc_ids": retrieved_doc_ids
            })

    print("\n===== Retrieval Evaluation =====")
    print(f"Recall@1: {mean(recall1_scores):.4f}")
    print(f"Recall@3: {mean(recall3_scores):.4f}")
    print(f"Recall@5: {mean(recall5_scores):.4f}")

    print(f"\nTop 5 未召回样本数: {len(bad_cases)}")
    if bad_cases:
        print("\n示例 bad case:")
        for x in bad_cases[:5]:
            print(x)
if __name__ == "__main__":
    main()