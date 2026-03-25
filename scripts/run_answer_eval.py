import orjson
import json
from pathlib import Path
from statistics import mean
from tqdm import tqdm

from app.services.answer_service import AnswerService
from app.services.eval_utils import exact_match_score, f1_score, metric_max_over_ground_truths

def load_eval_dataset(path: str):
    with open(path, "rb") as f:
        for line in f:
            yield orjson.loads(line)

def main():
    answer_service = AnswerService()
    eval_path = Path("../data/processed/eval_dataset.jsonl")

    em_scores = []
    f1_scores = []
    bad_cases = []

    for sample in tqdm(load_eval_dataset(eval_path), desc="answer eval"):
        question = sample["question"]
        gold_answers = sample["gold_answers"]

        result = answer_service.answer(question, top_k=5)
        pred_answer = result["answer"]

        em = metric_max_over_ground_truths(exact_match_score, pred_answer, gold_answers)
        f1 = metric_max_over_ground_truths(f1_score, pred_answer, gold_answers)

        em_scores.append(em)
        f1_scores.append(f1)

        if f1 < 0.5:
            bad_cases.append({
                "question": question,
                "pred_answer": pred_answer,
                "gold_answers": gold_answers,
                "citations": result["citations"][:3]
            })

    print("\n===== Answer Evaluation =====")
    print(f"Exact Match: {mean(em_scores):.4f}")
    print(f"F1: {mean(f1_scores):.4f}")

    print(f"\nF1 < 0.5 的 bad case 数量: {len(bad_cases)}")
    if bad_cases:
        print("\n示例 bad case:")
        for x in bad_cases[:5]:
            print(x)
    bad_case_path = Path("../data/processed/bad_cases_answer_eval.json")
    with open(bad_case_path, "w", encoding="utf-8") as f:
        json.dump(bad_cases, f, ensure_ascii=False, indent=2)

    print(f"\nbad cases 已保存到: {bad_case_path}")

if __name__ == "__main__":
    main()
