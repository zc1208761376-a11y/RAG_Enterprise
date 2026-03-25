from datasets import load_dataset
from pathlib import Path
import hashlib
import orjson

def make_doc_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def main():
    val_ds = load_dataset("hfl/cmrc2018", split="validation")

    out_dir = Path("../data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "eval_dataset.jsonl"

    count = 0
    with open(out_path, "wb") as f:
        for row in val_ds:
            context = row["context"].strip()
            doc_hash = make_doc_id(context)
            gold_doc_id = f"CMRC_DOC_{doc_hash}"

            record = {
                "id": row["id"],
                "question": row["question"],
                "gold_doc_id": gold_doc_id,
                "gold_answers": row["answers"]["text"],
                "context": context
            }

            f.write(orjson.dumps(record))
            f.write(b"\n")
            count += 1

    print(f"评估样本数: {count}")
    print(f"输出文件: {out_path}")

if __name__ == "__main__":
    main()