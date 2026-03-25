from datasets import load_dataset
from pathlib import Path
import orjson

def main():
    val_ds = load_dataset("hfl/cmrc2018", split="validation")

    out_dir = Path("../data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "eval_questions.jsonl"

    count = 0
    with open(out_path, "wb") as f:
        for row in val_ds:
            record = {
                "id": row["id"],
                "question": row["question"],
                "answers": row["answers"]["text"]
            }
            f.write(orjson.dumps(record))
            f.write(b"\n")
            count += 1

    print(f"导出问题数: {count}")
    print(f"输出文件: {out_path}")

if __name__ == "__main__":
    main()