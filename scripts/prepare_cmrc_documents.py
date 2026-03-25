from datasets import load_dataset
from pathlib import Path
import hashlib
import orjson

def make_doc_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def main():
    train_ds = load_dataset("hfl/cmrc2018", split="train")
    val_ds = load_dataset("hfl/cmrc2018", split="validation")

    out_dir = Path("../data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    seen = set()
    docs = []

    for split_name, ds in [("train", train_ds), ("validation", val_ds)]:
        for row in ds:
            context = row["context"].strip()
            if not context:
                continue

            doc_id = make_doc_id(context)
            if doc_id in seen:
                continue
            seen.add(doc_id)

            doc = {
                "doc_id": f"CMRC_DOC_{doc_id}",
                "title": f"CMRC文档_{doc_id[:8]}",
                "text": context,
                "metadata": {
                    "source": "cmrc2018",
                    "split": split_name
                }
            }
            docs.append(doc)

    out_path = out_dir / "normalized_documents.jsonl"
    with open(out_path, "wb") as f:
        for doc in docs:
            f.write(orjson.dumps(doc))
            f.write(b"\n")

    print(f"文档总数: {len(docs)}")
    print(f"输出文件: {out_path}")

if __name__ == "__main__":
    main()