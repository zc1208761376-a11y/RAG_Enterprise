from datasets import load_dataset
import json
from pathlib import Path

def main():
    train_ds = load_dataset("hfl/cmrc2018", split="train")
    val_ds = load_dataset("hfl/cmrc2018", split="validation")

    print("train 数量:", len(train_ds))
    print("validation 数量:", len(val_ds))
    print("字段:", train_ds.column_names)

    sample = train_ds[0]
    print("\n第一条样本:")
    print(json.dumps(sample, ensure_ascii=False, indent=2)[:4000])

    Path("../data/raw").mkdir(parents=True, exist_ok=True)
    with open("../data/raw/cmrc_sample.json", "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()