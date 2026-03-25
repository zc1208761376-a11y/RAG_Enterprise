from __future__ import annotations

import argparse
from pathlib import Path

import orjson
from app.services.chunker import build_chunks_for_doc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="为 normalized_documents.jsonl 构建 chunks")
    parser.add_argument(
        "--input",
        type=str,
        default="../data/processed/normalized_documents.jsonl",
        help="输入 normalized_documents.jsonl 路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="../data/processed/chunks.jsonl",
        help="输出 chunks.jsonl 路径",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="sentence",
        choices=["sentence", "recursive"],
        help="切分策略：sentence=句子感知；recursive=递归分隔符",
    )
    parser.add_argument("--chunk-size", type=int, default=800, help="目标 chunk 长度")
    parser.add_argument("--overlap", type=int, default=150, help="chunk overlap 长度")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_docs = 0
    total_chunks = 0
    sample_counts = []

    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        for line in fin:
            if not line.strip():
                continue
            doc = orjson.loads(line)
            chunks = build_chunks_for_doc(
                doc,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                strategy=args.strategy,
            )
            total_docs += 1
            total_chunks += len(chunks)
            if len(sample_counts) < 20:
                sample_counts.append(len(chunks))

            for chunk in chunks:
                fout.write(orjson.dumps(chunk))
                fout.write(b"\n")

    avg_chunks = (total_chunks / total_docs) if total_docs else 0.0
    print("切分策略:", args.strategy)
    print("chunk_size:", args.chunk_size)
    print("overlap:", args.overlap)
    print("文档数:", total_docs)
    print("chunk数:", total_chunks)
    print("平均每篇chunk数:", round(avg_chunks, 3))
    print("前20篇chunk数样本:", sample_counts)
    print("输出:", out_path)


if __name__ == "__main__":
    main()
