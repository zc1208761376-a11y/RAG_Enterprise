from pathlib import Path

import orjson
from tqdm import tqdm

from app.services.embeddings import EmbeddingService
from app.services.qdrant_store import QdrantStore

BATCH_SIZE = 64
CHUNK_PATH = Path("../data/processed/chunks.jsonl")
VECTOR_OUTPUT_PATH = Path("../data/processed/chunks_with_vectors.jsonl")


def load_chunks(path: Path):
    with open(path, "rb") as f:
        for line in f:
            yield orjson.loads(line)


def batched(items, batch_size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    all_chunks = list(load_chunks(CHUNK_PATH))
    if not all_chunks:
        raise RuntimeError("No chunk data found, please run build_chunks.py first")

    embedder = EmbeddingService()
    store = QdrantStore()

    sample_vec = embedder.embed_passages([all_chunks[0]["text"]])[0]
    vector_size = len(sample_vec)
    print("Vector size:", vector_size)

    store.recreate_collection(vector_size)
    VECTOR_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    point_id = 0
    with open(VECTOR_OUTPUT_PATH, "wb") as vector_file:
        for batch in tqdm(batched(all_chunks, BATCH_SIZE), desc="Writing to Qdrant"):
            texts = [x["text"] for x in batch]
            vectors = embedder.embed_passages(texts)

            points = []
            for chunk, vec in zip(batch, vectors):
                points.append(store.build_point(point_id, chunk, vec))
                vector_record = {
                    **chunk,
                    "point_id": point_id,
                    "vector": vec,
                }
                vector_file.write(orjson.dumps(vector_record))
                vector_file.write(b"\n")
                point_id += 1

            store.upsert_points(points)

    print("Finished writing vectors, total points:", point_id)
    print("Vector output saved to:", VECTOR_OUTPUT_PATH)


if __name__ == "__main__":
    main()
