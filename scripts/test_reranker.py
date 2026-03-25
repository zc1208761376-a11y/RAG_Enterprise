from app.services.retrieve_dense import DenseRetriever
from app.services.reranker import RerankerService


def main():
    query = "锣鼓经运用的程式是什么？"

    retriever = DenseRetriever()
    reranker = RerankerService()

    dense_results = retriever.retrieve(query, top_k=5)

    print("\n===== Dense Results =====")
    for i, x in enumerate(dense_results, 1):
        print(f"\n--- Dense Top {i} ---")
        print("retrieval_score:", x["score"])
        print("title:", x["title"])
        print("text:", x["text"][:200])

    reranked = reranker.rerank(query, dense_results, top_n=5)

    print("\n===== Reranked Results =====")
    for i, x in enumerate(reranked, 1):
        print(f"\n--- Rerank Top {i} ---")
        print("retrieval_score:", x["score"])
        print("rerank_score:", x["rerank_score"])
        print("title:", x["title"])
        print("text:", x["text"][:200])


if __name__ == "__main__":
    main()