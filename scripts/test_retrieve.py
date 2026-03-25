from app.services.retrieve_dense import DenseRetriever

def main():
    retriever = DenseRetriever()
    query = "范廷颂是什么时候去世的？"
    results = retriever.retrieve(query, top_k=3)

    for i, item in enumerate(results, 1):
        print(f"\n--- Top {i} ---")
        print("score:", item["score"])
        print("title:", item["title"])
        print("text:", item["text"][:300])

if __name__ == "__main__":
    main()