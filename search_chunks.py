import sqlite3
import json
import math
from foundry_local_sdk import Configuration, FoundryLocalManager


def cosine_similarity(vec1, vec2):
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    return dot / (norm1 * norm2)


def main():
    config = Configuration(app_name="local_rag_assistant")
    FoundryLocalManager.initialize(config)

    manager = FoundryLocalManager.instance
    model = manager.catalog.get_model("qwen3-embedding-0.6b")

    print("Loading embedding model...")
    model.download()
    model.load()

    client = model.get_embedding_client()

    question = input("Ask a question: ")

    response = client.generate_embedding(question)
    question_embedding = response.data[0].embedding

    db = sqlite3.connect("rag.db")
    cursor = db.cursor()

    cursor.execute("SELECT source, chunk_text, embedding FROM chunks")
    rows = cursor.fetchall()

    best_chunk = None
    best_score = -1

    for source, chunk_text, embedding_json in rows:
        embedding = json.loads(embedding_json)

        score = cosine_similarity(question_embedding, embedding)

        if score > best_score:
            best_score = score
            best_chunk = (source, chunk_text)

    db.close()
    model.unload()

    print("\nMost relevant chunk:")
    print("-------------------")
    print(f"Source: {best_chunk[0]}")
    print(best_chunk[1])
    print(f"\nSimilarity score: {best_score:.4f}")


if __name__ == "__main__":
    main()