import sqlite3
import json
import math
from foundry_local_sdk import Configuration, FoundryLocalManager


def cosine_similarity(vec1, vec2):
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    return dot / (norm1 * norm2)


def get_top_chunks(question, embedding_client, top_k=3):
    response = embedding_client.generate_embedding(question)
    question_embedding = response.data[0].embedding

    db = sqlite3.connect("rag.db")
    cursor = db.cursor()
    cursor.execute("SELECT source, chunk_text, embedding FROM chunks")
    rows = cursor.fetchall()
    db.close()

    scored_chunks = []

    for source, chunk_text, embedding_json in rows:
        embedding = json.loads(embedding_json)
        score = cosine_similarity(question_embedding, embedding)
        scored_chunks.append((score, source, chunk_text))

    scored_chunks.sort(reverse=True, key=lambda item: item[0])
    return scored_chunks[:top_k]


def main():
    config = Configuration(app_name="local_rag_assistant")
    FoundryLocalManager.initialize(config)

    manager = FoundryLocalManager.instance

    embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    chat_model = manager.catalog.get_model("qwen2.5-0.5b")

    print("Loading models...")
    embedding_model.download()
    embedding_model.load()
    chat_model.download()
    chat_model.load()

    embedding_client = embedding_model.get_embedding_client()
    chat_client = chat_model.get_chat_client()

    question = input("Ask a question: ")

    top_chunks = get_top_chunks(question, embedding_client, top_k=3)

    context_parts = []
    for index, (score, source, chunk_text) in enumerate(top_chunks, start=1):
        context_parts.append(
            f"Source {index}: {source}\n"
            f"Similarity: {score:.4f}\n"
            f"Text:\n{chunk_text}"
        )

    context = "\n\n---\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": "You are a biology study assistant. Answer using only the provided context. Do not add outside information. Do not invent extra causes. If the answer is not clearly supported by the context, say: I do not know based on the provided documents. Keep the answer short and cite the source number."
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{question}"
        }
    ]

    print("\nAnswer:")
    for chunk in chat_client.complete_streaming_chat(messages):
        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)

    print("\n\nRetrieved sources:")
    for index, (score, source, chunk_text) in enumerate(top_chunks, start=1):
        print(f"{index}. {source} | similarity: {score:.4f}")

    embedding_model.unload()
    chat_model.unload()


if __name__ == "__main__":
    main()