import sqlite3
import json
import math
import streamlit as st
from foundry_local_sdk import Configuration, FoundryLocalManager


def cosine_similarity(vec1, vec2):
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))

    if norm1 == 0 or norm2 == 0:
        return 0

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


@st.cache_resource
def load_models():
    config = Configuration(app_name="local_rag_assistant_gui")
    FoundryLocalManager.initialize(config)

    manager = FoundryLocalManager.instance

    embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    chat_model = manager.catalog.get_model("qwen2.5-0.5b")

    embedding_model.download()
    embedding_model.load()

    chat_model.download()
    chat_model.load()

    embedding_client = embedding_model.get_embedding_client()
    chat_client = chat_model.get_chat_client()

    return embedding_client, chat_client


def generate_answer(question, context, chat_client):
    messages = [
        {
            "role": "system",
            "content": "You are a biology study assistant. Use only the provided context. Write a clear answer in 2 to 3 simple sentences. Do not use bullet points, headings, examples, or extra details. Do not add outside information. If the context does not contain the answer, say: I do not know based on the provided documents."
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer directly and briefly using only the context."
        }
    ]

    answer = ""

    for chunk in chat_client.complete_streaming_chat(messages):
        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content
        if content:
            answer += content

    return answer


st.title("Local RAG Biology Assistant")
st.write("Ask questions based on the PDFs in your `documents` folder.")

question = st.text_input("Ask a question:")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        with st.spinner("Loading models and searching documents..."):
            embedding_client, chat_client = load_models()

            top_chunks = get_top_chunks(question, embedding_client, top_k=3)
            best_score = top_chunks[0][0]

            context_parts = []
            for index, (score, source, chunk_text) in enumerate(top_chunks, start=1):
                context_parts.append(
                    f"Source {index}: {source}\n"
                    f"Similarity: {score:.4f}\n"
                    f"Text:\n{chunk_text}"
                )

            context = "\n\n---\n\n".join(context_parts)

            if best_score < 0.35:
                answer = "I do not know based on the provided documents."
            else:
                answer = generate_answer(question, context, chat_client)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved Sources")
        for index, (score, source, chunk_text) in enumerate(top_chunks, start=1):
            with st.expander(f"{index}. {source} | similarity: {score:.4f}"):
                st.write(chunk_text)
