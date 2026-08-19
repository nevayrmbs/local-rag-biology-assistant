from pathlib import Path
import sqlite3
import json
from pypdf import PdfReader
from foundry_local_sdk import Configuration, FoundryLocalManager


def read_txt(file_path):
    return file_path.read_text(encoding="utf-8")


def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def split_into_chunks(text):
    chunks = text.split("\n\n")

    clean_chunks = []
    for chunk in chunks:
        chunk = chunk.strip()
        if chunk:
            clean_chunks.append(chunk)

    return clean_chunks


def main():
    config = Configuration(app_name="local_rag_assistant")
    FoundryLocalManager.initialize(config)

    manager = FoundryLocalManager.instance
    model = manager.catalog.get_model("qwen3-embedding-0.6b")

    print("Loading embedding model...")
    model.download()
    model.load()

    client = model.get_embedding_client()

    db = sqlite3.connect("rag.db")
    cursor = db.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            chunk_text TEXT,
            embedding TEXT
        )
    """)

    # Clear old data so we do not create duplicates
    cursor.execute("DELETE FROM chunks")

    documents_folder = Path("documents")

    for file_path in documents_folder.iterdir():
        if file_path.suffix.lower() == ".txt":
            print(f"Reading TXT file: {file_path.name}")
            text = read_txt(file_path)

        elif file_path.suffix.lower() == ".pdf":
            print(f"Reading PDF file: {file_path.name}")
            text = read_pdf(file_path)

        else:
            print(f"Skipping unsupported file: {file_path.name}")
            continue

        chunks = split_into_chunks(text)

        print(f"Found {len(chunks)} chunks in {file_path.name}")

        for chunk in chunks:
            response = client.generate_embedding(chunk)
            embedding = response.data[0].embedding

            cursor.execute(
                "INSERT INTO chunks (source, chunk_text, embedding) VALUES (?, ?, ?)",
                (file_path.name, chunk, json.dumps(embedding))
            )

    db.commit()
    db.close()
    model.unload()

    print("Saved all TXT and PDF chunks to rag.db")


if __name__ == "__main__":
    main()
