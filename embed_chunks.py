from pathlib import Path
from foundry_local_sdk import Configuration, FoundryLocalManager

def main():
    config = Configuration(app_name="local_rag_assistant")
    FoundryLocalManager.initialize(config)

    manager = FoundryLocalManager.instance
    model = manager.catalog.get_model("qwen3-embedding-0.6b")

    print("Downloading embedding model if needed...")
    model.download()

    print("Loading embedding model...")
    model.load()

    client = model.get_embedding_client()

    file_path = Path("documents/about_foundry.txt")
    content = file_path.read_text()

    chunks = content.split("\n\n")

    print("\nGenerating embeddings...\n")

    for index, chunk in enumerate(chunks, start=1):
        response = client.generate_embedding(chunk)
        embedding = response.data[0].embedding

        print(f"Chunk {index}:")
        print(chunk)
        print(f"Embedding length: {len(embedding)}")
        print(f"First 5 numbers: {embedding[:5]}")
        print("---")

    model.unload()

if __name__ == "__main__":
    main()