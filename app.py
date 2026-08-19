from foundry_local_sdk import Configuration, FoundryLocalManager

def main():
    config = Configuration(app_name="local_rag_assistant")
    FoundryLocalManager.initialize(config)

    manager = FoundryLocalManager.instance
    model = manager.catalog.get_model("qwen2.5-0.5b")

    print("Downloading model if needed...")
    model.download()

    print("Loading model...")
    model.load()

    client = model.get_chat_client()

    messages = [
        {"role": "user", "content": "Say hello in one short sentence."}
    ]

    print("Assistant:")
    for chunk in client.complete_streaming_chat(messages):
        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)

    print("\nDone.")
    model.unload()

if __name__ == "__main__":
    main()