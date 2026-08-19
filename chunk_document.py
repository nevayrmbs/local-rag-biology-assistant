from pathlib import Path

file_path = Path("documents/about_foundry.txt")

with open(file_path, "r") as file:
    content = file.read()

chunks = content.split("\n\n")

print("Chunks found:\n")

for index, chunk in enumerate(chunks, start=1):
    print(f"Chunk {index}:")
    print(chunk)
    print("---")
