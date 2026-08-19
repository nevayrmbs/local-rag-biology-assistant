from pathlib import Path

file_path = Path("documents/about_foundry.txt")

with open(file_path, "r") as file:
    content = file.read()

print("Reading document...\n")
print(content)