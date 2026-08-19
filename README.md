# Local RAG Biology Assistant

## Project Overview

This project is a local Retrieval-Augmented Generation (RAG) chatbot built with Microsoft Foundry Local. The assistant answers questions using PDF documents stored on the user's computer. It works by reading biology notes, splitting them into chunks, generating embeddings, storing those embeddings in a SQLite database, retrieving the most relevant chunks, and using a local language model to generate an answer.

The main goal of this project is to create an offline AI assistant that can answer questions based on a local document collection without depending on the internet.

## Technologies Used

* Python
* Microsoft Foundry Local
* Foundry Local SDK
* SQLite
* pypdf
* Streamlit
* Local language model: qwen2.5-0.5b
* Local embedding model: qwen3-embedding-0.6b

## How the Project Works

The system follows this RAG pipeline:

1. PDF files are placed inside the `documents` folder.
2. The ingestion script reads the PDFs.
3. The text is split into smaller chunks.
4. Each chunk is converted into an embedding.
5. The chunks and embeddings are stored in a SQLite database called `rag.db`.
6. When the user asks a question, the question is also converted into an embedding.
7. The system compares the question embedding with the stored document embeddings.
8. The top 3 most relevant chunks are retrieved.
9. The retrieved chunks are given to the local language model as context.
10. The model generates an answer using only the retrieved document context.

## Project Structure

```text
local-rag-assistant/
│
├── documents/
│   ├── IB Biology A1.1 Water.pdf
│   ├── water_biology_extra_notes.pdf
│   ├── a1.2.pdf
│   ├── b1.1-1.pdf
│   ├── c1.2-1.pdf
│   ├── d1.2-1.pdf
│   └── d2.2.pdf
│
├── save_to_sqlite.py
├── rag_chatbot.py
├── app_gui.py
├── rag.db
├── test_results.txt
└── README.md
```

## Installation

Install the required Python packages:

```bash
pip3 install foundry-local-sdk
pip3 install pypdf
pip3 install streamlit
```

If Streamlit has package issues, upgrade Streamlit and its server dependencies:

```bash
python3 -m pip install --upgrade streamlit
python3 -m pip install --upgrade starlette uvicorn
```

## Adding Documents

To add new PDFs, place them inside the `documents` folder.

Example:

```bash
cp ~/Downloads/example.pdf documents/
```

After adding or removing documents, rebuild the database.

## Rebuilding the Database

Run:

```bash
python3 save_to_sqlite.py
```

This script reads all supported files in the `documents` folder, extracts text, splits the text into chunks, generates embeddings, and saves the results into `rag.db`.

## Running the Terminal Chatbot

Run:

```bash
python3 rag_chatbot.py
```

Then type a question when prompted.

Example questions:

```text
What are hydrogen bonds?
Why does water have high surface tension?
What is cohesion?
What is adhesion?
Why is water important for living organisms?
```

## Running the GUI

Run:

```bash
streamlit run app_gui.py
```

This opens a web interface in the browser. The user can type a question, click the Ask button, and view the answer along with the retrieved sources.

## Example Questions

Answerable questions:

```text
What are hydrogen bonds?
Why does water have high surface tension?
What is capillary action?
Why is water a good solvent?
What is specific heat capacity?
```

Unanswerable test questions:

```text
Who won the World Cup?
What is the capital of Japan?
```

For unanswerable questions, the chatbot should say that it does not know based on the provided documents.

## Testing

The project was tested with both answerable and unanswerable questions. The test results were recorded in `test_results.txt`.

The chatbot was evaluated based on:

* Whether it retrieved relevant sources
* Whether the answer was accurate
* Whether the answer stayed within the provided document context
* Whether it refused to answer questions not supported by the documents

## Limitations

* The chatbot depends on the quality of the extracted PDF text.
* Some PDFs may not work well if they are scanned images instead of selectable text.
* The local model is small, so answers may sometimes be too short or not perfectly worded.
* The current system retrieves the top 3 chunks, which may not always include every relevant part of a document.
* The chatbot does not yet support Word documents or images inside PDFs.

## Future Improvements

Possible improvements include:

* Better chunking with overlapping text sections
* Support for Word documents
* Support for scanned PDFs using OCR
* A cleaner web interface
* Conversation history
* Source citations inside the generated answer
* More advanced evaluation with a larger test set

## Conclusion

This project demonstrates how a local AI assistant can use Retrieval-Augmented Generation to answer questions from offline documents. By combining document ingestion, embeddings, SQLite vector storage, semantic retrieval, and a local language model through Microsoft Foundry Local, the project shows how AI applications can run privately and locally on a user's computer.

