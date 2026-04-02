# RAG Document Chatbot

A Retrieval‑Augmented Generation (RAG) chatbot that lets users upload PDF documents and ask natural‑language questions about their content. The system extracts text from PDFs, creates vector embeddings, stores them in a local Chroma vector store, and uses a Hugging Face‑hosted LLM (Llama‑3.1‑8B‑Instruct) to generate answers grounded solely in the retrieved document context. A Streamlit web interface provides an intuitive UI for file upload, processing, and conversational interaction.

---

## Table of Contents
- [Overview](#overview)
- [Tech Stack](#tech-stack)
- [Folder Structure](#folder-structure)
- [Important Files](#important-files)
- [Installation & Setup](#installation--setup)
- [Usage & Execution Flow](#usage--execution-flow)
- [Design Choices](#design-choices)
- [Summary](#summary)

---

## Overview
The repository implements a Retrieval‑Augmented Generation (RAG) chatbot that enables users to upload PDF documents and ask natural‑language questions about their content. The system extracts text from the PDFs, creates vector embeddings, stores them in a local Chroma vector store, and uses a Hugging Face‑hosted LLM (Llama‑3.1‑8B‑Instruct) to generate answers grounded solely in the retrieved document context. A Streamlit web interface provides an intuitive UI for file upload, processing, and conversational interaction.

### Demo URL : [rag-document-chatbot](https://rag-document-chatbot-26.streamlit.app/)

### Home Page :
![alt text](image.png)
---

## Tech Stack
- **Language**: Python 3.x  
- **Web Framework**: Streamlit (for the interactive UI)  
- **Document Processing**:  
  - `PyPDFLoader` (via `langchain_community`) to load PDF files  
  - `RecursiveCharacterTextSplitter` (via `langchain_text_splitters`) to chunk text  
- **Embeddings**: `HuggingFaceEmbeddings` (model `sentence-transformers/all-MiniLM-L6-v2`)  
- **Vector Store**: `Chroma` (persistent local storage)  
- **Large Language Model**: Hugging Face Inference API (`meta-llama/Llama-3.1-8B-Instruct`) accessed through `huggingface_hub.InferenceClient`  
- **Environment Management**: `python-dotenv` for loading API tokens from a `.env` file  
- **Dependencies** (as listed in `requirements.txt`):  
  ```text
  streamlit
  python-dotenv
  huggingface_hub
  langchain-community
  langchain-text-splitters
  langchain-huggingface
  langchain-chroma
  pypdf
  sentence-transformers
  torchvision
  protobuf==3.20.3
  ```

---

## Folder Structure
```
.
├── .vscode/                 # VS Code settings (non‑essential for runtime)
├── data/                    # Created at runtime to store uploaded PDF files
├── chroma_db/               # Created at runtime to persist the Chroma vector database
├── app.py                   # Main Streamlit application
├── rag_pipeline.py          # Core RAG logic
├── requirements.txt         # Python package dependencies
└── .gitignore               # Standard file to exclude unnecessary files from version control
```

---

## Important Files
- **`app.py`**: Main entry point; defines the Streamlit layout, handles file upload UI, orchestrates the processing pipeline (`save_uploaded_file → load_pdf_documents → split_documents → build_vectorstore`), manages chat state, and displays answers with source citations.  
- **`rag_pipeline.py`**: Core RAG logic:  
  - `save_uploaded_file`: writes uploaded PDFs to `data/`.  
  - `load_pdf_documents`: uses PyPDFLoader to extract text.  
  - `split_documents`: chunks text for embedding.  
  - `get_embeddings` / `build_vectorstore` / `load_vectorstore`: handle embedding model and Chroma storage.  
  - `retrieve_context`: performs similarity search (top‑k).  
  - `build_prompt`: formats retrieved chunks and user query into a prompt instructing the LLM to answer only from the provided context.  
  - `generate_answer`: calls the Hugging Face Inference API to produce the final answer.  
  - `reset_knowledge_base`: clears the `data/` and `chroma_db/` directories.  
- **`requirements.txt`**: Lists all Python packages needed to run the application.  
- **`.gitignore`**: Standard file to exclude unnecessary files from version control (not fetched but present).

---

## Installation & Setup
1. **Clone the repository**  
   ```bash
   git clone https://github.com/akshay-s-gite/RAG-Document-Chatbot.git
   cd RAG-Document-Chatbot
   ```
2. **(Optional) Create and activate a virtual environment**  
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```
3. **Install dependencies**  
   ```bash
   pip install -r requirements.txt
   ```
4. **Create a `.env` file** in the project root with your Hugging Face API token:  
   ```dotenv
   HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
   ```
5. **Launch the Streamlit app**  
   ```bash
   streamlit run app.py
   ```
6. In the browser UI, upload PDF files via the sidebar, click **Process Docs**, then start asking questions in the chat box.

---

## Usage & Execution Flow
### Application Start
User runs `streamlit run app.py`. Streamlit loads the UI defined in `app.py`.

### File Upload & Processing (Sidebar)
1. User selects one or more PDF files and clicks **Process Docs**.  
2. For each file, `save_uploaded_file` writes it to `data/`.  
3. `load_pdf_documents` reads each PDF via PyPDFLoader, returning a list of Document objects.  
4. `split_documents` splits the documents into chunks (1000 characters, 200‑character overlap).  
5. `build_vectorstore` computes embeddings using the MiniLM model and stores the chunks in Chroma (`chroma_db/`).  
6. Session state variables are updated: `documents_ready = True`, `processed_files` list populated.

### Chat Interaction
1. User types a question in the chat input box.  
2. If `documents_ready` is false and no existing `chroma_db/` is found, the app prompts the user to process documents first.  
3. Otherwise, `retrieve_context` queries Chroma for the top‑k (user‑configurable via slider) most relevant chunks.  
4. `build_prompt` creates a prompt that includes the retrieved context and the user question, instructing the LLM to answer only from the context and to cite sources.  
5. `generate_answer` sends the prompt to the Hugging Face Inference API (Llama‑3.1‑8B‑Instruct) and receives the generated answer.  
6. The answer and source snippets (file name, page number, truncated content) are displayed in the chat window; the exchange is stored in `st.session_state.messages` for history rendering.

### Reset Functionality
Clicking **Reset DB** calls `reset_knowledge_base`, which deletes the `data/` and `chroma_db/` directories and clears all session state, allowing a fresh start.

---

## Design Choices
- **Separation of Concerns**: UI logic resides in `app.py` while all RAG‑specific functionality is encapsulated in `rag_pipeline.py`, making the codebase easier to maintain and test.  
- **Persistent Vector Store**: Using Chroma with a local `chroma_db/` directory avoids recomputing embeddings on every session, improving responsiveness after initial processing.  
- **Context‑Grounded Generation**: The prompt explicitly instructs the LLM to answer only from the provided context and to state when the answer is not present, reducing hallucination.  
- **Source Transparency**: Each answer includes expandable source snippets showing the originating file and page number, allowing users to verify the model’s claims.  
- **Configurable Retrieval**: A slider in the sidebar lets users adjust the Top‑K value (default 4), balancing between relevance and context size.  
- **Robust State Management**: Streamlit’s `session_state` tracks chat history, processing flags, and uploaded file names, ensuring a smooth user experience without external dependencies.  
- **Error Handling**: Try‑except blocks around file processing and API calls catch exceptions and display user‑friendly error messages in the UI.  
- **Environment‑Driven Configuration**: The Hugging Face API token and model identifiers are externalized (via `.env` and constants), enabling easy swapping of models or deployment settings without code changes.  
- **Minimal Dependencies**: The `requirements.txt` includes only essential libraries, keeping the lightweight footprint suitable for local deployment or containerization.

---

## Summary
The repository provides a complete, ready‑to‑run RAG chatbot for PDF documents, leveraging modern open‑source libraries and a clean separation of concerns. It is designed for ease of use (Streamlit UI) while offering configurable retrieval and transparent source attribution. Users can quickly set up a private, document‑aware question‑answering system without relying on external APIs for the vector store or LLM hosting (beyond the Hugging Face inference endpoint).