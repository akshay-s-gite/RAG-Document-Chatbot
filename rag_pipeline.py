import os
import shutil
from typing import List, Dict, Any

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_docs"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HF_CHAT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def ensure_directories() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)


def save_uploaded_file(uploaded_file) -> str:
    ensure_directories()
    file_path = os.path.join(DATA_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def load_pdf_documents(file_paths: List[str]):
    documents = []
    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        documents.extend(docs)
    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    return chunks


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def build_vectorstore(chunks):
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )
    return vectorstore


def load_vectorstore():
    embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )


def retrieve_context(query: str, k: int = 4) -> List[Dict[str, Any]]:
    vectorstore = load_vectorstore()
    docs = vectorstore.similarity_search(query, k=k)

    results = []
    for doc in docs:
        results.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "N/A"),
            "metadata": doc.metadata
        })
    return results


def build_prompt(query: str, contexts: List[Dict[str, Any]]) -> str:
    if not contexts:
        context_text = "No relevant context found."
    else:
        context_blocks = []
        for i, ctx in enumerate(contexts, start=1):
            block = (
                f"[Source {i}]\n"
                f"File: {ctx['source']}\n"
                f"Page: {ctx['page']}\n"
                f"Content: {ctx['content']}\n"
            )
            context_blocks.append(block)
        context_text = "\n\n".join(context_blocks)

    prompt = f"""
You are a helpful document assistant.

Answer the user's question only from the provided context.
If the answer is not in the context, say clearly:
"I could not find the answer in the uploaded documents."

Be concise but helpful.
When relevant, mention which source/page supports the answer.

Context:
{context_text}

Question:
{query}

Answer:
""".strip()

    return prompt


def get_hf_client():
    api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not api_token:
        raise ValueError("HUGGINGFACEHUB_API_TOKEN is missing in .env file.")
    return InferenceClient(token=api_token)


def generate_answer(query: str, k: int = 4) -> Dict[str, Any]:
    contexts = retrieve_context(query, k=k)
    prompt = build_prompt(query, contexts)

    client = get_hf_client()

    response = client.chat_completion(
        model=HF_CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You answer questions from retrieved document context only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=512,
        temperature=0.2,
    )

    answer = response.choices[0].message.content

    return {
        "answer": answer,
        "sources": contexts
    }


def reset_knowledge_base():
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)