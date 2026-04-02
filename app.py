import os
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    save_uploaded_file,
    load_pdf_documents,
    split_documents,
    build_vectorstore,
    generate_answer,
    reset_knowledge_base,
)

load_dotenv()

st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG Document Chatbot")
st.caption("Upload PDF files and chat with them using Chroma + Hugging Face")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents_ready" not in st.session_state:
    st.session_state.documents_ready = False

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


def display_chat_history():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and "sources" in message:
                with st.expander("View source snippets"):
                    for i, source in enumerate(message["sources"], start=1):
                        st.markdown(
                            f"**Source {i}**  \n"
                            f"**File:** `{source['source']}`  \n"
                            f"**Page:** `{source['page']}`"
                        )
                        st.write(source["content"][:700] + "...")


with st.sidebar:
    st.header("Upload & Settings")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload one or more PDF documents."
    )

    col1, col2 = st.columns(2)

    with col1:
        process_clicked = st.button("Process Docs", use_container_width=True)

    with col2:
        reset_clicked = st.button("Reset DB", use_container_width=True)

    st.markdown("---")

    top_k = st.slider(
        "Retrieved chunks (Top-K)",
        min_value=2,
        max_value=8,
        value=4,
        step=1
    )

    st.markdown("---")

    if st.session_state.processed_files:
        st.subheader("Processed files")
        for file_name in st.session_state.processed_files:
            st.markdown(f"- {file_name}")

    if reset_clicked:
        reset_knowledge_base()
        st.session_state.messages = []
        st.session_state.documents_ready = False
        st.session_state.processed_files = []
        st.success("Knowledge base reset successfully.")

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF file.")
        else:
            try:
                with st.spinner("Saving uploaded files..."):
                    file_paths = [save_uploaded_file(file) for file in uploaded_files]

                with st.spinner("Loading PDF documents..."):
                    documents = load_pdf_documents(file_paths)

                with st.spinner("Splitting documents into chunks..."):
                    chunks = split_documents(documents)

                with st.spinner("Creating embeddings and storing in Chroma..."):
                    build_vectorstore(chunks)

                st.session_state.documents_ready = True
                st.session_state.processed_files = [file.name for file in uploaded_files]
                st.success("Documents processed successfully. You can now ask questions.")

            except Exception as e:
                st.error(f"Error while processing documents: {e}")


# st.subheader("Chat with your documents")

if not st.session_state.documents_ready:
    st.info("Upload and process PDF documents from the sidebar to start chatting.")


display_chat_history()

user_query = st.chat_input("Ask a question from your uploaded documents...")

if user_query:
    with st.chat_message("user"):
        st.markdown(user_query)

    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    if not st.session_state.documents_ready and not os.path.exists("chroma_db"):
        assistant_reply = "Please upload and process documents first."
        with st.chat_message("assistant"):
            st.markdown(assistant_reply)

        st.session_state.messages.append({
            "role": "assistant",
            "content": assistant_reply,
            "sources": []
        })
    else:
        try:
            with st.chat_message("assistant"):
                with st.spinner("Retrieving relevant context and generating answer..."):
                    result = generate_answer(user_query, k=top_k)

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    if sources:
                        with st.expander("View source snippets"):
                            for i, source in enumerate(sources, start=1):
                                st.markdown(
                                    f"**Source {i}**  \n"
                                    f"**File:** `{source['source']}`  \n"
                                    f"**Page:** `{source['page']}`"
                                )
                                st.write(source["content"][:700] + "...")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as e:
            error_message = f"Error while generating answer: {e}"
            with st.chat_message("assistant"):
                st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "sources": []
            })