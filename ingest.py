
import os
import tempfile

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    EMBEDDING_MODEL_NAME,
    PERSIST_DIR,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# Initialize embeddings and the persistent vector store once.
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME
)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)


def ingest_book(filename: str, pdf_bytes: bytes) -> int:
    """Load, split, embed, and store a PDF book."""

    temp_path = None

    try:
        # PyPDFLoader reads from a file path, so temporarily save the upload.
        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False,
        ) as temp_file:
            temp_file.write(pdf_bytes)
            temp_path = temp_file.name

        # Extract text into LangChain Document objects.
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        if not documents or not any(
            document.page_content.strip() for document in documents
        ):
            raise ValueError("The PDF contains no extractable text.")

        # Preserve the book name and page metadata during splitting.
        for document in documents:
            document.metadata["source"] = filename
            document.metadata["book_name"] = filename

        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No text chunks could be created from the PDF.")

        # Add a unique chunk index within this book.
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = index

        # Replace an existing upload with the same filename.
        delete_book(filename)

        ids = [
            f"{filename}_{index}"
            for index in range(len(chunks))
        ]

        vector_store.add_documents(
            documents=chunks,
            ids=ids,
        )

        return len(chunks)

    finally:
        # Remove the temporary PDF after processing.
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def list_books() -> list[str]:
    """Return the names of all books stored in ChromaDB."""

    results = vector_store.get(include=["metadatas"])

    books = {
        metadata["source"]
        for metadata in (results.get("metadatas") or [])
        if metadata and metadata.get("source")
    }

    return sorted(books)


def delete_book(filename: str) -> None:
    """Delete all chunks belonging to a particular book."""

    vector_store.delete(
        where={"source": filename}
    )
