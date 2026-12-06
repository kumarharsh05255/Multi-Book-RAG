
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Groq configuration.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

# Embedding model.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ChromaDB configuration.
PERSIST_DIR = str(BASE_DIR / "chroma_store")
COLLECTION_NAME = "books_langchain"

# Document chunking.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval.
TOP_K = 5

# LLM generation.
MAX_ANSWER_TOKENS = 1000
TEMPERATURE = 0.2

# Backend.
BACKEND_URL = "http://127.0.0.1:8000"
