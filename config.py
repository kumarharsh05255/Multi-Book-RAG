
import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from the .env file.
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Groq LLM configuration.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")

# Embedding model.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ChromaDB configuration.
PERSIST_DIR = str(BASE_DIR / "chroma_store")
COLLECTION_NAME = "books"

# Document chunking configuration.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval configuration.
TOP_K = 5

# LLM generation configuration.
MAX_ANSWER_TOKENS = 500
TEMPERATURE = 0.2

# API configuration.
BACKEND_URL = "http://127.0.0.1:8000"
