"""central config. import from here, never hardcode paths or model names elsewhere."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # read .env from project root

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = RAW_DIR / "pdfs"
META_DIR = RAW_DIR / "metadata"
CHROMA_DIR = DATA_DIR / "chroma"

# embedding model
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "arxiv_papers"

# arxiv
ARXIV_CATEGORIES = ["cs.LG", "cs.CL", "cs.CV", "cs.AI"]
PAPERS_PER_CATEGORY = 50

# chunking
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

# retrieval
TOP_K = 5

# llm (groq free tier)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"  # free, fast, high quality
LLM_MAX_TOKENS = 800
LLM_TEMPERATURE = 0.2  # low for factual qa