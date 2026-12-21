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

# models a request may ask for. the key is shared, so callers cannot pick arbitrary models.
ALLOWED_MODELS = {GROQ_MODEL, "llama-3.1-8b-instant"}

# requests per client per minute on /ask
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))

# extra browser origins allowed by cors, comma separated (the vercel and localhost ones are built in)
EXTRA_CORS_ORIGINS = [o.strip() for o in os.getenv("EXTRA_CORS_ORIGINS", "").split(",") if o.strip()]
