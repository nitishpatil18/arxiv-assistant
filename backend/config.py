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
# the llama models return model_not_found for this project's key, so it uses groq's gpt-oss models.
# set GROQ_MODEL in the environment to switch without a code change.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EVAL_MODEL = "openai/gpt-oss-20b"   # cheaper model for batch evaluation runs
LLM_MAX_TOKENS = 1500   # gpt-oss spends part of this on reasoning before the answer
LLM_TEMPERATURE = 0.2  # low for factual qa

# models a request may ask for. the key is shared, so callers cannot pick arbitrary models.
ALLOWED_MODELS = {GROQ_MODEL, EVAL_MODEL}

# requests per client per minute on /ask
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))

# extra browser origins allowed by cors, comma separated (the vercel and localhost ones are built in)
EXTRA_CORS_ORIGINS = [o.strip() for o in os.getenv("EXTRA_CORS_ORIGINS", "").split(",") if o.strip()]
