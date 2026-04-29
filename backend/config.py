"""central config. import from here, never hardcode paths or model names elsewhere."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = RAW_DIR / "pdfs"
META_DIR = RAW_DIR / "metadata"
CHROMA_DIR = DATA_DIR / "chroma"

# embedding model: small, fast, runs on cpu, mit licensed
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

COLLECTION_NAME = "arxiv_papers"

# arxiv categories to start with. expand later as needed.
# cs.LG = machine learning, cs.CL = nlp, cs.CV = computer vision, cs.AI = ai
ARXIV_CATEGORIES = ["cs.LG", "cs.CL", "cs.CV", "cs.AI"]

# how many papers to fetch in week 1 (start small, scale later)
PAPERS_PER_CATEGORY = 50

# chunk size in words (approx 1.3x in tokens)
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

# retrieval
TOP_K = 5