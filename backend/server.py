"""
server.py
fastapi backend exposing /ask and /health endpoints.
run: uvicorn backend.server:app --reload --port 8000
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.llm import answer
from backend.retrieve import Retriever
from backend.config import TOP_K


app = FastAPI(title="arxiv assistant", version="0.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://arxiv-assistant-ashen.vercel.app",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# load retriever once at startup (embedding model is heavy)
# auto-ingest on first boot if collection is empty (for cloud deploy)
print("starting up: checking collection...")
import chromadb
try:
    from backend.config import CHROMA_DIR, COLLECTION_NAME
except ImportError:
    from config import CHROMA_DIR, COLLECTION_NAME

_check_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
try:
    _coll = _check_client.get_collection(name=COLLECTION_NAME)
    _count = _coll.count()
except Exception:
    _count = 0

if _count == 0:
    print("collection empty. running ingest_abstracts on first boot...")
    try:
        from backend.ingest_abstracts import main as ingest_main
    except ImportError:
        from ingest_abstracts import main as ingest_main
    ingest_main()

print("loading retriever...")
retriever = Retriever()
print("ready.\n")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=TOP_K, ge=1, le=15)
    model: str | None = Field(default=None, description="override default groq model")


class Source(BaseModel):
    paper_id: str
    title: str
    section: str


class AskResponse(BaseModel):
    answer: str
    model: str
    sources: list[Source]
    retrieved_count: int

@app.get("/")
def root():
    return {
        "name": "arxiv ml paper assistant",
        "description": "rag system over recent arxiv ml/cs papers",
        "endpoints": {
            "GET /health": "service status",
            "POST /ask": "ask a question, get cited answer",
            "GET /docs": "interactive api docs",
        },
        "frontend": "https://arxiv-assistant-ashen.vercel.app/",
        "github": "https://github.com/nitishpatil18/arxiv-assistant",
    }

@app.get("/health")
def health():
    return {"status": "ok", "chunks": retriever.collection.count()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        retrieved = retriever.retrieve(req.query, top_k=req.top_k)
        if not retrieved:
            raise HTTPException(status_code=404, detail="no results retrieved")
        result = answer(req.query, retrieved, model=req.model)
        return AskResponse(
            answer=result["answer"],
            model=result["model"],
            sources=result["sources"],
            retrieved_count=len(retrieved),
        )
    except HTTPException:
        raise
    except Exception as e:
        # surface real errors with proper status codes
        msg = str(e)
        if "rate_limit" in msg.lower() or "429" in msg:
            raise HTTPException(status_code=429, detail=f"upstream rate limit: {msg}")
        raise HTTPException(status_code=500, detail=msg)