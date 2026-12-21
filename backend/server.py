"""
server.py
fastapi backend exposing /ask and /health endpoints.
run: uvicorn backend.server:app --reload --port 8000

create_app() builds the app. on startup it makes sure the vector store has papers in it
(first boot on a cloud host) and loads the embedding model. tests pass in a fake retriever
and a fake answer function, so they need neither torch nor a groq key.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from backend.config import (
        ALLOWED_MODELS, CHROMA_DIR, COLLECTION_NAME, EXTRA_CORS_ORIGINS,
        RATE_LIMIT_PER_MIN, TOP_K,
    )
    from backend.llm import answer as default_answer
    from backend.ratelimit import RateLimiter
except ImportError:
    from config import (
        ALLOWED_MODELS, CHROMA_DIR, COLLECTION_NAME, EXTRA_CORS_ORIGINS,
        RATE_LIMIT_PER_MIN, TOP_K,
    )
    from llm import answer as default_answer
    from ratelimit import RateLimiter

log = logging.getLogger("arxiv-assistant")

CORS_ORIGINS = [
    "http://localhost:5173",
    "https://arxiv-assistant-ashen.vercel.app",
    *EXTRA_CORS_ORIGINS,
]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=TOP_K, ge=1, le=15)
    model: str | None = Field(default=None, description="override the default groq model (allowlist only)")


class Source(BaseModel):
    paper_id: str
    title: str
    section: str


class AskResponse(BaseModel):
    answer: str
    model: str
    sources: list[Source]
    retrieved_count: int
    abstained: bool = False
    invalid_citations: list[str] = []   # cited ids that were not retrieved, removed from the answer


def collection_count() -> int:
    """number of chunks in the vector store, 0 if it does not exist yet."""
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        return client.get_collection(name=COLLECTION_NAME).count()
    except Exception:
        return 0


def ensure_collection():
    """cloud hosts have an ephemeral disk, so rebuild the store from cached metadata if it is empty."""
    print("starting up: checking collection...")
    if collection_count() == 0:
        print("collection empty. running ingest_abstracts on first boot...")
        try:
            from backend.ingest_abstracts import main as ingest_main
        except ImportError:
            from ingest_abstracts import main as ingest_main
        ingest_main()


def client_key(request: Request) -> str:
    """who to count a request against. behind a proxy the first x-forwarded-for entry is the caller.
    that header can be forged, so this limits honest traffic and protects the shared groq quota, not a determined attacker."""
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(retriever=None, answer_fn=None, limiter=None) -> FastAPI:
    answer_fn = answer_fn or default_answer
    limiter = limiter or RateLimiter(RATE_LIMIT_PER_MIN)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.retriever is None:
            ensure_collection()
            try:
                from backend.retrieve import Retriever
            except ImportError:
                from retrieve import Retriever
            print("loading retriever...")
            app.state.retriever = Retriever()
        print("ready.\n")
        yield

    app = FastAPI(title="arxiv assistant", version="0.2", lifespan=lifespan)
    app.state.retriever = retriever
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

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
        r = app.state.retriever
        return {"status": "ok" if r else "loading", "chunks": r.collection.count() if r else 0}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request):
        if app.state.retriever is None:
            raise HTTPException(status_code=503, detail="retriever not loaded yet")
        if req.model is not None and req.model not in ALLOWED_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"model not allowed. choose one of: {', '.join(sorted(ALLOWED_MODELS))}",
            )
        if not limiter.allow(client_key(request)):
            raise HTTPException(status_code=429, detail="too many requests, slow down")
        try:
            retrieved = app.state.retriever.retrieve(req.query, top_k=req.top_k)
            if not retrieved:
                raise HTTPException(status_code=404, detail="no results retrieved")
            result = answer_fn(req.query, retrieved, model=req.model)
            return AskResponse(
                answer=result["answer"],
                model=result["model"],
                sources=result["sources"],
                retrieved_count=len(retrieved),
                abstained=result.get("abstained", False),
                invalid_citations=result.get("invalid_citations", []),
            )
        except HTTPException:
            raise
        except Exception as e:
            msg = str(e)
            if "rate_limit" in msg.lower() or "429" in msg:
                raise HTTPException(status_code=429, detail="upstream rate limit reached, try again shortly")
            if getattr(e, "status_code", None) in (400, 401, 403, 404):
                # groq refused the call: bad key, or the model is not available to this key
                log.error("llm provider rejected the request: %s", msg)
                raise HTTPException(status_code=502, detail="llm provider rejected the request (model unavailable or key invalid)")
            log.exception("ask failed")
            raise HTTPException(status_code=500, detail="internal error")

    return app


app = create_app()
