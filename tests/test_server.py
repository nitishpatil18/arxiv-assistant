import pytest
from fastapi.testclient import TestClient

from backend.config import ALLOWED_MODELS, EVAL_MODEL, GROQ_MODEL
from backend.ratelimit import RateLimiter
from backend.server import create_app


class FakeCollection:
    def count(self):
        return 167


class FakeRetriever:
    collection = FakeCollection()

    def __init__(self, results=None):
        self.results = results if results is not None else [
            {"paper_id": "2604.25448v1", "title": "RAG", "section": "abstract", "text": "x"}
        ]
        self.queries = []

    def retrieve(self, query, top_k=5):
        self.queries.append((query, top_k))
        return self.results


def fake_answer(query, retrieved, model=None):
    return {
        "answer": "RAG is retrieval plus generation [2604.25448v1].",
        "model": model or GROQ_MODEL,
        "sources": [{"paper_id": r["paper_id"], "title": r["title"], "section": r["section"]} for r in retrieved],
        "abstained": False,
        "invalid_citations": [],
    }


def make(retriever=None, answer_fn=fake_answer, limit=100):
    retriever = retriever or FakeRetriever()
    app = create_app(retriever=retriever, answer_fn=answer_fn, limiter=RateLimiter(limit))
    return TestClient(app), retriever


def test_health():
    client, _ = make()
    assert client.get("/health").json() == {"status": "ok", "chunks": 167}


def test_root_lists_endpoints():
    client, _ = make()
    assert "POST /ask" in client.get("/").json()["endpoints"]


def test_ask_happy_path():
    client, retr = make()
    r = client.post("/ask", json={"query": "what is rag", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == GROQ_MODEL
    assert body["retrieved_count"] == 1
    assert body["abstained"] is False and body["invalid_citations"] == []
    assert body["sources"][0]["paper_id"] == "2604.25448v1"
    assert retr.queries == [("what is rag", 3)]


@pytest.mark.parametrize("payload", [
    {"query": "hi"},                          # shorter than 3 characters
    {"query": "x" * 501},                     # longer than 500
    {"query": "fine query", "top_k": 0},
    {"query": "fine query", "top_k": 16},
    {},
])
def test_ask_validates_input(payload):
    client, _ = make()
    assert client.post("/ask", json=payload).status_code == 422


def test_model_override_allowed_and_rejected():
    client, _ = make()
    ok = client.post("/ask", json={"query": "what is rag", "model": EVAL_MODEL})
    assert ok.status_code == 200 and ok.json()["model"] == EVAL_MODEL
    bad = client.post("/ask", json={"query": "what is rag", "model": "some-huge-model"})
    assert bad.status_code == 400
    assert EVAL_MODEL in bad.json()["detail"]
    assert ALLOWED_MODELS == {GROQ_MODEL, EVAL_MODEL}


def test_no_results_is_404():
    client, _ = make(FakeRetriever(results=[]))
    assert client.post("/ask", json={"query": "anything at all"}).status_code == 404


def test_upstream_rate_limit_becomes_429():
    def boom(*a, **k):
        raise RuntimeError("Error code: 429 - rate_limit_exceeded")
    client, _ = make(answer_fn=boom)
    assert client.post("/ask", json={"query": "what is rag"}).status_code == 429


def test_unexpected_error_is_500_without_leaking_details():
    def boom(*a, **k):
        raise RuntimeError("secret internal path /srv/x")
    client, _ = make(answer_fn=boom)
    r = client.post("/ask", json={"query": "what is rag"})
    assert r.status_code == 500
    assert "secret" not in r.text


def test_per_client_rate_limit():
    client, _ = make(limit=2)
    codes = [client.post("/ask", json={"query": "what is rag"}, headers={"x-forwarded-for": "1.1.1.1"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]
    other = client.post("/ask", json={"query": "what is rag"}, headers={"x-forwarded-for": "2.2.2.2"})
    assert other.status_code == 200


def test_not_ready_without_retriever():
    app = create_app(retriever=None, answer_fn=fake_answer, limiter=RateLimiter(100))
    client = TestClient(app)   # no `with`, so startup (which would load the model) does not run
    assert client.get("/health").json()["status"] == "loading"
    assert client.post("/ask", json={"query": "what is rag"}).status_code == 503


def test_cors_allows_the_deployed_frontend_only():
    client, _ = make()
    h = {"Origin": "https://arxiv-assistant-ashen.vercel.app", "Access-Control-Request-Method": "POST"}
    assert client.options("/ask", headers=h).headers["access-control-allow-origin"] == "https://arxiv-assistant-ashen.vercel.app"
    h["Origin"] = "https://evil.example"
    assert "access-control-allow-origin" not in client.options("/ask", headers=h).headers


def test_provider_rejection_is_a_clear_502():
    class ModelNotFound(Exception):
        status_code = 404

    def boom(*a, **k):
        raise ModelNotFound("model_not_found: the model does not exist or you do not have access")
    client, _ = make(answer_fn=boom)
    r = client.post("/ask", json={"query": "what is rag"})
    assert r.status_code == 502
    assert "model unavailable or key invalid" in r.json()["detail"]
