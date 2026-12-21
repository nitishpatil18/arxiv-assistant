"""
llm.py
build the rag prompt, call groq, return cited answer.
supports per-request model override (useful for evaluation runs).
"""
from groq import Groq

try:
    from backend.config import GROQ_API_KEY, GROQ_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE
    from backend.citations import check_citations, normalize_citations
except ImportError:
    from config import GROQ_API_KEY, GROQ_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE
    from citations import check_citations, normalize_citations

ABSTAIN_PHRASE = "I don't have enough information in the retrieved papers"
LLM_TIMEOUT_SEC = 30.0


SYSTEM_PROMPT = """You are an ML research assistant. Answer questions using ONLY the provided arxiv paper excerpts.

Rules:
1. Every factual claim must cite the source paper using [paper_id] notation, e.g. [2604.25481v1].
2. If the context does not contain enough information to answer, say "{abstain} to answer this confidently."
3. Be concise. No filler. Plain technical English.
4. Do not invent paper ids. Only cite papers from the provided context.
5. If multiple papers cover the same point, cite all relevant ones.""".replace("{abstain}", ABSTAIN_PHRASE)


def build_context(retrieved: list[dict]) -> str:
    """format retrieved chunks into a context block."""
    blocks = []
    for r in retrieved:
        block = (
            f"[{r['paper_id']}] {r['title']}\n"
            f"Section: {r['section']}\n"
            f"Excerpt: {r['text']}\n"
        )
        blocks.append(block)
    return "\n---\n".join(blocks)


def is_abstention(text: str) -> bool:
    """true when the model used the refusal sentence from the system prompt."""
    return ABSTAIN_PHRASE.lower() in text.lower()


def answer(query: str, retrieved: list[dict], model: str | None = None, client=None) -> dict:
    """
    call groq with retrieved context. return answer + sources used.
    model: optional override (e.g. 'openai/gpt-oss-20b'). falls back to GROQ_MODEL.
    client: a groq-like client, for tests. built from GROQ_API_KEY when not given.

    citations to papers that were not retrieved are removed from the answer text and
    listed in "invalid_citations".
    """
    if client is None:
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY missing. add it to .env in project root."
            )
        client = Groq(api_key=GROQ_API_KEY, timeout=LLM_TIMEOUT_SEC)

    chosen_model = model or GROQ_MODEL

    context = build_context(retrieved)
    user_msg = f"""Question: {query}

Context (retrieved arxiv excerpts):
{context}

Answer the question using only the context above. Cite paper ids inline like [2604.25481v1]."""

    kwargs = {}
    if chosen_model.startswith("openai/gpt-oss"):
        # reasoning models think before answering. low effort keeps latency and token use down.
        kwargs["extra_body"] = {"reasoning_effort": "low"}
    resp = client.chat.completions.create(
        model=chosen_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
        **kwargs,
    )

    raw = normalize_citations(resp.choices[0].message.content or "")
    text, invalid = check_citations(raw, {r["paper_id"] for r in retrieved})
    return {
        "answer": text,
        "abstained": is_abstention(text),
        "invalid_citations": invalid,
        "model": chosen_model,
        "sources": [
            {"paper_id": r["paper_id"], "title": r["title"], "section": r["section"]}
            for r in retrieved
        ],
    }
