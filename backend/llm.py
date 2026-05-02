"""
llm.py
build the rag prompt, call groq, return cited answer.
supports per-request model override (useful for evaluation runs).
"""
from groq import Groq

try:
    from backend.config import GROQ_API_KEY, GROQ_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE
except ImportError:
    from config import GROQ_API_KEY, GROQ_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE


SYSTEM_PROMPT = """You are an ML research assistant. Answer questions using ONLY the provided arxiv paper excerpts.

Rules:
1. Every factual claim must cite the source paper using [paper_id] notation, e.g. [2604.25481v1].
2. If the context does not contain enough information to answer, say "I don't have enough information in the retrieved papers to answer this confidently."
3. Be concise. No filler. Plain technical English.
4. Do not invent paper ids. Only cite papers from the provided context.
5. If multiple papers cover the same point, cite all relevant ones."""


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


def answer(query: str, retrieved: list[dict], model: str | None = None) -> dict:
    """
    call groq with retrieved context. return answer + sources used.
    model: optional override (e.g. 'llama-3.1-8b-instant'). falls back to GROQ_MODEL.
    """
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY missing. add it to .env in project root."
        )

    chosen_model = model or GROQ_MODEL

    context = build_context(retrieved)
    user_msg = f"""Question: {query}

Context (retrieved arxiv excerpts):
{context}

Answer the question using only the context above. Cite paper ids inline like [2604.25481v1]."""

    client = Groq(api_key=GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=chosen_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
    )

    return {
        "answer": resp.choices[0].message.content,
        "model": chosen_model,
        "sources": [
            {"paper_id": r["paper_id"], "title": r["title"], "section": r["section"]}
            for r in retrieved
        ],
    }
