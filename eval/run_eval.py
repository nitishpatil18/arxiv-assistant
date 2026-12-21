"""
run_eval.py
hit the deployed api with 30 questions, save responses for analysis.
uses the smaller model (EVAL_MODEL in backend/config.py) via the model override.
respects rate limits with delay + retry.
run from project root: python eval/run_eval.py
"""
import json
import time
from pathlib import Path

import requests

API_URL = "https://nitishpatil18-arxiv-assistant.hf.space/ask"
QUESTIONS_FILE = Path(__file__).parent / "questions.json"
RESULTS_FILE = Path(__file__).parent / "results.json"

# use the smaller model for eval so batch runs do not use the production model's quota.
# production keeps using its default model automatically (no model override).
# the committed results.json was produced with llama-3.1-8b-instant, before this changed.
EVAL_MODEL = "openai/gpt-oss-20b"

DELAY_BETWEEN_REQUESTS = 4  # seconds
MAX_RETRIES = 3
RETRY_BACKOFF = 20  # seconds, multiplied by attempt number


def call_api(query: str) -> dict:
    r = requests.post(
        API_URL,
        json={"query": query, "top_k": 5, "model": EVAL_MODEL},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def call_with_retries(query: str) -> tuple[dict, float, str | None]:
    for attempt in range(1, MAX_RETRIES + 1):
        start = time.time()
        try:
            data = call_api(query)
            return data, round(time.time() - start, 2), None
        except requests.HTTPError as e:
            status = e.response.status_code
            if status in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF * attempt
                print(f"    {status} on attempt {attempt}, waiting {wait}s...")
                time.sleep(wait)
                continue
            return {}, round(time.time() - start, 2), f"HTTP {status}: {e.response.text[:200]}"
        except Exception as e:
            return {}, round(time.time() - start, 2), str(e)
    return {}, 0.0, "exhausted retries"


def main():
    questions = json.loads(QUESTIONS_FILE.read_text())
    print(f"running eval on {len(questions)} questions")
    print(f"api: {API_URL}")
    print(f"model: {EVAL_MODEL}")
    print(f"delay: {DELAY_BETWEEN_REQUESTS}s "
          f"(estimated total: {len(questions) * (DELAY_BETWEEN_REQUESTS + 3) / 60:.1f} min)\n")

    results = []
    for q in questions:
        print(f"[{q['id']}/{len(questions)}] [{q['category']}] {q['question']}")
        data, latency, err = call_with_retries(q["question"])
        if err:
            results.append({**q, "answer": None, "sources": [],
                            "retrieved_count": 0, "latency_s": latency,
                            "model_used": None, "error": err})
            print(f"  ERROR ({latency}s): {err}")
        else:
            results.append({
                **q,
                "answer": data["answer"],
                "sources": data["sources"],
                "retrieved_count": data["retrieved_count"],
                "latency_s": latency,
                "model_used": data.get("model"),
                "abstained": data.get("abstained"),
                "invalid_citations": data.get("invalid_citations", []),
                "error": None,
            })
            preview = data["answer"][:140].replace("\n", " ")
            print(f"  ({latency}s) {preview}...")
        time.sleep(DELAY_BETWEEN_REQUESTS)

    RESULTS_FILE.write_text(json.dumps(results, indent=2))
    succ = sum(1 for r in results if not r.get("error"))
    print(f"\nsaved: {RESULTS_FILE}")
    print(f"success: {succ} / {len(results)}")


if __name__ == "__main__":
    main()
