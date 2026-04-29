"""
test_retrieval.py
run sample queries to sanity check ingestion + retrieval.
run from project root: python scripts/test_retrieval.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from retrieve import Retriever  # noqa: E402

QUERIES = [
    "self attention mechanism in transformers",
    "low rank adaptation for fine tuning large language models",
    "reinforcement learning from human feedback",
    "diffusion models for image generation",
    "retrieval augmented generation",
]


def main():
    r = Retriever()
    for q in QUERIES:
        print("=" * 70)
        print(f"query: {q}")
        results = r.retrieve(q, top_k=3)
        for i, res in enumerate(results, 1):
            preview = res["text"][:200].replace("\n", " ")
            print(f"\n  [{i}] {res['title'][:80]}")
            print(f"      {res['paper_id']} | {res['section']} | dist {res['distance']:.3f}")
            print(f"      {preview}...")
        print()


if __name__ == "__main__":
    main()