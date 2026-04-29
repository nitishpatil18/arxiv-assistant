"""
test_qa.py
end to end: query -> retrieve -> llm -> cited answer.
run from project root: python scripts/test_qa.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from retrieve import Retriever  # noqa: E402
from llm import answer  # noqa: E402

QUERIES = [
    "what are recent advances in attention mechanisms",
    "how does retrieval augmented generation work",
    "explain low rank adaptation for fine tuning llms",
]


def main():
    r = Retriever()
    for q in QUERIES:
        print("=" * 70)
        print(f"QUERY: {q}\n")
        retrieved = r.retrieve(q, top_k=5)
        result = answer(q, retrieved)
        print("ANSWER:")
        print(result["answer"])
        print("\nSOURCES USED:")
        for s in result["sources"]:
            print(f"  [{s['paper_id']}] {s['title'][:80]}")
        print()


if __name__ == "__main__":
    main()