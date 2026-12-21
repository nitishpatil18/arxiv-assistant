"""
citation_precision.py
for each answer, extract cited [paper_id]s and check what fraction were
actually in the retrieved sources. zero hallucinated citations is the goal.
run: python eval/citation_precision.py
"""
import json
import re
from pathlib import Path

RESULTS_FILE = Path(__file__).parent / "results.json"
REPORT_FILE = Path(__file__).parent / "citation_report.json"

# matches [2604.25481v1], [2401.12345v2], etc.
CITATION_RE = re.compile(r"\[(\d{4}\.\d+v\d+)\]")


def analyze(results):
    """citation stats over a list of eval results. returns (summary, per_question).

    newer api versions strip invented ids from the answer text and list them in
    "invalid_citations". those still count as hallucinated here, so the metric
    measures the model and not the filter.
    """
    summary = {
        "total_answered": 0,
        "answers_with_citations": 0,
        "total_citations": 0,
        "valid_citations": 0,
        "hallucinated_citations": 0,
        "by_category": {},
    }
    per_question = []

    for r in results:
        if r.get("error") or not r.get("answer"):
            continue
        summary["total_answered"] += 1

        retrieved_ids = {s["paper_id"] for s in r.get("sources", [])}
        cited_ids = CITATION_RE.findall(r["answer"])
        unique_cited = list(dict.fromkeys(cited_ids))  # preserve order, dedupe

        if unique_cited:
            summary["answers_with_citations"] += 1

        valid = [c for c in unique_cited if c in retrieved_ids]
        hallucinated = [c for c in unique_cited if c not in retrieved_ids]
        stripped = [c for c in r.get("invalid_citations", []) if c not in unique_cited]
        hallucinated += stripped
        if stripped:
            summary["answers_with_citations"] += 0 if unique_cited else 1
        unique_cited = unique_cited + stripped

        summary["total_citations"] += len(unique_cited)
        summary["valid_citations"] += len(valid)
        summary["hallucinated_citations"] += len(hallucinated)

        cat = r["category"]
        if cat not in summary["by_category"]:
            summary["by_category"][cat] = {
                "answered": 0, "with_citations": 0,
                "total": 0, "valid": 0, "hallucinated": 0,
            }
        summary["by_category"][cat]["answered"] += 1
        summary["by_category"][cat]["with_citations"] += 1 if unique_cited else 0
        summary["by_category"][cat]["total"] += len(unique_cited)
        summary["by_category"][cat]["valid"] += len(valid)
        summary["by_category"][cat]["hallucinated"] += len(hallucinated)

        per_question.append({
            "id": r["id"],
            "category": cat,
            "question": r["question"],
            "cited": unique_cited,
            "valid": valid,
            "hallucinated": hallucinated,
        })

    precision = (
        summary["valid_citations"] / summary["total_citations"]
        if summary["total_citations"] else 1.0
    )
    summary["precision"] = round(precision, 4)
    return summary, per_question


def main():
    results = json.loads(RESULTS_FILE.read_text())
    summary, per_question = analyze(results)
    report = {"summary": summary, "per_question": per_question}
    REPORT_FILE.write_text(json.dumps(report, indent=2))

    print("=" * 60)
    print("CITATION PRECISION REPORT")
    print("=" * 60)
    print(f"answered:                {summary['total_answered']} / {len(results)}")
    print(f"answers with citations:  {summary['answers_with_citations']}")
    print(f"total citations made:    {summary['total_citations']}")
    print(f"valid (in sources):      {summary['valid_citations']}")
    print(f"hallucinated:            {summary['hallucinated_citations']}")
    print(f"precision:               {summary['precision']:.2%}")
    print("\nby category:")
    for cat, c in summary["by_category"].items():
        prec = c["valid"] / c["total"] if c["total"] else 1.0
        print(f"  {cat:25s}  cited:{c['total']:>3}  valid:{c['valid']:>3}  prec:{prec:.0%}")
    print(f"\nfull report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
