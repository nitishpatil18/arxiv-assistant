"""
build_human_eval.py
turn results.json into a csv you can fill in column by column.
run: python eval/build_human_eval.py
"""
import csv
import json
from pathlib import Path

RESULTS_FILE = Path(__file__).parent / "results.json"
OUT_FILE = Path(__file__).parent / "human_eval.csv"


def main():
    results = json.loads(RESULTS_FILE.read_text())

    rows = []
    for r in results:
        ans = r.get("answer") or "[ERROR or no answer]"
        # truncate for csv readability
        ans_short = (ans[:500] + "...") if len(ans) > 500 else ans
        rows.append({
            "id": r["id"],
            "category": r["category"],
            "question": r["question"],
            "answer_preview": ans_short,
            # rating columns YOU fill in:
            "answer_quality_1to5": "",
            "abstained_correctly_yn": "",
            "useful_yn": "",
            "notes": "",
        })

    with open(OUT_FILE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"wrote: {OUT_FILE}")
    print(f"open it in numbers/excel/google sheets and fill in the rating columns.")


if __name__ == "__main__":
    main()
