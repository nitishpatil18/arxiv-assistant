"""
score_human_eval.py
read human_eval.csv (with your filled ratings) and compute headline metrics.
run: python eval/score_human_eval.py
"""
import csv
from collections import defaultdict
from pathlib import Path

CSV_FILE = Path(__file__).parent / "human_eval.csv"
REPORT_FILE = Path(__file__).parent / "human_eval_report.txt"


def parse_int(s):
    try:
        return int(s.strip())
    except (ValueError, AttributeError):
        return None


def tally(rows):
    """count ratings in the csv rows. returns the numbers the report is built from."""
    qualities = []
    by_cat = defaultdict(list)
    abst_total = 0
    abst_correct = 0
    useful_yes = 0
    useful_total = 0

    for r in rows:
        q = parse_int(r.get("answer_quality_1to5", ""))
        if q is not None:
            qualities.append(q)
            by_cat[r["category"]].append(q)

        abst = (r.get("abstained_correctly_yn") or "").strip().lower()
        if abst in ("y", "n"):
            abst_total += 1
            if abst == "y":
                abst_correct += 1

        useful = (r.get("useful_yn") or "").strip().lower()
        if useful in ("y", "n"):
            useful_total += 1
            if useful == "y":
                useful_yes += 1

    return {
        "qualities": qualities, "by_cat": by_cat,
        "abst_total": abst_total, "abst_correct": abst_correct,
        "useful_total": useful_total, "useful_yes": useful_yes,
    }


def main():
    with open(CSV_FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    t = tally(rows)
    qualities, by_cat = t["qualities"], t["by_cat"]
    abst_total, abst_correct = t["abst_total"], t["abst_correct"]
    useful_total, useful_yes = t["useful_total"], t["useful_yes"]

    lines = []
    lines.append("=" * 60)
    lines.append("HUMAN EVAL REPORT")
    lines.append("=" * 60)
    lines.append(f"questions rated:           {len(qualities)} / {len(rows)}")
    if qualities:
        avg = sum(qualities) / len(qualities)
        lines.append(f"average answer quality:    {avg:.2f} / 5")
    if useful_total:
        lines.append(f"useful answers:            {useful_yes}/{useful_total} ({useful_yes/useful_total:.0%})")
    if abst_total:
        lines.append(f"correct abstention rate:   {abst_correct}/{abst_total} ({abst_correct/abst_total:.0%})")
    lines.append("\nquality by category:")
    for cat, qs in by_cat.items():
        avg = sum(qs) / len(qs) if qs else 0
        lines.append(f"  {cat:25s}  n={len(qs):>2}  avg={avg:.2f}")

    out = "\n".join(lines)
    print(out)
    REPORT_FILE.write_text(out + "\n")
    print(f"\nsaved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
