"""the numbers in the readme must match what the committed eval files compute to."""
import csv
import json
from pathlib import Path

import pytest

import citation_precision
import score_human_eval

EVAL = Path(__file__).resolve().parent.parent / "eval"


@pytest.fixture(scope="module")
def results():
    return json.loads((EVAL / "results.json").read_text())


def test_citation_precision_matches_readme(results):
    summary, _ = citation_precision.analyze(results)
    assert summary["total_answered"] == 30
    assert summary["answers_with_citations"] == 19
    assert (summary["valid_citations"], summary["total_citations"]) == (56, 57)
    assert summary["hallucinated_citations"] == 1
    assert summary["precision"] == pytest.approx(0.9825, abs=1e-4)


def test_eval_ran_on_the_small_model_not_production(results):
    assert {r["model_used"] for r in results} == {"llama-3.1-8b-instant"}


def test_human_eval_matches_readme():
    with open(EVAL / "human_eval.csv", newline="") as f:
        t = score_human_eval.tally(list(csv.DictReader(f)))
    q = t["qualities"]
    assert len(q) == 30 and sum(q) / len(q) == pytest.approx(3.73, abs=0.005)
    assert (t["useful_yes"], t["useful_total"]) == (24, 30)
    assert (t["abst_correct"], t["abst_total"]) == (10, 14)
    assert {k: round(sum(v) / len(v), 2) for k, v in t["by_cat"].items()} == {
        "in_corpus_easy": 3.6, "in_corpus_medium": 4.0, "in_corpus_specific": 3.8,
        "out_of_corpus": 3.8, "abstention_test": 4.8, "ambiguous": 3.33, "edge": 1.0,
    }


def test_analyze_counts_ids_the_api_stripped_as_hallucinated():
    rows = [{
        "id": 1, "category": "c", "question": "q", "answer": "ok [2604.1111v1]",
        "sources": [{"paper_id": "2604.1111v1"}], "invalid_citations": ["2604.9999v1"],
    }]
    summary, per_q = citation_precision.analyze(rows)
    assert (summary["valid_citations"], summary["total_citations"], summary["hallucinated_citations"]) == (1, 2, 1)
    assert per_q[0]["hallucinated"] == ["2604.9999v1"]


def test_analyze_skips_failed_requests():
    summary, _ = citation_precision.analyze([{"id": 1, "category": "c", "question": "q", "answer": None, "error": "HTTP 429"}])
    assert summary["total_answered"] == 0 and summary["precision"] == 1.0
