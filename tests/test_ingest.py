import json

from backend.config import META_DIR
from backend.ingest_abstracts import build_records


def test_skips_papers_without_title_or_abstract():
    papers = [
        {"id": "a1", "title": "T1", "abstract": "A1", "primary_category": "cs.LG"},
        {"id": "a2", "title": "", "abstract": "A2"},
        {"id": "a3", "title": "T3", "abstract": None},
    ]
    chunks, metas, ids = build_records(papers)
    assert ids == ["a1_abstract"]
    assert chunks == ["Title: T1\nAbstract: A1"]
    assert metas == [{"paper_id": "a1", "title": "T1", "section": "abstract", "category": "cs.LG"}]


def test_missing_category_becomes_empty_string():
    _, metas, _ = build_records([{"id": "a1", "title": "T", "abstract": "A"}])
    assert metas[0]["category"] == ""


def test_committed_metadata_builds_167_unique_records():
    papers = json.loads((META_DIR / "papers.json").read_text())
    chunks, metas, ids = build_records(papers)
    assert len(ids) == len(set(ids)) == len(chunks) == len(metas) == 167
