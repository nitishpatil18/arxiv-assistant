from backend.citations import check_citations, cited_ids


def test_cited_ids_order_and_dedupe():
    text = "a [2604.25481v1] b [2604.25289v1] c [2604.25481v1]"
    assert cited_ids(text) == ["2604.25481v1", "2604.25289v1"]


def test_ignores_things_that_are_not_paper_ids():
    assert cited_ids("see [1] and [note] and [2604.25481] and 2604.25481v1") == []


def test_removes_only_invalid_ids():
    text = "RAG helps [2604.25448v1]. It also scales [2604.99999v1]."
    clean, invalid = check_citations(text, {"2604.25448v1"})
    assert invalid == ["2604.99999v1"]
    assert clean == "RAG helps [2604.25448v1]. It also scales."


def test_all_valid_leaves_text_untouched():
    text = "x [2604.25448v1] y [2604.25289v1]"
    clean, invalid = check_citations(text, ["2604.25448v1", "2604.25289v1"])
    assert clean == text and invalid == []


def test_invalid_id_repeated_is_removed_everywhere_and_reported_once():
    clean, invalid = check_citations("a [2601.00001v1] b [2601.00001v1]", set())
    assert invalid == ["2601.00001v1"]
    assert "2601.00001v1" not in clean


def test_no_citations_at_all():
    assert check_citations("no citations here", {"2604.25448v1"}) == ("no citations here", [])
