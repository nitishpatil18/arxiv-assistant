from types import SimpleNamespace

import pytest

from backend import llm

RETRIEVED = [
    {"paper_id": "2604.25448v1", "title": "RAG for regulation", "section": "abstract", "text": "t1"},
    {"paper_id": "2604.25289v1", "title": "Diffusion", "section": "abstract", "text": "t2"},
]


class FakeClient:
    """minimal stand-in for the groq client: returns a canned reply and records the call."""

    def __init__(self, reply):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._reply = reply

    def _create(self, **kw):
        self.calls.append(kw)
        msg = SimpleNamespace(content=self._reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_build_context_lists_every_chunk_with_its_id():
    ctx = llm.build_context(RETRIEVED)
    assert "[2604.25448v1] RAG for regulation" in ctx and "[2604.25289v1] Diffusion" in ctx
    assert ctx.count("---") == 1


def test_answer_strips_invented_citations_and_reports_them():
    c = FakeClient("RAG works [2604.25448v1]. Fake claim [2604.11111v1].")
    out = llm.answer("what is rag", RETRIEVED, client=c)
    assert out["answer"] == "RAG works [2604.25448v1]. Fake claim."
    assert out["invalid_citations"] == ["2604.11111v1"]
    assert out["abstained"] is False
    assert [s["paper_id"] for s in out["sources"]] == ["2604.25448v1", "2604.25289v1"]


def test_answer_detects_abstention():
    c = FakeClient(llm.ABSTAIN_PHRASE + " to answer this confidently.")
    assert llm.answer("cooking?", RETRIEVED, client=c)["abstained"] is True


def test_model_override_and_default():
    c = FakeClient("ok")
    assert llm.answer("q", RETRIEVED, model="some-other-model", client=c)["model"] == "some-other-model"
    assert c.calls[-1]["model"] == "some-other-model"
    assert llm.answer("q", RETRIEVED, client=c)["model"] == llm.GROQ_MODEL


def test_prompt_carries_the_abstain_sentence_and_the_context():
    c = FakeClient("ok")
    llm.answer("my question", RETRIEVED, client=c)
    system, user = c.calls[0]["messages"]
    assert llm.ABSTAIN_PHRASE in system["content"]
    assert "my question" in user["content"] and "[2604.25289v1]" in user["content"]


def test_empty_model_reply_does_not_crash():
    out = llm.answer("q", RETRIEVED, client=FakeClient(None))
    assert out["answer"] == "" and out["abstained"] is False


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(llm, "GROQ_API_KEY", "")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.answer("q", RETRIEVED)


def test_gpt_oss_models_get_low_reasoning_effort_others_do_not():
    c = FakeClient("ok")
    llm.answer("q", RETRIEVED, model="openai/gpt-oss-120b", client=c)
    assert c.calls[-1]["extra_body"] == {"reasoning_effort": "low"}
    llm.answer("q", RETRIEVED, model="some-other-model", client=c)
    assert "extra_body" not in c.calls[-1]


def test_answer_normalizes_model_citation_styles_before_checking():
    reply = "RAG retrieves evidence 【2604.25448v1】. More [2604.25289v1, 2604.77777v1]."
    out = llm.answer("q", RETRIEVED, client=FakeClient(reply))
    assert out["answer"] == "RAG retrieves evidence [2604.25448v1]. More [2604.25289v1]."
    assert out["invalid_citations"] == ["2604.77777v1"]
