"""
check the paper ids an answer cites against the papers that were actually retrieved.
the llm is told to cite only retrieved papers, but it sometimes invents an id.
"""
import re

# matches [2604.25481v1], [2401.12345v2], etc. the frontend and eval scripts use the same pattern.
CITATION_RE = re.compile(r"\[(\d{4}\.\d+v\d+)\]")


_ID = r"\d{4}\.\d+v\d+"
# some models write 【2604.25481v1】 or 【2604.25481v1†L1-L3】 instead of [2604.25481v1]
_LENTICULAR_RE = re.compile(r"【\s*(" + _ID + r")[^】]*】")
# or put several ids in one bracket: [2604.25481v1, 2604.25289v1]
_MULTI_RE = re.compile(r"\[\s*(" + _ID + r"(?:\s*[,;]\s*" + _ID + r")+)\s*\]")


def normalize_citations(text: str) -> str:
    """rewrite other citation styles into one [paper_id] per id, which the frontend links and the check understands."""
    text = _LENTICULAR_RE.sub(r"[\1]", text)
    return _MULTI_RE.sub(lambda m: " ".join(f"[{i.strip()}]" for i in re.split(r"[,;]", m.group(1))), text)


def cited_ids(text: str) -> list[str]:
    """paper ids cited in text, in order of first appearance, without repeats."""
    return list(dict.fromkeys(CITATION_RE.findall(text)))


def check_citations(text: str, allowed_ids) -> tuple[str, list[str]]:
    """drop citations whose id is not in allowed_ids.

    returns the cleaned text and the ids that were removed. a removed citation
    is replaced by nothing, so "claim [bad]." becomes "claim.".
    """
    allowed = set(allowed_ids)
    invalid = [c for c in cited_ids(text) if c not in allowed]
    for bad in invalid:
        text = re.sub(r"\s?\[" + re.escape(bad) + r"\]", "", text)
    return text, invalid
