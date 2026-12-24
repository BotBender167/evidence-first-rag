"""Fast checks: no model downloads and no Ollama needed."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import answer as answering
import evaluate
import rag
from rag import Chunk, Hit


def hits(score: float) -> list[Hit]:
    return [Hit(Chunk("nist-ai-100-1", 13, "Development should cease in a safe manner."), score)]


def test_rrf_prefers_items_ranked_well_by_both_lists():
    fused = rag.rrf([[1, 2, 3], [2, 4, 1]])
    assert [i for i, _ in fused][:2] == [2, 1]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_split_words_overlaps_and_keeps_every_word():
    words = [str(n) for n in range(400)]
    parts = [p.split() for p in rag.split_words(" ".join(words), size=160, overlap=30)]
    assert parts[0][-30:] == parts[1][:30]
    assert {w for p in parts for w in p} == set(words)


def test_split_words_handles_short_and_empty_text():
    assert rag.split_words("one two") == ["one two"]
    assert rag.split_words("") == []


def test_clean_page_joins_words_broken_across_lines():
    assert rag.clean_page("manage mul-\ntiple risks") == "manage multiple risks"
    assert rag.clean_page("a third party and third-\nparty data") == "a third party and third-party data"


def test_tokenize_keeps_codes_whole():
    assert rag.tokenize("See GV-1.3-007 and MAP 2.3:") == ["see", "gv-1.3-007", "and", "map", "2.3"]


def test_search_rejects_bad_input():
    with pytest.raises(ValueError):
        rag.search("  ")
    with pytest.raises(ValueError):
        rag.search("risk", mode="magic")


def test_bm25_finds_an_exact_code():
    assert any("MAP 2.3" in h.chunk.text for h in rag.search("MAP 2.3", mode="bm25"))


def test_unknown_codes_only_flags_codes_missing_from_the_documents():
    assert answering.unknown_codes("What does GOVERN 7.2 require?") == ["govern 7.2"]
    assert answering.unknown_codes("What is GV-1.3-012?") == ["gv-1.3-012"]
    assert answering.unknown_codes("What do MAP 2.3 and GV-1.3-007 say?") == []


def test_weak_evidence_is_refused_without_calling_the_model(monkeypatch):
    monkeypatch.setattr(answering, "search", lambda q, mode: hits(answering.MIN_SCORE - 1))
    monkeypatch.setattr(answering, "ask_llm", lambda *_: pytest.fail("the model should not be called"))
    assert answering.answer("Who won the match?").refused_by == "weak evidence"


def test_answer_cites_the_page_of_the_best_passage(monkeypatch):
    monkeypatch.setattr(answering, "search", lambda q, mode: hits(answering.MIN_SCORE + 1))
    monkeypatch.setattr(answering, "ask_llm", lambda *_: "It should stop.")
    monkeypatch.setattr(answering, "relevance", lambda q, texts: [1.0] * len(texts))
    assert str(answering.answer("When to stop?")) == "It should stop. [AI RMF p.13]"


def test_model_refusal_is_respected(monkeypatch):
    monkeypatch.setattr(answering, "search", lambda q, mode: hits(answering.MIN_SCORE + 1))
    monkeypatch.setattr(answering, "ask_llm", lambda *_: answering.REFUSAL)
    assert answering.answer("When to stop?").refused_by == "model"


@pytest.mark.parametrize("text,refused", [
    ("NOT_FOUND", True),
    ("Not Found", True),
    ("The percentage is not specified in the given passages.", True),
    ("The passages do not contain the answer.", True),
    ("", True),
    ("The AI RMF does not prescribe risk tolerance.", False),
    ("Security includes resilience.", False),
])
def test_refusals_are_recognised(text, refused):
    assert answering.is_refusal(text) is refused


def test_overlong_question_is_rejected():
    with pytest.raises(ValueError):
        answering.answer("a" * (answering.MAX_QUESTION_CHARS + 1))


def test_threshold_separates_two_clean_groups():
    assert 1 < evaluate.pick_threshold([(3.0, True), (2.0, True), (1.0, False), (0.0, False)]) < 2


def test_every_answerable_question_has_its_evidence_in_the_pdfs():
    pages = {key: evaluate.squash(text) for key, text in rag.load_pages().items()}
    questions = json.loads((rag.ROOT / "questions.json").read_text(encoding="utf-8"))
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert evaluate.answerable(q) == bool(q["evidence"])
        for quote in q["evidence"]:
            assert any(evaluate.squash(quote) in text for text in pages.values()), (q["id"], quote)
