"""Answer a question with page citations, or refuse when the evidence is weak.

python answer.py "When should an organization stop using an AI system?"
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass

from rag import CODE, Chunk, Hit, load_pages, relevance, search

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
LLM = os.environ.get("RAG_LLM", "qwen2.5:1.5b")
MIN_SCORE = 0.66  # reranker cut-off picked on the dev questions by evaluate.py
REFUSAL = "NOT_FOUND"
MAX_QUESTION_CHARS = 500

SYSTEM = f"""You answer questions using only the given passages.
Rules:
- Answer in one to three short, complete sentences.
- Never add facts that are not in the passages.
- If the passages do not contain the answer, reply with exactly {REFUSAL}."""


@dataclass(frozen=True)
class Sentence:
    text: str
    source: Chunk


@dataclass(frozen=True)
class Answer:
    sentences: tuple[Sentence, ...]  # empty when refused
    hits: tuple[Hit, ...]
    refused_by: str = ""  # "", "unknown code", "weak evidence" or "model"

    def __str__(self) -> str:
        return " ".join(f"{s.text} [{s.source.cite}]" for s in self.sentences)


def unknown_codes(question: str) -> list[str]:
    """Codes such as 'GOVERN 7.2' or 'GV-1.3-012' that appear nowhere in the documents."""
    corpus = " ".join(load_pages().values()).lower()
    asked = re.findall(rf"(?:(?:govern|map|measure|manage) )?(?:{CODE})", question.lower())
    return [code for code in asked if not re.search(rf"{re.escape(code)}(?![\d.]*\d)", corpus)]


def ask_llm(question: str, hits: tuple[Hit, ...]) -> str:
    passages = "\n\n".join(h.chunk.text for h in hits)
    body = {"model": LLM, "stream": False, "options": {"temperature": 0, "seed": 0, "num_predict": 160, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Passages:\n{passages}\n\nQuestion: {question}"}]}
    request = urllib.request.Request(f"{OLLAMA_URL}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)["message"]["content"].strip()
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach {LLM} at {OLLAMA_URL}. Is Ollama running? ({error})") from error


def is_refusal(text: str) -> bool:
    """Small models rarely repeat the exact marker, so also catch 'Not Found' and 'is not specified in the passages'."""
    first = (split_sentences(text) or [""])[0]
    missing = r"\b(?:not|n't) (?:\w+ ){0,3}(?:specif|mention|provid|stat|contain|includ)\w*"
    says_missing = rf"{missing}.*\bpassages?|passages?\b.*{missing}"
    return not first or bool(re.search(rf"not[_ ]found|{says_missing}", first, re.I))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", text)
    return [p for p in (re.sub(r"^[\s\-*]+|^\d+\.\s+|\s+$", "", part) for part in parts) if re.search(r"[A-Za-z]{2}", p)]


def cite(text: str, hits: tuple[Hit, ...]) -> tuple[Sentence, ...]:
    """Small models forget to cite, so each sentence is linked to the passage that matches it best."""
    chunks = [h.chunk for h in hits]
    scored = [(s, relevance(s, [c.text for c in chunks])) for s in split_sentences(text)]
    return tuple(Sentence(s, chunks[scores.index(max(scores))]) for s, scores in scored)


def answer(question: str, mode: str = "rerank", min_score: float | None = MIN_SCORE) -> Answer:
    """min_score=None switches off every evidence check, which gives plain RAG."""
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
    hits = tuple(search(question, mode))
    if min_score is not None:
        if unknown_codes(question):
            return Answer((), hits, "unknown code")
        if hits[0].score < min_score:
            return Answer((), hits, "weak evidence")
    text = ask_llm(question, hits)
    return Answer((), hits, "model") if is_refusal(text) else Answer(cite(text, hits), hits)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python answer.py "your question"')
    try:
        result = answer(" ".join(sys.argv[1:]))
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        sys.exit(str(error))
    if result.refused_by:
        print(f"I can't answer that from these documents ({result.refused_by}). Closest pages:")
        print("\n".join(f"  {h.chunk.cite}" for h in result.hits))
        return
    print(result)


if __name__ == "__main__":
    main()
