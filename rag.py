"""Search over the two NIST PDFs: page-aware chunks, BM25, dense vectors, RRF, reranking."""

import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).parent
CACHE = Path(os.environ.get("RAG_CACHE", ROOT / ".cache"))
DOCS = {"nist-ai-100-1": "AI RMF", "nist-ai-600-1": "GenAI Profile"}
CONTENTS_PAGES = {("nist-ai-100-1", 4), ("nist-ai-100-1", 5), ("nist-ai-600-1", 4)}  # tables of contents, not evidence

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
CHUNK_WORDS, OVERLAP_WORDS = 160, 30
RRF_K = 60
CANDIDATES = 20  # how many fused results the reranker sees
TOP_K = 4  # how many passages the answer may use

CODE = r"[a-z]{2}-\d+\.\d+-\d+|\d+(?:\.\d+)+"  # GV-1.3-007, 2.12


@dataclass(frozen=True)
class Chunk:
    doc: str
    page: int  # page number as shown by a PDF viewer
    text: str

    @property
    def cite(self) -> str:
        return f"{DOCS[self.doc]} p.{self.page}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


LINE_BREAK = r"([A-Za-z]+)-[ ]*\n\s*([a-z]+)"  # "mul-" at a line end, "tiple" on the next


def whole_words(raw: str) -> frozenset[str]:
    """Words that appear unbroken, used to tell 'mul-tiple' from 'third-party'."""
    return frozenset(re.findall(r"[a-z]+", re.sub(LINE_BREAK, " ", unicodedata.normalize("NFKC", raw)).lower()))


def clean_page(raw: str, vocab: frozenset[str] | None = None) -> str:
    """Drop headers and page numbers, undo ligatures and words split across lines."""
    known = whole_words(raw) if vocab is None else vocab
    text = unicodedata.normalize("NFKC", raw).replace("\u2019", "'")
    text = re.sub(r"NIST AI 100-1 AI RMF 1\.0|^\s*(Page )?\d+\s*$|Continued on next page|Categories Subcategories",
                  " ", text, flags=re.M)

    def join(match: re.Match) -> str:
        left, right = match.groups()
        is_compound = {left.lower(), right} <= known and (left + right).lower() not in known
        return f"{left}-{right}" if is_compound else left + right

    return re.sub(r"\s+", " ", re.sub(LINE_BREAK, join, text)).strip()


def split_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text] if words else []
    step = size - overlap
    starts = range(0, len(words) - overlap, step)
    return [" ".join(words[s:s + size]) for s in starts]


@lru_cache
def load_pages() -> dict[tuple[str, int], str]:
    pages = {}
    for doc in DOCS:
        path = ROOT / "data" / f"{doc}.pdf"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. See the README for the download link.")
        raw = [page.extract_text() for page in PdfReader(path).pages]
        vocab = whole_words("\n".join(raw))
        for number, text in enumerate(raw, start=1):
            if (doc, number) not in CONTENTS_PAGES:
                pages[(doc, number)] = clean_page(text, vocab)
    return pages


@lru_cache
def load_chunks() -> tuple[Chunk, ...]:
    """Chunks never cross a page, so a citation always points at one page."""
    return tuple(Chunk(doc, page, part) for (doc, page), text in load_pages().items() for part in split_words(text))


def tokenize(text: str) -> list[str]:
    """Keep codes such as 'GV-1.3-007' and '2.12' whole, so BM25 can match them exactly."""
    return re.findall(rf"{CODE}|[a-z0-9]+", text.lower())


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank)."""
    ids = {i for ranking in rankings for i in ranking}
    scores = {i: sum(1 / (k + r.index(i) + 1) for r in rankings if i in r) for i in ids}
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


@lru_cache
def _bm25() -> BM25Okapi:
    return BM25Okapi([tokenize(c.text) for c in load_chunks()])


@lru_cache
def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(EMBED_MODEL, cache_dir=str(CACHE))


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(RERANK_MODEL, cache_dir=str(CACHE))


def relevance(query: str, texts: list[str]) -> list[float]:
    return [float(s) for s in _reranker().rerank(query, texts)]


@lru_cache
def _vectors() -> np.ndarray:
    texts = [c.text for c in load_chunks()]
    key = hashlib.sha256((EMBED_MODEL + "\0".join(texts)).encode()).hexdigest()[:16]
    path = CACHE / f"vectors-{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = np.array(list(_embedder().passage_embed(texts)))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def _top(scores: np.ndarray, n: int) -> list[tuple[int, float]]:
    order = np.argsort(-scores, kind="stable")[:n]
    return [(int(i), float(scores[i])) for i in order]


def search(question: str, mode: str = "rerank", k: int = TOP_K) -> list[Hit]:
    """mode: 'bm25', 'dense', 'hybrid' (RRF of both) or 'rerank' (hybrid + cross-encoder)."""
    if not question.strip():
        raise ValueError("The question is empty.")
    if mode not in {"bm25", "dense", "hybrid", "rerank"}:
        raise ValueError(f"Unknown search mode: {mode}")
    chunks = load_chunks()
    keyword = [] if mode == "dense" else _top(_bm25().get_scores(tokenize(question)), CANDIDATES)
    dense = [] if mode == "bm25" else _top(_vectors() @ next(iter(_embedder().query_embed(question))), CANDIDATES)
    if mode in {"bm25", "dense"}:
        ranked = keyword or dense
    else:
        ranked = rrf([[i for i, _ in keyword], [i for i, _ in dense]])[:CANDIDATES]
    if mode == "rerank":
        scores = relevance(question, [chunks[i].text for i, _ in ranked])
        ranked = sorted(((i, s) for (i, _), s in zip(ranked, scores)), key=lambda x: -x[1])
    return [Hit(chunks[i], score) for i, score in ranked[:k]]
