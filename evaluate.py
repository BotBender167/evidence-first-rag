"""Compare the search setups, then plain RAG against the evidence-first version.

python evaluate.py retrieval   about a minute
python evaluate.py judge       checks the judge model against known right and wrong pairs
python evaluate.py answers     several minutes: runs the local model on every question

Add "dev" to use the development questions, which is where every setting was chosen.
"""

import csv
import json
import re
import sys
from statistics import mean

from answer import MIN_SCORE, answer, unknown_codes
from judge import supports
from rag import ROOT, load_chunks, load_pages, search

RESULTS = ROOT / "results"
MODES = ("bm25", "dense", "hybrid", "rerank")
SYSTEMS = {"plain RAG": {"mode": "dense", "min_score": None},
           "no cut-off": {"mode": "rerank", "min_score": float("-inf")},  # code check only
           "evidence-first": {"mode": "rerank", "min_score": MIN_SCORE}}


def squash(text: str) -> str:
    return re.sub(r"[\s\-]+", "", text.lower())


def load_questions(split: str) -> list[dict]:
    """Gold pages are not typed by hand: they are the pages where the evidence quote appears."""
    pages = {key: squash(text) for key, text in load_pages().items()}
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    return [{**q, "gold": {key for key, text in pages.items() if any(squash(e) in text for e in q["evidence"])}}
            for q in questions if q["split"] == split]


def answerable(q: dict) -> bool:
    return q["type"] != "unanswerable"


def gold_rank(q: dict, hits: list) -> int | None:
    return next((n for n, h in enumerate(hits, 1) if (h.chunk.doc, h.chunk.page) in q["gold"]), None)


def pick_threshold(scored: list[tuple[float, bool]]) -> float:
    """Cut-off with the best balanced accuracy: answer the answerable, refuse the rest."""
    values = sorted({s for s, _ in scored})
    cuts = [values[0] - 1] + [(a + b) / 2 for a, b in zip(values, values[1:])]
    return max(cuts, key=lambda cut: mean(s >= cut for s, ok in scored if ok) + mean(s < cut for s, ok in scored if not ok))


def score_mode(mode: str, split: str) -> dict:
    """Questions naming a code that does not exist are refused earlier, so they do not affect the cut-off."""
    runs = [(q, search(q["question"], mode)) for q in load_questions(split)]
    ranks = {q["id"]: gold_rank(q, hits) for q, hits in runs if answerable(q)}
    return {"ranks": ranks, "top": [(hits[0].score, answerable(q)) for q, hits in runs if not unknown_codes(q["question"])],
            "hit1": mean(r == 1 for r in ranks.values()), "hit4": mean(r is not None for r in ranks.values()),
            "mrr": mean(1 / r if r else 0 for r in ranks.values())}


def retrieval(split: str = "test") -> dict:
    report = {}
    for mode in MODES:
        cut = pick_threshold(score_mode(mode, "dev")["top"])
        run = score_mode(mode, split)
        top = run["top"]
        report[mode] = {"hit@1": run["hit1"], "hit@4": run["hit4"], "mrr": run["mrr"], "threshold": cut,
                        "answered_when_answerable": mean(s >= cut for s, ok in top if ok),
                        "refused_when_unanswerable": mean(s < cut for s, ok in top if not ok),
                        "missed": [i for i, r in run["ranks"].items() if r is None]}
    return report


def judge_check() -> dict:
    """Is the judge any good? A quote should be supported by its own passage and not by another question's."""
    questions = [q for q in load_questions("dev") + load_questions("test") if answerable(q)]
    pairs = [(quote, next(c.text for c in sorted(load_chunks(), key=lambda c: squash(quote) not in squash(c.text))
                          if (c.doc, c.page) in q["gold"])) for q in questions for quote in q["evidence"][:1]]
    wrong = [(quote, pairs[(i + shift) % len(pairs)][1]) for i, (quote, _) in enumerate(pairs) for shift in (1, 7)]
    return {"right_passages_accepted": mean(supports(passage, quote) for quote, passage in pairs),
            "wrong_passages_accepted": mean(supports(passage, quote) for quote, passage in wrong),
            "pairs": [len(pairs), len(wrong)]}


def run_system(name: str, q: dict) -> dict:
    result = answer(q["question"], **SYSTEMS[name])
    passages = [h.chunk.text for h in result.hits]
    return {"system": name, "id": q["id"], "type": q["type"], "question": q["question"],
            "refused_by": result.refused_by, "answer": str(result),
            "sentences": len(result.sentences),
            "supported": sum(any(supports(p, s.text) for p in passages) for s in result.sentences),
            "cited_support": sum(supports(s.source.text, s.text) for s in result.sentences),
            "gold_page_cited": any((s.source.doc, s.source.page) in q["gold"] for s in result.sentences),
            "human_label": ""}


def summarise(rows: list[dict]) -> dict:
    can = [r for r in rows if r["type"] != "unanswerable"]
    cannot = [r for r in rows if r["type"] == "unanswerable"]
    total = sum(r["sentences"] for r in rows)
    return {"answered_when_answerable": mean(not r["refused_by"] for r in can),
            "refused_when_unanswerable": mean(bool(r["refused_by"]) for r in cannot),
            "answered_with_gold_page": mean(r["gold_page_cited"] for r in can),
            "faithfulness": sum(r["supported"] for r in rows) / max(total, 1),
            "citation_support": sum(r["cited_support"] for r in rows) / max(total, 1), "sentences": total}


def answers(split: str = "test") -> dict:
    """Rows are saved as they are made, so a stopped run carries on where it left off."""
    log = RESULTS / f"answers-{split}.jsonl"
    done = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    seen = {(r["system"], r["id"]) for r in done}
    with log.open("a", encoding="utf-8") as out:
        for name in SYSTEMS:
            for q in load_questions(split):
                if (name, q["id"]) in seen:
                    continue
                row = run_system(name, q)
                done = [*done, row]
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
    with (RESULTS / f"answers-{split}.csv").open("w", newline="", encoding="utf-8-sig") as sheet:
        writer = csv.DictWriter(sheet, done[0])
        writer.writeheader()
        writer.writerows(done)
    return {name: summarise([r for r in done if r["system"] == name]) for name in SYSTEMS}


def main() -> None:
    stage, split = (sys.argv[1:] + ["", "test"])[0], (sys.argv[2:] + ["test"])[0]
    stages = {"retrieval": retrieval, "answers": answers, "judge": lambda _: judge_check()}
    if stage not in stages or split not in {"dev", "test"}:
        sys.exit("Usage: python evaluate.py retrieval|answers|judge [dev|test]")
    RESULTS.mkdir(exist_ok=True)
    report = json.dumps(stages[stage](split), indent=1, default=float)
    (RESULTS / f"{stage}-{split}.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
