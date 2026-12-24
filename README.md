# Evidence-First RAG

A small question-answering system over two NIST documents on AI risk. It cites the page behind every sentence, refuses when the evidence is weak, and comes with an evaluation that shows where it still fails.

Everything runs locally on a laptop CPU. No API keys.

```
$ python answer.py "What are the three major categories of AI bias?"
The three major categories of AI bias are systemic, computational and statistical, and human-cognitive. [AI RMF p.23]

$ python answer.py "What does GOVERN 7.2 require?"
I can't answer that from these documents (unknown code). Closest pages:
  ...
```

GOVERN 7.2 does not exist. Plain RAG invents an answer for it.

## Results

36 held-out questions: 27 that the documents answer and 9 that they don't. Same local model (`qwen2.5:1.5b`) and same prompt in every column.

| | Plain RAG | + better search and code check | + score cut-off (default) |
|---|---|---|---|
| Correct page cited, of 27 | 20 | **26** | 18 |
| Correctly refused, of 9 | 3 | 6 | **8** |
| Sentences supported by the retrieved text | 18 of 40 (45%) | 21 of 31 (68%) | **16 of 20 (80%)** |
| Answerable questions attempted, of 27 | 27 | 27 | 18 |

The last column answers fewer questions, so its 80% is not a like-for-like comparison. On the 18 questions it did answer, support was 15 of 19 sentences, against 12 of 21 for plain RAG on the same questions.

**Search only**

| | Right page ranked first | Right page in top 4 | MRR |
|---|---|---|---|
| BM25 | 15 of 27 | 23 of 27 | 0.69 |
| Dense vectors | 16 of 27 | 21 of 27 | 0.65 |
| Hybrid (RRF) | 15 of 27 | 20 of 27 | 0.65 |
| Hybrid + reranker | **19 of 27** | **26 of 27** | **0.81** |

Fusion alone did not help here. The gain came from the reranker.

## What I learned

**The cut-off punishes everyday wording.** It refused 9 of the 11 questions phrased in plain language, such as "Has a fake picture ever moved the stock market?", even though search had found the right page for 8 of those 9. The reranker gives low scores when a question shares few words with the text. The cut-off was picked on only 16 development questions, and I did not change it after seeing the test results.

**A correct citation does not mean a correct answer.** Asked which concept explains *why* a decision was made, every version said "explainability" and cited the right page. That page says the answer is interpretability.

**Check the judge before trusting it.** The first model I used to score support also accepted about half of the wrong pages. The current one accepts 84% of correct passages and 5% of wrong ones.

## How it works

1. **Split.** Each PDF page becomes passages of about 160 words. A passage never crosses a page, so a citation points at one page.
2. **Search.** BM25 finds exact terms such as `GV-1.3-007`. Dense vectors find similar meaning. Reciprocal rank fusion merges both lists.
3. **Rerank.** A cross-encoder rescores the top 20 and keeps 4.
4. **Check the evidence.** Refuse if the question names a code that isn't in the documents, or if the best score is below the cut-off.
5. **Answer.** The model sees only those 4 passages and may also refuse.
6. **Cite.** Each sentence is linked to the passage that matches it best. The code does this because the small model often forgot to cite.

## Run it

Needs Python 3.12 and [Ollama](https://ollama.com).

```
pip install -r requirements.txt
ollama pull qwen2.5:1.5b
python answer.py "When should an organization stop using an AI system?"
```

The first run downloads the search models.

```
pytest                          # fast checks, no Ollama needed
python evaluate.py retrieval    # search table
python evaluate.py judge        # how reliable the judge is
python evaluate.py answers      # answer table, about 15 minutes on a laptop
```

Every answer is saved in [results/answers-test.csv](results/answers-test.csv), with an empty `human_label` column for manual review. Scores can shift slightly between runs.

## Limits

- The question set is small, so a difference of one or two questions means little.
- The questions were drafted with an AI assistant. A script confirms that each answer's evidence quote is in the PDF, but no person has reviewed the set yet.
- Support is scored by a small language inference model, not by people. It rejects some sentences copied almost word for word from the source.
- "Correct page cited" does not check that the answer itself is correct.
- Two documents and one small model. Other documents will need a new cut-off.

## Papers behind the design

- [Ragas](https://arxiv.org/abs/2309.15217): faithfulness as the share of statements the retrieved text supports.
- [ALCE](https://arxiv.org/abs/2305.14627): checking with an inference model whether a cited passage supports its sentence.
- [RAGTruth](https://arxiv.org/abs/2401.00396): separating unsupported additions from contradictions of the source.

## Credits

Built with AI coding assistance. Code is under the MIT licence.

Documents: [NIST AI 100-1](https://doi.org/10.6028/NIST.AI.100-1) (AI Risk Management Framework) and [NIST AI 600-1](https://doi.org/10.6028/NIST.AI.600-1) (Generative AI Profile), published by the US National Institute of Standards and Technology. NIST does not endorse this project.
