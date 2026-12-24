"""Does a passage support a sentence? Asked of a small natural language inference model.

The passage is read a few sentences at a time and the best window counts, because
these models are trained on short texts and get unreliable on long ones.
"""

import re
from functools import lru_cache

import numpy as np

from rag import CACHE

NLI_REPO = "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary"
ENTAILMENT = 0  # label order: entailment, not entailment
CUTOFF = 0.8  # picked with `python evaluate.py judge`
WINDOW, STEP = 3, 2  # sentences


@lru_cache
def _model():
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(hf_hub_download(NLI_REPO, "tokenizer.json", cache_dir=CACHE))
    tokenizer.no_padding()
    tokenizer.enable_truncation(512, strategy="only_first")
    path = hf_hub_download(NLI_REPO, "onnx/model.onnx", cache_dir=CACHE)
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    return tokenizer, session, {i.name for i in session.get_inputs()}


def windows(passage: str) -> list[str]:
    parts = re.split(r"(?<=[.;:!?])\s+", passage)
    return [" ".join(parts[i:i + WINDOW]) for i in range(0, max(1, len(parts) - 1), STEP)]


@lru_cache(maxsize=None)
def support_score(passage: str, sentence: str) -> float:
    tokenizer, session, inputs = _model()

    def entailment(window: str) -> float:
        encoded = tokenizer.encode(window, sentence)
        feed = {"input_ids": encoded.ids, "attention_mask": encoded.attention_mask, "token_type_ids": encoded.type_ids}
        logits = session.run(None, {k: np.array([v]) for k, v in feed.items() if k in inputs})[0][0]
        exp = np.exp(logits - logits.max())
        return float(exp[ENTAILMENT] / exp.sum())

    return max(entailment(w) for w in windows(passage))


def supports(passage: str, sentence: str) -> bool:
    return support_score(passage, sentence) >= CUTOFF
