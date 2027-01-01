"""Lyrics -> 384 numbers with a frozen Sentence-BERT model (nothing is trained here)."""
from __future__ import annotations

import functools

import numpy as np

from src.contracts import LyricsResult

# For English-only lyrics, use "sentence-transformers/all-MiniLM-L6-v2" instead.
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM = 384


@functools.lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def _split(text, tokenizer, limit):
    """Cut long lyrics into pieces the model can read. Returns (pieces, token counts)."""
    spans = tokenizer(text, add_special_tokens=False,
                      return_offsets_mapping=True)["offset_mapping"]
    groups = [spans[i:i + limit] for i in range(0, len(spans), limit)]
    return [text[g[0][0]:g[-1][1]] for g in groups], [len(g) for g in groups]


def embed_lyrics(r: LyricsResult) -> tuple[np.ndarray, bool]:
    """Returns (vector, has_lyrics). Missing lyrics give a zero vector."""
    text = r.lyrics_text.strip()
    if r.status in ("empty", "failed") or not text:
        return np.zeros(DIM, dtype=np.float32), False
    model = _load_model()
    pieces, sizes = _split(text, model.tokenizer, model.max_seq_length - 2)
    if not pieces:
        return np.zeros(DIM, dtype=np.float32), False
    vectors = model.encode(pieces, convert_to_numpy=True)
    return np.average(vectors, axis=0, weights=sizes).astype(np.float32), True