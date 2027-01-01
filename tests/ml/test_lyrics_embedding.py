import numpy as np
import pytest

from src.contracts import LyricsResult
from src.ml.lyrics_embedding import DIM, embed_lyrics


@pytest.mark.parametrize("status", ["empty", "failed"])
def test_missing_lyrics_give_zero_vector(status):
    vector, has_lyrics = embed_lyrics(LyricsResult(lyrics_text="", status=status))
    assert vector.shape == (DIM,) and not has_lyrics and not vector.any()


@pytest.mark.slow
def test_long_lyrics_repeat_exactly():
    result = LyricsResult(lyrics_text="we dance all night " * 200, status="available")
    a, has_lyrics = embed_lyrics(result)
    b, _ = embed_lyrics(result)
    assert has_lyrics and a.shape == (DIM,) and np.array_equal(a, b)
    assert np.isfinite(a).all()