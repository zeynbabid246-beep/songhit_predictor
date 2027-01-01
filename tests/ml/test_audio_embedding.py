import numpy as np
import pytest
import soundfile as sf

from src.audio.embedding import DIM, SR, embed_audio, load_audio


def make_noise(path, seconds):
    sf.write(path, np.random.default_rng(0).normal(0, 0.1, SR * seconds), SR)
    return str(path)


def test_long_audio_is_cropped_to_30_seconds(tmp_path):
    assert len(load_audio(make_noise(tmp_path / "a.wav", 40))) == 30 * SR


def test_short_audio_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_audio(make_noise(tmp_path / "a.wav", 2))


@pytest.mark.slow
def test_embedding_shape_and_repeat(tmp_path):
    path = make_noise(tmp_path / "a.wav", 10)
    a = embed_audio(path)
    assert a.shape == (DIM,) and np.isfinite(a).all()
    assert np.allclose(a, embed_audio(path))