"""Audio file -> 768 numbers with a frozen MERT model (nothing is trained here)."""
from __future__ import annotations

import functools

import librosa
import numpy as np

MODEL_NAME = "m-a-p/MERT-v1-95M"
REVISION = None  # put the commit hash here to pin the exact model version
SR, CLIP_SEC, CHUNK_SEC, DIM = 24000, 30, 5, 768


def load_audio(audio_file: str) -> np.ndarray:
    """Mono 24 kHz, middle 30 seconds."""
    y, _ = librosa.load(audio_file, sr=SR, mono=True)
    if len(y) < CHUNK_SEC * SR:
        raise ValueError("Audio must be at least 5 seconds long.")
    start = max(0, (len(y) - CLIP_SEC * SR) // 2)
    return y[start:start + CLIP_SEC * SR]


@functools.lru_cache(maxsize=1)
def _load_model():
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = {"trust_remote_code": True, "revision": REVISION}
    processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME, **options)
    model = AutoModel.from_pretrained(MODEL_NAME, **options).to(device).eval()
    return processor, model, device


def embed_audio(audio_file: str) -> np.ndarray:
    """Vector of shape (768,), averaged over time, 5 s windows and layers."""
    import torch

    y = load_audio(audio_file)
    size = CHUNK_SEC * SR
    chunks = [y[i:i + size] for i in range(0, len(y) - size + 1, size)]
    processor, model, device = _load_model()
    inputs = processor(chunks, sampling_rate=SR, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    vector = torch.stack(out.hidden_states).mean(dim=(0, 1, 2))
    return vector.cpu().numpy().astype(np.float32)