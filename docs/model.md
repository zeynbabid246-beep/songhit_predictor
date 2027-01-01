# Model notes (Person C)

## Model check (Day 1)

Run with `python -m src.ml.check_models`. Python 3.11, CPU.

| Model | Used for | Input | Output size | Licence |
|---|---|---|---|---|
| MERT-v1-95M | Audio | 24,000 Hz | 768 per layer, 13 layers | CC BY-NC 4.0 (non-commercial) |
| all-MiniLM-L6-v2 | Lyrics (English) | limit 256 | 384 | Apache 2.0 |
| paraphrase-multilingual-MiniLM-L12-v2 | Lyrics (multilingual) | limit 128 | 384 | Apache 2.0 |

Timing: one MERT embedding took 19.7 s (one song, on CPU).

## Audio embedding (`src/audio/embedding.py`)

- Mono, 24 kHz, middle 30 seconds (audio under 5 seconds is rejected).
- Cut into 5-second windows.
- Averaged over time, windows and layers, giving 768 numbers.
- Frozen model, no training.

## Lyrics embedding (`src/ml/lyrics_embedding.py`)

- Current model: paraphrase-multilingual-MiniLM-L12-v2, frozen.
- Long lyrics are split into pieces, then averaged by length.
- `empty` or `failed` lyrics give a zero vector and `has_lyrics=False`.
- `uncertain` lyrics are embedded, and should be reported separately.

## Still open

- Clip length: 30 s is a working choice until the team records it in `decisions.md`.
- SBERT choice: confirm from the language counts in the dataset.
- MERT revision is not pinned yet (`REVISION = None`).
- Classifier and `predict()` are not written yet.