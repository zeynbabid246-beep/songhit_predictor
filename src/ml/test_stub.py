from src.ml.stubs import extract_lyrics


def test_stub_returns_available():
    assert extract_lyrics("any.wav").status == "available"
