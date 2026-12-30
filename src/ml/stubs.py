from src.contracts import LyricsResult


def extract_lyrics(audio_file: str) -> LyricsResult:
    return LyricsResult(lyrics_text="placeholder lyrics", status="available", language="en")