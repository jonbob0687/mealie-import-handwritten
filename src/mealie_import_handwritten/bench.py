"""Compare models on sample photos.

Photos go in RECIPE_WORKDIR/bench. A text file with the same name as a photo (pie.jpg, pie.txt)
holds the correct transcription and turns on accuracy scores for it.
"""

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .images import is_photo, prepare_photo
from .recognize import TRANSCRIBE_PROMPT, Transcript


def edit_distance(a: Sequence, b: Sequence) -> int:
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (item_a != item_b))
            )
        previous = current
    return previous[-1]


def error_rates(truth: str, guess: str) -> tuple[float, float]:
    """Character and word error rates. Case counts, because T and t mean different spoons."""
    truth, guess = (re.sub(r"\s+", " ", text).strip() for text in (truth, guess))
    if not truth:
        raise ValueError("the correct transcription is empty")
    truth_words, guess_words = truth.split(), guess.split()
    return (
        edit_distance(truth, guess) / len(truth),
        edit_distance(truth_words, guess_words) / len(truth_words),
    )


@dataclass(frozen=True)
class BenchResult:
    photo: str
    model: str
    cards: int
    seconds: float
    truncated: bool
    cached: bool
    char_error: float | None
    word_error: float | None
    text_file: Path


def _fingerprint(photo: Path, max_edge: int) -> str:
    digest = hashlib.sha256(photo.read_bytes())
    digest.update(f"{max_edge}\n{TRANSCRIBE_PROMPT}".encode())
    return digest.hexdigest()


def run_bench(
    samples: Path,
    out: Path,
    models: Sequence[str],
    transcriber: Callable[[str], Callable[[Path], Transcript]],
    max_edge: int = 1600,
    rerun: bool = False,
    match: str = "",
) -> Iterator[BenchResult]:
    """Yield one result per model and photo, reusing saved readings when nothing changed."""
    photos = sorted(path for path in samples.iterdir() if is_photo(path) and match in path.name)
    for model in models:
        # One model at a time, so Ollama does not keep reloading them.
        transcribe = transcriber(model)
        folder = out / re.sub(r"[^\w.-]+", "_", model)
        folder.mkdir(parents=True, exist_ok=True)
        for photo in photos:
            saved = folder / f"{photo.name}.json"
            text_file = folder / f"{photo.name}.txt"
            key = _fingerprint(photo, max_edge)
            data = json.loads(saved.read_text("utf-8")) if saved.exists() else {}
            cached = data.get("key") == key and not rerun
            if not cached:
                cards = prepare_photo(photo, out / "cards" / photo.name, max_edge)
                readings = [transcribe(card) for card in cards]
                data = {
                    "key": key,
                    "cards": len(cards),
                    "seconds": sum(reading.seconds for reading in readings),
                    "truncated": any(reading.truncated for reading in readings),
                    "text": "\n\n".join(reading.text for reading in readings),
                }
                saved.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
                text_file.write_text(data["text"], "utf-8")

            truth = photo.with_suffix(".txt")
            rates = (None, None)
            if truth.exists():
                rates = error_rates(truth.read_text("utf-8-sig"), data["text"])
            yield BenchResult(
                photo.name,
                model,
                data["cards"],
                data["seconds"],
                data["truncated"],
                cached,
                *rates,
                text_file,
            )
