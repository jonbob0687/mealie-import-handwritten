"""Compare models on sample photos.

A text file in RECIPE_WORKDIR/bench with the same name as a photo (pie.txt for pie.jpg) holds the
correct transcription and turns on accuracy scores for it.
"""

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .images import prepare_photo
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


def _tidy(text: str) -> str:
    """Ignore layout, and treat ½ and 1/2 as the same."""
    text = re.sub(r"(?<=\d)(?=[¼-¾⅐-⅞])", " ", text)
    text = unicodedata.normalize("NFKC", text).replace("\u2044", "/")
    return re.sub(r"\s+", " ", text).strip()


def number_errors(truth: str, guess: str) -> int:
    """Count wrong, missing or extra numbers: the mistakes that ruin a recipe."""
    truth_numbers, guess_numbers = (
        re.findall(r"\d+/\d+|\d+(?:\.\d+)?", _tidy(text)) for text in (truth, guess)
    )
    return edit_distance(truth_numbers, guess_numbers)


def error_rates(truth: str, guess: str) -> tuple[float, float]:
    """Character and word error rates. Case counts, because T and t mean different spoons."""
    truth, guess = _tidy(truth), _tidy(guess)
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
    looking: float | None  # None for readings saved before this was recorded
    truncated: bool
    cached: bool
    char_error: float | None
    word_error: float | None
    wrong_numbers: int | None
    text_file: Path


def _fingerprint(photo: Path, max_edge: int) -> str:
    digest = hashlib.sha256(photo.read_bytes())
    digest.update(f"{max_edge}\n{TRANSCRIBE_PROMPT}".encode())
    return digest.hexdigest()


def run_bench(
    photos: Sequence[Path],
    answers: Path,
    out: Path,
    models: Sequence[str],
    transcriber: Callable[[str], Callable[[Path], Transcript]],
    max_edge: int = 1600,
    rerun: bool = False,
) -> Iterator[BenchResult]:
    """Yield one result per model and photo, reusing saved readings when nothing changed."""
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
                    "looking": sum(reading.looking for reading in readings),
                    "truncated": any(reading.truncated for reading in readings),
                    "text": "\n\n".join(reading.text for reading in readings),
                }
                saved.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
                text_file.write_text(data["text"], "utf-8")

            truth = answers / f"{photo.stem}.txt"
            scores = (None, None, None)
            if truth.exists():
                answer = truth.read_text("utf-8-sig")
                scores = (
                    *error_rates(answer, data["text"]),
                    number_errors(answer, data["text"]),
                )
            yield BenchResult(
                photo.name,
                model,
                data["cards"],
                data["seconds"],
                data.get("looking"),
                data["truncated"],
                cached,
                *scores,
                text_file,
            )
