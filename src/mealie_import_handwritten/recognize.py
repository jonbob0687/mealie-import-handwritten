"""Read handwriting with a vision model served by Ollama."""

import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from ollama import Client

from .config import check_local_model

TRANSCRIBE_PROMPT = (files(__package__) / "prompts" / "transcribe.txt").read_text("utf-8").strip()


@dataclass(frozen=True)
class Transcript:
    text: str
    seconds: float
    looking: float  # part of seconds spent taking in the image and prompt
    truncated: bool  # the model hit its output limit, often because it got stuck repeating


class Recognizer:
    def __init__(self, host: str, model: str, timeout: float = 3600):
        self.model = check_local_model(model)
        # Generous timeout: a laptop CPU can need many minutes for one photo.
        self._client = Client(host=host, timeout=timeout)

    def transcribe(self, image: Path) -> Transcript:
        started = time.perf_counter()
        reply = self._client.chat(
            model=self.model,
            messages=[{"role": "user", "content": TRANSCRIBE_PROMPT, "images": [str(image)]}],
            think=False,
            options={"temperature": 0, "num_ctx": 8192, "num_predict": 2048},
        )
        return Transcript(
            text=(reply.message.content or "").strip(),
            seconds=time.perf_counter() - started,
            looking=(reply.prompt_eval_duration or 0) / 1e9,
            truncated=reply.done_reason == "length",
        )
