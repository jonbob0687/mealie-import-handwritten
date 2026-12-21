"""Read handwriting with a vision model served by Ollama."""

import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from ollama import Client
from pydantic import BaseModel

from .config import check_local_model


def load_prompt(name: str) -> str:
    return (files(__package__) / "prompts" / name).read_text("utf-8").strip()


TRANSCRIBE_PROMPT = load_prompt("transcribe.txt")
_OPTIONS = {"temperature": 0, "num_ctx": 8192}  # shared, or Ollama reloads the model in between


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
            options=_OPTIONS | {"num_predict": 2048},
        )
        return Transcript(
            text=(reply.message.content or "").strip(),
            seconds=time.perf_counter() - started,
            looking=(reply.prompt_eval_duration or 0) / 1e9,
            truncated=reply.done_reason == "length",
        )

    def ask(self, prompt: str, schema: type[BaseModel]) -> str:
        """Ask about text and return JSON shaped like schema. It can be invalid if cut short."""
        reply = self._client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            think=False,
            format=schema.model_json_schema(),
            options=_OPTIONS | {"num_predict": 4096},
        )
        return reply.message.content or ""
