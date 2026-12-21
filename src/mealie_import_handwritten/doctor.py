"""Check that everything the importer depends on is ready."""

from collections.abc import Iterator
from dataclasses import dataclass

import httpx
import ollama

from .config import Settings
from .images import is_photo


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def check_ollama(settings: Settings) -> Check:
    model = settings.ollama_model
    try:
        shown = ollama.Client(host=settings.ollama_host, timeout=15).show(model)
    except ollama.ResponseError as error:
        if error.status_code == 404:
            return Check("Ollama", False, f"model missing; run: ollama pull {model}")
        return Check("Ollama", False, str(error))
    except (ConnectionError, httpx.HTTPError):
        return Check("Ollama", False, f"no answer at {settings.ollama_host}; is it running?")
    if "vision" not in (shown.capabilities or []):
        return Check("Ollama", False, f"{model} cannot read images")
    return Check("Ollama", True, f"{model} is ready")


def check_mealie(settings: Settings) -> Check:
    if not settings.mealie_url or not settings.mealie_api_token:
        return Check("Mealie", False, "set MEALIE_URL and MEALIE_API_TOKEN in .env")
    token = settings.mealie_api_token.get_secret_value()
    try:
        reply = httpx.get(
            f"{settings.mealie_url}/api/users/self",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
    except httpx.HTTPError as error:
        return Check("Mealie", False, f"no answer at {settings.mealie_url} ({error})")
    if reply.status_code == 401:
        return Check("Mealie", False, "the API token was rejected")
    try:
        reply.raise_for_status()
        username = reply.json()["username"]
    except (httpx.HTTPStatusError, ValueError, KeyError, TypeError):
        return Check(
            "Mealie", False, f"unexpected reply (HTTP {reply.status_code}); is the URL right?"
        )
    return Check("Mealie", True, f"signed in as {username}")


def run_checks(settings: Settings) -> Iterator[Check]:
    settings.create_folders()
    count = sum(is_photo(path) for path in settings.inbox.rglob("*"))
    yield Check("Photo folder", True, f"{settings.inbox} ({count} photos)")
    yield check_ollama(settings)
    yield check_mealie(settings)
