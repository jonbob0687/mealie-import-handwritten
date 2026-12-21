"""Settings, read from environment variables or a .env file in the current folder."""

from pathlib import Path
from urllib.parse import urlsplit

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .images import is_photo


def check_local_model(name: str) -> str:
    """Reject Ollama models that run on Ollama's servers instead of locally."""
    tag = name.partition(":")[2].lower()
    if tag == "cloud" or tag.endswith("-cloud"):
        raise ValueError(f"{name!r} is a cloud model; this tool only uses local models")
    return name


class Settings(BaseSettings):
    # hide_input_in_errors keeps a mistyped token out of validation messages.
    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore", hide_input_in_errors=True
    )

    recipe_workdir: Path
    mealie_url: str | None = None
    mealie_api_token: SecretStr | None = None
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3-vl:4b-instruct"

    @field_validator("recipe_workdir")
    @classmethod
    def _outside_git(cls, value: Path) -> Path:
        if any(ord(char) < 32 for char in str(value)):
            raise ValueError(
                "contains a control character. Inside double quotes a backslash is special, so "
                "C:\\tmp becomes C:<tab>mp. Use single quotes or forward slashes"
            )
        path = value.expanduser().resolve()
        for folder in (path, *path.parents):
            if (folder / ".git").exists():
                raise ValueError(f"must be outside any git repository, but {folder} is one")
        return path

    @field_validator("mealie_url")
    @classmethod
    def _clean_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if urlsplit(value).scheme not in ("http", "https"):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")

    @field_validator("ollama_host")
    @classmethod
    def _local_host(cls, value: str) -> str:
        host = urlsplit(value if "://" in value else f"http://{value}").hostname or ""
        if host == "ollama.com" or host.endswith(".ollama.com"):
            raise ValueError("must be your own Ollama server, not ollama.com")
        return value

    @field_validator("ollama_model")
    @classmethod
    def _local_model(cls, value: str) -> str:
        return check_local_model(value)

    def photos(self) -> list[Path]:
        """All photos in the folder and its subfolders, leaving out the tool's own folders."""
        own = (self.work, self.bench)
        return sorted(
            path
            for path in self.recipe_workdir.rglob("*")
            if is_photo(path) and not any(path.is_relative_to(folder) for folder in own)
        )

    @property
    def work(self) -> Path:
        return self.recipe_workdir / "work"

    @property
    def bench(self) -> Path:
        return self.recipe_workdir / "bench"

    def create_folders(self) -> None:
        for folder in (self.work, self.bench):
            folder.mkdir(parents=True, exist_ok=True)
