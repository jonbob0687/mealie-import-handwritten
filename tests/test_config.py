import pytest
from pydantic import ValidationError

from mealie_import_handwritten.config import Settings, check_local_model


def make(**values):
    return Settings(_env_file=None, **values)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (
        "RECIPE_WORKDIR",
        "MEALIE_URL",
        "MEALIE_API_TOKEN",
        "OLLAMA_HOST",
        "OLLAMA_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_refuses_workdir_inside_a_git_repo(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValidationError, match="outside any git repository"):
        make(recipe_workdir=tmp_path / "photos")


def test_creates_folders(tmp_path):
    settings = make(recipe_workdir=tmp_path / "photos")
    settings.create_folders()
    assert settings.work.is_dir() and settings.bench.is_dir()


def test_photos_leave_out_working_files(tmp_path):
    for name in ("b.jpg", "a.HEIC", "pie/1.png", "work/crop.jpg", "bench/x.jpg", "notes.txt"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    found = make(recipe_workdir=tmp_path).photos()
    assert {path.relative_to(tmp_path).as_posix() for path in found} == {
        "b.jpg",
        "a.HEIC",
        "pie/1.png",
    }


def test_explains_backslashes_in_double_quotes(tmp_path):
    env = tmp_path / ".env"
    env.write_text('RECIPE_WORKDIR="C:\\tmp\\recipes"\n')
    with pytest.raises(ValidationError, match="single quotes"):
        Settings(_env_file=env)
    env.write_text("RECIPE_WORKDIR='C:\\tmp\\recipes'\n")
    assert Settings(_env_file=env).recipe_workdir.name.endswith("recipes")


def test_token_is_not_shown(tmp_path):
    settings = make(recipe_workdir=tmp_path, mealie_api_token="hunter2")
    assert "hunter2" not in repr(settings)


@pytest.mark.parametrize("name", ["gemma4:cloud", "gemma4:31b-cloud"])
def test_refuses_cloud_models(name):
    with pytest.raises(ValueError, match="cloud"):
        check_local_model(name)


@pytest.mark.parametrize("host", ["https://ollama.com", "ollama.com", "https://api.ollama.com/v1"])
def test_refuses_hosted_ollama(tmp_path, host):
    with pytest.raises(ValidationError, match="your own Ollama"):
        make(recipe_workdir=tmp_path, ollama_host=host)


def test_url_is_checked_and_trimmed(tmp_path):
    settings = make(recipe_workdir=tmp_path, mealie_url="http://nas:9925/")
    assert settings.mealie_url == "http://nas:9925"
    with pytest.raises(ValidationError, match="http"):
        make(recipe_workdir=tmp_path, mealie_url="nas:9925")
