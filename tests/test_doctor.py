import httpx
import pytest

from mealie_import_handwritten import doctor
from mealie_import_handwritten.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        recipe_workdir=tmp_path,
        mealie_url="http://mealie.test",
        mealie_api_token="secret-token",
    )


def reply_with(monkeypatch, status, **content):
    def get(url, headers, timeout):
        assert url == "http://mealie.test/api/users/self"
        assert headers == {"Authorization": "Bearer secret-token"}
        return httpx.Response(status, request=httpx.Request("GET", url), **content)

    monkeypatch.setattr(doctor.httpx, "get", get)


def test_mealie_signed_in(monkeypatch, settings):
    reply_with(monkeypatch, 200, json={"username": "cook"})
    assert doctor.check_mealie(settings).detail == "signed in as cook"


@pytest.mark.parametrize(
    ("status", "content", "expected"),
    [
        (401, {"json": {}}, "rejected"),
        (500, {"text": "oops"}, "unexpected"),
        (200, {"text": "<html>"}, "unexpected"),
    ],
)
def test_mealie_problems(monkeypatch, settings, status, content, expected):
    reply_with(monkeypatch, status, **content)
    check = doctor.check_mealie(settings)
    assert not check.ok and expected in check.detail
    assert "secret-token" not in check.detail
