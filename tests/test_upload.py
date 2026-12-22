import json

import httpx
import pytest
from PIL import Image

from mealie_import_handwritten.config import Settings
from mealie_import_handwritten.foods import Foods
from mealie_import_handwritten.mealie import Mealie, ingredient, recipe_content
from mealie_import_handwritten.pipeline import Recipe, build_recipes, upload
from mealie_import_handwritten.recognize import Transcript
from mealie_import_handwritten.structure import Draft, Organized, Page

CUP = {"id": "u1", "name": "cup", "pluralName": "cups", "abbreviation": "c", "aliases": []}
UNITS = {"cup": CUP, "tablespoon": {"id": "u2", "name": "tablespoon"}}
ORGANIZED = Organized(
    servings="Serves 4-6",
    prep_time="",
    cook_time="1 hr",
    total_time="",
    ingredients=[
        {"section": "Broth:", "text": "2 cups water"},
        {"section": "Broth:", "text": "salt"},
    ],
    steps=[{"section": "", "text": "Boil."}],
    notes=["From Aunt Example"],
)


class FakeServer:
    """Just enough of Mealie to follow an upload."""

    def __init__(self):
        self.recipes, self.tags, self.calls, self.fail = {}, [], [], None

    def __call__(self, request):
        path, method = request.url.path, request.method
        self.calls.append(f"{method} {path}")
        assert request.headers["authorization"] == "Bearer token"
        if self.fail and self.fail in self.calls[-1]:
            return httpx.Response(500, text="broken")
        if path == "/api/organizers/tags":
            if method == "GET":
                return httpx.Response(200, json={"items": self.tags})
            self.tags.append(json.loads(request.content) | {"id": str(len(self.tags))})
            return httpx.Response(201, json=self.tags[-1])
        if path == "/api/units":
            return httpx.Response(200, json={"items": [CUP]})
        if path == "/api/foods":
            return httpx.Response(200, json={"items": [{"id": "f1", "name": "water"}]})
        if path == "/api/recipes":
            slug = json.loads(request.content)["name"].lower()
            self.recipes[slug] = {"settings": {"public": True, "showAssets": False}}
            return httpx.Response(201, json=slug)
        slug = path.split("/")[3]
        if slug not in self.recipes:
            return httpx.Response(404, json={})
        if method == "PATCH":
            self.recipes[slug] |= json.loads(request.content)
        return httpx.Response(200, json=self.recipes[slug])


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def mealie(server):
    return Mealie("http://mealie.test", "token", httpx.MockTransport(server))


@pytest.fixture
def settings(tmp_path):
    for name in ("1.jpg", "2.jpg"):
        Image.new("RGB", (60, 40), "white").save(tmp_path / name)
    return Settings(_env_file=None, recipe_workdir=tmp_path)


def make_recipe(*photos):
    pages = [Page(name, f"hash-{name}", 1, name, "text") for name in photos]
    return Recipe(Draft("key", "Stew", ["2 cups water", "Boil."], pages), ORGANIZED)


def send(settings, mealie, recipe, **options):
    said = []
    return upload(settings, [recipe], mealie, "m", said.append, **options), "\n".join(said)


@pytest.mark.parametrize(
    ("text", "quantity", "unit", "note"),
    [
        ("1½ cups flour", 1.5, "cup", "flour"),
        ("2 TBS oil", 2, "tablespoon", "oil"),
        ("5 eggs", 5, None, "eggs"),
        ("1 T oil", None, None, "1 T oil"),
        ("1 t oil", None, None, "1 t oil"),
        ("6-8 apples", None, None, "6-8 apples"),
        ("1 [?] oil", None, None, "1 [?] oil"),
        ("2 lbs beef", None, None, "2 lbs beef"),  # this Mealie has no such unit
        ("salt", None, None, "salt"),
    ],
)
def test_ingredient(text, quantity, unit, note):
    made = ingredient(text, UNITS, Foods([]))
    assert (made["quantity"], (made["unit"] or {}).get("name"), made["note"]) == (
        quantity,
        unit,
        note,
    )
    assert made["originalText"] == text


def test_recipe_content():
    draft = Draft("key", "Stew", ["a", "b"], flags=["Look here"])
    content = recipe_content(draft, ORGANIZED, UNITS, Foods([]), [], "m")
    assert [i.get("title") for i in content["recipeIngredient"]] == ["Broth", None]
    assert content["recipeYield"] == "Serves 4-6" and "recipeServings" not in content
    assert content["performTime"] == "1 hr" and content["prepTime"] is None
    assert [n["title"] for n in content["notes"]] == [
        "Note",
        "Please check",
        "Original transcription",
    ]


def test_upload_once(server, mealie, settings):
    recipe = make_recipe("1.jpg", "2.jpg")
    assert send(settings, mealie, recipe)[0] == (1, 0)
    stew = server.recipes["stew"]
    first = stew["recipeIngredient"][0]
    assert (first["quantity"], first["unit"]["id"], first["food"]["id"]) == (2, "u1", "f1")
    assert {tag["name"] for tag in stew["tags"]} == {"handwritten", "needs-review"}
    assert stew["settings"] == {"public": True, "showAssets": True}
    assert server.calls.count("POST /api/recipes/stew/assets") == 2

    server.calls.clear()
    assert send(settings, mealie, recipe)[0] == (0, 0)
    assert server.calls == []


def test_interrupted_upload_continues(server, mealie, settings):
    recipe = make_recipe("1.jpg", "2.jpg")
    server.fail = "assets"
    assert send(settings, mealie, recipe)[0] == (0, 1)
    server.fail = None
    assert send(settings, mealie, recipe)[0] == (1, 0)
    assert server.calls.count("POST /api/recipes") == 1


def test_new_page_never_changes_an_uploaded_recipe(server, mealie, settings):
    send(settings, mealie, make_recipe("1.jpg"))
    server.calls.clear()
    result, said = send(settings, mealie, make_recipe("1.jpg", "2.jpg"))
    assert result == (0, 0) and "2.jpg was NOT added" in said and server.calls == []


def test_redo_needs_the_old_recipe_deleted(server, mealie, settings):
    recipe = make_recipe("1.jpg")
    send(settings, mealie, recipe)
    result, said = send(settings, mealie, recipe, redo="stew")
    assert result == (0, 0) and "Delete it there first" in said
    server.recipes.clear()
    assert send(settings, mealie, recipe, redo="stew")[0] == (1, 0)


def test_redo_when_another_recipe_took_the_address(server, mealie, settings):
    first, second = make_recipe("1.jpg"), make_recipe("2.jpg")
    second.draft.key = "other"
    send(settings, mealie, first)
    server.recipes.clear()
    send(settings, mealie, second)
    assert send(settings, mealie, second, redo="stew")[0] == (0, 0)
    assert send(settings, mealie, first, redo="stew")[0] == (1, 0)


def test_readings_are_reused(settings):
    class Model:
        model = "m"
        looked = 0

        def transcribe(self, image):
            self.looked += 1
            return Transcript("Stew\nBoil.", 1, 1, False)

        def ask(self, prompt, schema):
            if "title_lines" in schema.model_fields:
                return '{"title_lines": [1]}'
            return ORGANIZED.model_copy(update={"servings": ""}).model_dump_json()

    model = Model()
    photos = settings.photos()[:1]
    [first] = build_recipes(settings, photos, model, lambda _: None)
    [again] = build_recipes(settings, photos, model, lambda _: None)
    assert model.looked == 1
    assert first.draft.title == "Stew" and again == first
