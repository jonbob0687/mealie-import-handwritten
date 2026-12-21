"""Create recipes in Mealie. Existing recipes are never changed."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from .conventions import parse_quantity
from .foods import Foods
from .structure import Draft, Organized

TAGS = ("handwritten", "needs-review")


class MealieError(Exception):
    pass


class Mealie:
    def __init__(self, url: str, token: str, transport: httpx.BaseTransport | None = None):
        self._http = httpx.Client(
            base_url=url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=60,
            transport=transport,
        )

    def _call(self, method: str, path: str, **options: Any) -> Any:
        try:
            reply = self._http.request(method, path, **options)
        except httpx.HTTPError as error:
            raise MealieError(f"no answer from Mealie ({error})") from error
        if reply.status_code == 403:
            raise MealieError(f"your Mealie user is not allowed to {method} {path}")
        if reply.status_code == 413:
            raise MealieError(f"{method} {path}: the server or its proxy says the file is too big")
        if not reply.is_success:
            raise MealieError(
                f"{method} {path} failed: HTTP {reply.status_code} {reply.text[:300]}"
            )
        try:
            return reply.json()
        except ValueError as error:
            raise MealieError(f"{method} {path} did not return JSON; is the URL right?") from error

    def tags(self) -> list[dict]:
        """Return the import tags, creating any that do not exist."""
        known = self._call("GET", "/api/organizers/tags", params={"perPage": -1})["items"]
        by_name = {tag["name"].lower(): tag for tag in known}
        return [
            by_name.get(name) or self._call("POST", "/api/organizers/tags", json={"name": name})
            for name in TAGS
        ]

    def units(self) -> dict[str, dict]:
        """Return Mealie's own units by every name they go by."""
        found: dict[str, dict] = {}
        for unit in self._call("GET", "/api/units", params={"perPage": -1})["items"]:
            names = [unit.get(k) for k in ("name", "pluralName", "abbreviation")]
            names += [alias["name"] for alias in unit.get("aliases") or []]
            for name in names:
                if name:
                    found.setdefault(name.lower(), unit)
        return found

    def foods(self) -> Foods:
        return Foods(self._call("GET", "/api/foods", params={"perPage": -1})["items"])

    def exists(self, slug: str) -> bool:
        try:
            reply = self._http.get(f"/api/recipes/{slug}")
        except httpx.HTTPError as error:
            raise MealieError(f"no answer from Mealie ({error})") from error
        if reply.status_code == 404:
            return False
        if not reply.is_success:
            raise MealieError(f"could not look up {slug}: HTTP {reply.status_code}")
        return True

    def create(self, name: str) -> str:
        return self._call("POST", "/api/recipes", json={"name": name})

    def fill(self, slug: str, content: dict) -> None:
        settings = self._call("GET", f"/api/recipes/{slug}").get("settings") or {}
        content = content | {"settings": settings | {"showAssets": True}}
        self._call("PATCH", f"/api/recipes/{slug}", json=content)

    def set_cover(self, slug: str, image: Path) -> None:
        self._call(
            "PUT",
            f"/api/recipes/{slug}/image",
            data={"extension": "jpg"},
            files={"image": (image.name, image.read_bytes(), "image/jpeg")},
        )

    def attach(self, slug: str, name: str, image: Path) -> None:
        self._call(
            "POST",
            f"/api/recipes/{slug}/assets",
            data={"name": name, "icon": "mdi-file-image", "extension": "jpg"},
            files={"file": (image.name, image.read_bytes(), "image/jpeg")},
        )


def ingredient(text: str, units: dict[str, dict], foods: Foods) -> dict:
    """Use Mealie's amount, unit and food fields when the line is clear. Otherwise keep the text."""

    def with_food(line: dict) -> dict:
        found = foods.match(line["note"])
        return line | {"food": found.food, "note": found.note} if found else line

    as_text = {"quantity": None, "unit": None, "food": None, "note": text, "originalText": text}
    amount = parse_quantity(text)
    if amount is None and not re.search(r"\d|\[\?\]", text):
        return with_food(as_text)  # such as "salt to taste"
    if amount is None or amount.high is not None or "[?]" in text or not amount.rest:
        return as_text
    if amount.unit is None:
        return with_food(as_text | {"quantity": float(amount.low), "note": amount.rest})
    # A bare T or t is not converted, because a misread capital changes the amount threefold.
    unit = units.get(amount.unit)
    if amount.bare_t or unit is None:
        return as_text
    return with_food(as_text | {"quantity": float(amount.low), "unit": unit, "note": amount.rest})


def _entries(entries: list, make: Callable[[str], dict]) -> list[dict]:
    made, section = [], ""
    for entry in entries:
        item = make(entry.text.strip())
        if entry.section and entry.section != section:
            item["title"] = entry.section.strip().rstrip(":")
        section = entry.section
        made.append(item)
    return made


def recipe_content(
    draft: Draft,
    recipe: Organized,
    units: dict[str, dict],
    foods: Foods,
    tags: list[dict],
    model: str,
) -> dict:
    """Build the body for Mealie's recipe update."""
    notes = [{"title": "Note", "text": text} for text in recipe.notes if text.strip()]
    if draft.flags:
        notes.append({"title": "Please check", "text": "\n".join(f"- {f}" for f in draft.flags)})
    # Two trailing spaces keep the line breaks in Markdown.
    notes.append({"title": "Original transcription", "text": "  \n".join(draft.lines)})
    servings = recipe.servings.strip()
    digits = "".join(c if c.isdigit() else " " for c in servings).split()
    content = {
        "recipeIngredient": _entries(
            recipe.ingredients, lambda text: ingredient(text, units, foods)
        ),
        "recipeInstructions": _entries(recipe.steps, lambda text: {"text": text}),
        "notes": notes,
        "tags": tags,
        "extras": {"handwritten_import": draft.key, "handwritten_model": model},
        "prepTime": recipe.prep_time.strip() or None,
        "performTime": recipe.cook_time.strip() or None,
        "totalTime": recipe.total_time.strip() or None,
    }
    if len(digits) == 1:
        content["recipeServings"] = int(digits[0])
    elif servings:
        content["recipeYield"] = servings  # a range such as 4-6 stays as written
    return content
