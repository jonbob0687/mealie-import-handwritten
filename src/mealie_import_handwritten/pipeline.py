"""Run photos through every stage: read, split into recipes, sort, upload.

Finished work is saved under RECIPE_WORKDIR/work, so a run can stop at any point and carry on later.
"""

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .images import prepare_photo, shareable_copy
from .mealie import Mealie, MealieError, recipe_content
from .recognize import TRANSCRIBE_PROMPT, Recognizer
from .structure import (
    ORGANIZE_PROMPT,
    SORTING_VERSION,
    TITLES_PROMPT,
    Draft,
    Organized,
    Page,
    check,
    find_titles,
    sort_words,
    split_recipes,
)

MAX_EDGE = 1600
Say = Callable[[str], None]


def _digest(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def _save(path: Path, data: dict) -> None:
    """Replace the file in one step, so a crash cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    temporary.replace(path)


@dataclass
class Recipe:
    draft: Draft
    organized: Organized


class Uploads:
    """Remembers what is already in Mealie."""

    def __init__(self, path: Path):
        self._path = path
        self._records: dict[str, dict] = _load(path)

    def get(self, key: str) -> dict | None:
        return self._records.get(key)

    def all(self) -> list[dict]:
        return list(self._records.values())

    def owns_address(self, key: str) -> bool:
        """False if the recipe was deleted in Mealie and a later one was given its address."""
        slug = self._records[key]["slug"]
        return key == [k for k, record in self._records.items() if record["slug"] == slug][-1]

    def put(self, key: str, record: dict) -> None:
        self._records[key] = record
        _save(self._path, self._records)

    def remove(self, key: str) -> None:
        del self._records[key]
        _save(self._path, self._records)


def read_photo(settings: Settings, photo: Path, model: Recognizer) -> tuple[list[Page], bool]:
    """Return the transcript of each page in a photo, and whether it was saved earlier."""
    photo_hash = hashlib.sha256(photo.read_bytes()).hexdigest()
    saved = settings.work / "readings" / f"{photo_hash[:16]}.json"
    key = _digest(model.model, str(MAX_EDGE), TRANSCRIBE_PROMPT)
    name = photo.relative_to(settings.recipe_workdir).as_posix()
    data = _load(saved)
    known = data.get("key") == key
    if not known:
        images = prepare_photo(photo, settings.work / "pages" / photo_hash[:16], MAX_EDGE)
        cards = []
        for image in images:
            reading = model.transcribe(image)
            cards.append(
                {
                    "image": image.relative_to(settings.recipe_workdir).as_posix(),
                    "text": reading.text,
                    "truncated": reading.truncated,
                }
            )
        data = {"key": key, "photo": name, "cards": cards}
        _save(saved, data)
    pages = [
        Page(name, photo_hash, number, card["image"], card["text"], card["truncated"])
        for number, card in enumerate(data["cards"], start=1)
    ]
    return pages, known


def build_recipes(
    settings: Settings, photos: Sequence[Path], model: Recognizer, say: Say
) -> list[Recipe]:
    """Read every photo and return the recipes found, in order."""
    pages = []
    seen: set[str] = set()
    for number, photo in enumerate(photos, start=1):
        found, known = read_photo(settings, photo, model)
        say(f"[{number}/{len(photos)}] {photo.name}: {'read earlier' if known else 'read'}")
        if found[0].photo_hash in seen:
            say(f"  skipped: {photo.name} is a copy of another photo")
            continue
        seen.add(found[0].photo_hash)
        pages += found

    cache = settings.work / "sorted"
    titled = []
    for page in pages:
        key = _digest(SORTING_VERSION, model.model, TITLES_PROMPT, page.text)
        saved = cache / f"titles-{key[:16]}.json"
        data = _load(saved)
        if not data:
            data = {"titles": find_titles(page, model)}
            _save(saved, data)
        titled.append((page, data["titles"]))

    recipes = []
    for draft in split_recipes(titled):
        key = _digest(
            SORTING_VERSION, model.model, ORGANIZE_PROMPT, draft.title, *draft.lines, *draft.flags
        )
        saved = cache / f"recipe-{key[:16]}.json"
        data = _load(saved)
        if not data:
            answer = sort_words(draft, model)
            data = {"recipe": answer.model_dump() if answer else None}
            _save(saved, data)
        answer = Organized.model_validate(data["recipe"]) if data["recipe"] else None
        recipes.append(Recipe(draft, check(draft, answer)))
    return recipes


def save_previews(settings: Settings, recipes: Sequence[Recipe]) -> Path:
    """Write each recipe as a readable text file, replacing earlier previews."""
    folder = settings.work / "preview"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.txt"):
        old.unlink()
    for number, recipe in enumerate(recipes, start=1):
        draft, organized = recipe.draft, recipe.organized
        lines = [draft.title, f"Photos: {', '.join(page.photo for page in draft.pages)}"]
        for label in ("servings", "prep_time", "cook_time", "total_time"):
            if value := getattr(organized, label):
                lines.append(f"{label}: {value}")
        for heading, entries in (
            ("INGREDIENTS", organized.ingredients),
            ("STEPS", organized.steps),
        ):
            lines += ["", heading]
            section = ""
            for entry in entries:
                if entry.section and entry.section != section:
                    lines.append(f"[{entry.section}]")
                section = entry.section
                lines.append(f"- {entry.text}")
        if organized.notes:
            lines += ["", "NOTES", *(f"- {note}" for note in organized.notes)]
        if draft.flags:
            lines += ["", "PLEASE CHECK", *(f"- {flag}" for flag in draft.flags)]
        name = re.sub(r"[^\w-]+", "-", draft.title).strip("-")[:60]
        (folder / f"{number:03}-{name}.txt").write_text("\n".join(lines) + "\n", "utf-8")
    return folder


def upload(
    settings: Settings,
    recipes: Sequence[Recipe],
    mealie: Mealie,
    model: str,
    say: Say,
    limit: int | None = None,
    redo: str | None = None,
) -> tuple[int, int]:
    """Upload recipes that are not in Mealie yet. Returns how many were uploaded and failed."""
    uploads = Uploads(settings.work / "uploads.json")
    tags = units = foods = None
    done = failed = 0
    for recipe in recipes:
        draft = recipe.draft
        record = uploads.get(draft.key)
        try:
            if record and redo and redo.lower() in draft.title.lower():
                if uploads.owns_address(draft.key) and mealie.exists(record["slug"]):
                    say(f"{draft.title}: still in Mealie. Delete it there first, then redo it.")
                    continue
                uploads.remove(draft.key)
                record = None
            if record and record["complete"]:
                if new := {page.photo for page in draft.pages} - set(record["photos"]):
                    say(
                        f"{draft.title}: already in Mealie, so {', '.join(sorted(new))} was NOT "
                        "added. Delete it in Mealie and use --redo to include it."
                    )
                continue
            if limit is not None and done + failed >= limit:
                break
            if tags is None:
                tags, units, foods = mealie.tags(), mealie.units(), mealie.foods()
            if record is None:
                # Saved at once: if anything fails below, the next run continues this recipe.
                record = {"slug": mealie.create(draft.title), "title": draft.title}
                record |= {"complete": False, "photos": [], "attached": []}
                uploads.put(draft.key, record)
            slug = record["slug"]
            mealie.fill(slug, recipe_content(draft, recipe.organized, units, foods, tags, model))
            mealie.set_cover(slug, settings.recipe_workdir / draft.pages[0].image)
            for page in draft.pages:
                if page.photo in record["attached"]:
                    continue
                source = settings.recipe_workdir / page.photo
                copy = settings.work / "attachments" / f"{page.photo_hash[:16]}.jpg"
                if not copy.exists():
                    shareable_copy(source, copy)
                mealie.attach(slug, source.stem, copy)
                record["attached"].append(page.photo)
                uploads.put(draft.key, record)
            record |= {"complete": True, "photos": [page.photo for page in draft.pages]}
            uploads.put(draft.key, record)
            done += 1
            say(f"{draft.title}: uploaded as {slug}")
        except MealieError as error:
            failed += 1
            say(f"{draft.title}: FAILED: {error}")
    return done, failed
