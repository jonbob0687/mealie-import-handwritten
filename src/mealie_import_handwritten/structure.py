"""Split transcripts into recipes and sort each one into fields, without changing its words."""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from .conventions import oven_temperatures, parse_quantity, plain_fractions
from .recognize import Recognizer, load_prompt

TITLES_PROMPT = load_prompt("titles.txt")
ORGANIZE_PROMPT = load_prompt("organize.txt")
SORTING_VERSION = "3"  # raise when what the model is asked changes, so saved answers are made again
_STEP_NUMBER = r"^\s*(?:\d{1,2}[.)](?!\d)|[①-⑳])\s*"
_PAGE_TURN = re.compile(r"\W*(?:continued|cont|next p(?:g|age)|over|see back)\W*", re.IGNORECASE)
# "Apple Pie (cont)" at the top of a page is not a new recipe.
_CONTINUED = re.compile(r".*\(\s*(?:cont|continued)\b[^)]*\)?\s*", re.IGNORECASE)
# Words around servings and times that need not be repeated in Mealie's own fields.
_LABELS = {"serves", "servings", "serving", "yields", "yield", "makes"} | {
    "prep",
    "cook",
    "total",
    "time",
}
_ROUGHLY = re.compile(r"^\W*(?:app(?:rox)?|about)\b\W*", re.IGNORECASE)
_MAX_MISSING = 0.25  # of the words; beyond this the sorted version is not worth keeping


@dataclass(frozen=True)
class Page:
    """The transcript of one page or card."""

    photo: str  # path relative to RECIPE_WORKDIR
    photo_hash: str
    card: int
    image: str  # cleaned image, relative to RECIPE_WORKDIR
    text: str
    truncated: bool = False


@dataclass
class Draft:
    """The raw text of one recipe, which may span several pages."""

    key: str  # stays the same between runs, so uploads are never repeated
    title: str
    lines: list[str] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


# No defaults here: the model skips fields that are not required, and headings got lost that way.
class Entry(BaseModel):
    section: str
    text: str


class Organized(BaseModel):
    servings: str
    prep_time: str
    cook_time: str
    total_time: str
    ingredients: list[Entry]
    steps: list[Entry]
    notes: list[str]


class _Titles(BaseModel):
    title_lines: list[int]


def _could_be_title(line: str, first: bool) -> bool:
    # A colon marks a part of a recipe, except at the top of a page.
    heading = line.endswith(":") and (not first or line.lower().startswith("for "))
    return (
        2 < len(line) <= 70
        and not heading
        and not line.endswith(",")
        and not line.startswith("(")
        and not re.match(_STEP_NUMBER, line)
        and parse_quantity(line) is None
    )


def find_titles(page: Page, model: Recognizer) -> list[int]:
    """Return the indexes of the lines that start a new recipe."""
    lines = page.text.splitlines()
    numbered = "\n".join(f"{number}: {line}" for number, line in enumerate(lines, start=1))
    try:
        found = _Titles.model_validate_json(model.ask(TITLES_PROMPT + "\n" + numbered, _Titles))
    except ValidationError:
        return []
    first = next((index for index, line in enumerate(lines) if line.strip()), 0)
    return sorted(
        {
            n - 1
            for n in found.title_lines
            if 0 < n <= len(lines) and _could_be_title(lines[n - 1].strip(), n - 1 == first)
        }
    )


def split_recipes(pages: Iterable[tuple[Page, list[int]]]) -> list[Draft]:
    """Join pages, in order, into recipes. Text before a page's first title continues the last one.

    Each folder is its own sequence, so a recipe never runs on from one folder into another.
    """
    drafts: list[Draft] = []
    folder = None
    for page, titles in pages:
        lines = page.text.splitlines()
        if page.photo.rpartition("/")[0] != folder:
            folder = page.photo.rpartition("/")[0]
            current = None
        starts = [n for n in titles if lines[n].strip() and not _CONTINUED.fullmatch(lines[n])]
        pieces = [(None, lines[: starts[0]] if starts else lines)]
        for start, end in zip(starts, [*starts, len(lines)][1:], strict=True):
            pieces.append((lines[start].strip().rstrip(":"), lines[start + 1 : end]))
        for number, (title, body) in enumerate(pieces):
            body = [
                line.strip()
                for line in body
                if line.strip()
                and not _PAGE_TURN.fullmatch(line.strip())
                and not _CONTINUED.fullmatch(line.strip())
            ]
            if title is None and not body:
                continue
            if title is not None or current is None:
                current = Draft(
                    key=f"{page.photo_hash[:16]}-{page.card}-{number}",
                    title=title or f"Untitled recipe ({page.photo})",
                )
                if title is None:
                    current.flags.append("No recipe name was found.")
                drafts.append(current)
            current.lines += body
            if page not in current.pages:
                current.pages.append(page)
                if page.truncated:
                    current.flags.append(
                        f"Reading {page.photo} was cut short; text may be missing."
                    )
    return drafts


def _words(text: str) -> Counter[str]:
    text = plain_fractions(text).lower().replace("’", "'")
    return Counter(re.findall(r"\d+/\d+|\d+(?:\.\d+)?|[^\W\d_]+(?:'[^\W\d_]+)?", text))


def _organized_text(recipe: Organized) -> str:
    parts = [recipe.servings, recipe.prep_time, recipe.cook_time, recipe.total_time, *recipe.notes]
    for entries in (recipe.ingredients, recipe.steps):
        section = ""
        for entry in entries:
            if entry.section != section:
                section = entry.section
                parts.append(section)
            parts.append(entry.text)
    return "\n".join(parts)


def compare_words(source: str, result: str) -> tuple[list[str], list[str]]:
    """Return the words the result left out, and the words it added."""
    without_step_numbers = re.sub("(?m)" + _STEP_NUMBER, "", source)
    source_words, result_words = _words(without_step_numbers), _words(result)
    # A step number the model kept is not an invention.
    added = result_words - _words(source)
    missing = [w for w in (source_words - result_words).elements() if w not in _LABELS]
    return sorted(missing), sorted(added.elements())


def _tidy(recipe: Organized) -> None:
    """Undo two habits of the model: putting ingredient headings on steps, and doubling servings."""
    headings = {entry.section for entry in recipe.ingredients}
    for step in recipe.steps:
        if step.section in headings:
            step.section = ""
    known = set(_words(recipe.servings)) | _LABELS
    recipe.notes = [note for note in recipe.notes if set(_words(note)) - known]


def _drop_repeats(source: str, recipe: Organized) -> None:
    """Remove instructions the model put among the ingredients as well as in the steps."""
    extra = _words(_organized_text(recipe)) - _words(source)
    kept = []
    for entry in recipe.ingredients:
        words = _words(entry.text)
        repeated = words.total() >= 4 and words <= extra
        if repeated and parse_quantity(_ROUGHLY.sub("", entry.text)) is None:
            extra -= words
        else:
            kept.append(entry)
    recipe.ingredients = kept


def _as_written(draft: Draft) -> Organized:
    return Organized(
        servings="",
        prep_time="",
        cook_time="",
        total_time="",
        ingredients=[],
        steps=[Entry(section="", text="\n".join(draft.lines))],
        notes=[],
    )


def sort_words(draft: Draft, model: Recognizer) -> Organized | None:
    """Ask the model to sort a recipe into fields. Its answer still has to be checked."""
    source = "\n".join(draft.lines)
    try:
        return Organized.model_validate_json(model.ask(f"{ORGANIZE_PROMPT}\n\n{source}", Organized))
    except ValidationError:
        return None


def check(draft: Draft, recipe: Organized | None) -> Organized:
    """Clean up a sorted recipe. Anything doubtful is added to draft.flags."""
    source = "\n".join(draft.lines)
    if recipe is not None:
        recipe.ingredients = [e for e in recipe.ingredients if e.text.strip()]
        recipe.steps = [e for e in recipe.steps if e.text.strip()]
        _tidy(recipe)
        for step in recipe.steps:
            step.text = re.sub(_STEP_NUMBER, "", step.text)
        _drop_repeats(source, recipe)
        missing, added = compare_words(source, _organized_text(recipe))
        if len(missing) > _MAX_MISSING * sum(_words(source).values()):
            recipe = None
        else:
            if missing:
                draft.flags.append(f"Left out when sorting: {', '.join(missing)}")
            known = _words(source)
            if invented := [word for word in added if word not in known]:
                draft.flags.append(f"Not in the transcription: {', '.join(invented)}")
            if len(added) - len(invented) > 3:
                draft.flags.append("Some text appears twice, such as in ingredients and in steps.")
    if recipe is None:
        draft.flags.append("Could not be sorted into ingredients and steps, so it is kept as text.")
        recipe = _as_written(draft)

    if "[?]" in source:
        draft.flags.append(f"Unreadable words marked [?]: {source.count('[?]')}")
    for entry in recipe.ingredients:
        if (amount := parse_quantity(entry.text)) and amount.bare_t:
            draft.flags.append(f"Tablespoon or teaspoon? {entry.text}")
    for degrees in oven_temperatures(source):
        if not 100 <= degrees <= 500:
            draft.flags.append(f"Unusual temperature: {degrees}°")
    return recipe
