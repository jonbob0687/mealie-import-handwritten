"""Match ingredient text to foods that already exist in Mealie. New foods are never created."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

# What may follow a food's name. Anything else means the name goes on: the food in "cake pan" is
# not cake. Words ending in -ed, such as "melted" and "divided", are also allowed.
_MAY_FOLLOW = {"or", "and", "to", "at", "for", "cut", "clove", "plus", "with", "w", "in", "if"}
# What may come before it, besides words ending in -ed such as "softened". Any other word may make
# it a different food: garlic salt is not salt.
_MAY_PRECEDE = {
    *("of", "or", "and", "a", "an", "the", "more", "extra", "about", "plain", "good"),
    *("fresh", "freshly", "pure", "whole", "raw", "ripe", "ground", "cold", "hot", "warm"),
    *("large", "lg", "medium", "med", "small", "sm", "big", "thin", "thick", "lean"),
    *("slice", "piece", "stalk", "head", "bunch", "can", "pkg", "box", "jar", "bag", "shred"),
    *("boneless", "skinless", "finely", "coarsely"),
}
_DIFFERENT_FOOD = {"powdered", "condensed", "evaporated", "flavored", "candied", "pickled"}
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def _singular(word: str) -> str:
    word = word.lower().replace("’", "'")
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("oes"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _key(words: Iterable[str]) -> str:
    # Joined, so "oliveoil", "olive oil" and "olive-oil" are the same.
    return "".join(_singular(word) for word in words)


@dataclass(frozen=True)
class Match:
    food: dict
    note: str  # every word of the text that is not the food's name


class Foods:
    def __init__(self, foods: Iterable[dict]):
        self._by_key: dict[str, dict] = {}
        foods = list(foods)
        # Names go first, so another food's plural or alias never takes a name's place.
        for get in (
            lambda food: [food["name"]],
            lambda food: [food.get("pluralName")],
            lambda food: [alias["name"] for alias in food.get("aliases") or []],
        ):
            for food in foods:
                for name in get(food):
                    if name and (key := _key(_WORD.findall(name))):
                        self._by_key.setdefault(key, food)

    def match(self, text: str) -> Match | None:
        """Find the food with the longest name in the text, or None."""
        words = list(_WORD.finditer(text))
        for length in range(min(len(words), 6), 0, -1):
            for start in range(len(words) - length + 1):
                span = words[start : start + length]
                between = [text[a.end() : b.start()] for a, b in zip(span, span[1:], strict=False)]
                if any(gap.strip() not in ("", "-", "&") for gap in between):
                    continue
                food = self._by_key.get(_key(word[0] for word in span))
                before = text[: span[0].start()]
                if (
                    food is None
                    # "Chicken (boil w/ garlic powder)" is not garlic powder.
                    or before.count("(") > before.count(")")
                    or not self._starts_here(before)
                    or not self._ends_here(text[span[-1].end() :])
                ):
                    continue
                after = text[span[-1].end() :].strip().lstrip(",").strip()
                return Match(food, ", ".join(part for part in (before.strip(" ,-"), after) if part))
        return None

    @staticmethod
    def _starts_here(before: str) -> bool:
        previous = re.search(r"([^\W\d_]+)[\s-]*$", before)
        if previous is None:
            return True
        word = _singular(previous[1])
        return word in _MAY_PRECEDE or (word.endswith("ed") and word not in _DIFFERENT_FOOD)

    @staticmethod
    def _ends_here(after: str) -> bool:
        following = re.match(r"\s*([^\W\d_]+)", after)
        if following is None:  # the text ends, or punctuation comes next
            return not after.startswith("-")
        word = _singular(following[1])
        return word in _MAY_FOLLOW or word.endswith("ed")
