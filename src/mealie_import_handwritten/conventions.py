"""What people usually mean when they write recipes by hand: quantities, units and temperatures."""

import re
from dataclasses import dataclass
from fractions import Fraction

_VULGAR = {
    "¼": "1/4",
    "½": "1/2",
    "¾": "3/4",
    "⅓": "1/3",
    "⅔": "2/3",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
}
_KITCHEN_DENOMINATORS = {2, 3, 4, 8}

# Matched without regard to case. T and t are handled separately, because there case matters.
_UNITS = {
    "tablespoon": "tbsp tbs tbls tblsp tbl tablespoon tablespoons",
    "teaspoon": "tsp tsps teasp teaspoon teaspoons",
    "cup": "c cup cups",
    "pint": "pt pts pint pints",
    "quart": "qt qts quart quarts",
    "gallon": "gal gallon gallons",
    "ounce": "oz ozs ounce ounces",
    "pound": "lb lbs pound pounds",
    "gram": "g gm gms gram grams",
    "kilogram": "kg kilogram kilograms",
    "milliliter": "ml milliliter milliliters",
    "liter": "liter liters",
    "package": "pkg pkgs pkge package packages",
    "can": "can cans",
    "dozen": "doz dozen",
    "stick": "stick sticks",
    "pinch": "pinch",
    "dash": "dash",
}
_UNIT_BY_WORD = {word: unit for unit, words in _UNITS.items() for word in words.split()}

_NUMBER = r"\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?"
_QUANTITY = re.compile(rf"\s*({_NUMBER})(?:\s*(?:-|–|to)\s*({_NUMBER}))?\s*")


def plain_fractions(text: str) -> str:
    """Write ½ as 1/2, keeping it apart from a whole number in front of it."""
    text = text.replace("\u2044", "/")
    for symbol, plain in _VULGAR.items():
        text = re.sub(rf"(?<=\d)\s*{symbol}", f" {plain}", text).replace(symbol, plain)
    return text


def split_run_together(text: str) -> str:
    """Read 12/3 as 1 2/3 and 11/2 as 1 1/2: nobody writes a top-heavy kitchen fraction."""

    def fix(match: re.Match) -> str:
        whole, top, bottom = match.groups()
        if int(bottom) in _KITCHEN_DENOMINATORS and 0 < int(top) < int(bottom):
            return f"{whole} {top}/{bottom}"
        return match.group()

    return re.sub(r"(?<![\d/])(\d)(\d)/(\d)(?![\d/])", fix, text)


def parse_number(text: str) -> Fraction | None:
    try:
        return sum((Fraction(part) for part in text.split()), Fraction(0))
    except (ValueError, ZeroDivisionError):
        return None


@dataclass(frozen=True)
class Quantity:
    low: Fraction
    high: Fraction | None  # set for ranges such as 6-8
    unit: str | None
    rest: str
    bare_t: bool = False  # written as only T or t, which are easy to misread


def parse_quantity(line: str) -> Quantity | None:
    """Split "1½ T. butter" into its amount, unit and the rest. None if it has no amount."""
    text = split_run_together(plain_fractions(line))
    match = _QUANTITY.match(text)
    if not match:
        return None
    low = parse_number(match[1])
    high = parse_number(match[2]) if match[2] else None
    if low is None:
        return None
    rest = text[match.end() :]
    unit, bare_t = None, False
    if word := re.match(r"([A-Za-z]+)\b\.?\s*", rest):
        name = word[1]
        if name in ("T", "t"):
            bare_t = True
            unit = "tablespoon" if name == "T" else "teaspoon"
        else:
            unit = _UNIT_BY_WORD.get(name.lower())
        if unit:
            rest = rest[word.end() :]
    return Quantity(low, high, unit, rest.strip(), bare_t)


def oven_temperatures(text: str) -> list[int]:
    """Find temperatures in Fahrenheit or Celsius, such as 350°, 350 F or "oven to 350"."""
    found = re.findall(
        r"(\d{2,3})\s*(?:°|º|degrees?\b|deg\b|F\b|C\b)|(?:oven|preheat)[^.\d\n]{0,25}(\d{3})\b",
        text,
        re.IGNORECASE,
    )
    return [int(first or second) for first, second in found]
