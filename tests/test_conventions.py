from fractions import Fraction as F

import pytest

from mealie_import_handwritten.conventions import (
    oven_temperatures,
    parse_quantity,
    plain_fractions,
    split_run_together,
)


@pytest.mark.parametrize(
    ("line", "low", "high", "unit", "rest"),
    [
        ("1 T butter", 1, None, "tablespoon", "butter"),
        ("1 t. salt", 1, None, "teaspoon", "salt"),
        ("2 TBS oil", 2, None, "tablespoon", "oil"),
        ("4 TBSP oil", 4, None, "tablespoon", "oil"),
        ("2 tsp vanilla", 2, None, "teaspoon", "vanilla"),
        ("1½ c. flour", F(3, 2), None, "cup", "flour"),
        ("1 2/3 cups oats", F(5, 3), None, "cup", "oats"),
        ("12/3 cups oats", F(5, 3), None, "cup", "oats"),
        ("6-8 apples", 6, 8, None, "apples"),
        ("3 1/2 - 4 1/2 cup sugar", F(7, 2), F(9, 2), "cup", "sugar"),
        ("1 (16oz) pkg noodles", 1, None, None, "(16oz) pkg noodles"),
        ("5 eggs", 5, None, None, "eggs"),
        ("2 tomatoes", 2, None, None, "tomatoes"),
    ],
)
def test_parse_quantity(line, low, high, unit, rest):
    found = parse_quantity(line)
    assert (found.low, found.high, found.unit, found.rest) == (low, high, unit, rest)


def test_no_quantity():
    assert parse_quantity("salt to taste") is None
    assert parse_quantity("1/0 cup nothing") is None


def test_fractions():
    assert plain_fractions("1½ and 2 ¾ and ¼") == "1 1/2 and 2 3/4 and 1/4"
    assert split_run_together("11/2 13/4 1/2 10/3 25/8") == "1 1/2 1 3/4 1/2 10/3 2 5/8"


def test_oven_temperatures():
    assert oven_temperatures("Preheat an oven to 325°F") == [325]
    assert oven_temperatures("Bake at 350° for 45 min, then 400 degrees") == [350, 400]
    assert oven_temperatures("Heat oven to 375. Bake 20 minutes in a 13 inch pan") == [375]
    assert oven_temperatures("Mix 2 cups flour, chill 30 min") == []
