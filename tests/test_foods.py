import pytest

from mealie_import_handwritten.foods import Foods

NAMES = [
    "butter",
    "unsalted butter",
    "flour",
    "salt",
    "salt & pepper",
    "olive oil",
    "garlic",
    "clove",
    "cake",
    "tomato",
    "berry",
    "lemon",
    "lemon juice",
    "candied jalapeno",
]
FOODS = Foods(
    [{"id": name, "name": name, "pluralName": None, "aliases": []} for name in NAMES]
    + [
        {"id": "bay", "name": "bay leaf", "pluralName": "bay leaves", "aliases": []},
        {"id": "ps", "name": "icing sugar", "aliases": [{"name": "powdered sugar"}]},
    ]
)


@pytest.mark.parametrize(
    ("text", "food", "note"),
    [
        ("unsalted butter, room temperature", "unsalted butter", "room temperature"),
        ("Softened Butter", "butter", "Softened"),
        ("butter divided", "butter", "divided"),
        ("flour + 1/4 tsp salt (sifted)", "flour", "+ 1/4 tsp salt (sifted)"),
        ("Salt & pepper, to taste", "salt & pepper", "to taste"),
        ("oliveoil", "olive oil", ""),
        ("garlic cloves, minced", "garlic", "cloves, minced"),
        ("(14.5oz) cans whole tomatoes drained", "tomato", "(14.5oz) cans whole, drained"),
        ("Berries", "berry", ""),
        ("bayleaves", "bay", ""),
        ("Powdered Sugar", "ps", ""),
        ("Lemon Juiced", "lemon", "Juiced"),
        ("fresh lemon juice", "lemon juice", "fresh"),
    ],
)
def test_match(text, food, note):
    found = FOODS.match(text)
    assert (found.food["id"], found.note) == (food, note)


@pytest.mark.parametrize(
    "text",
    [
        "Bundt cake pan",
        "diced jalapenos",
        "butter-flavored chips",
        "garlic salt",
        "cooked beans (boil w/ salt & garlic)",
        "powdered butter",
        "",
    ],
)
def test_no_match(text):
    assert FOODS.match(text) is None
