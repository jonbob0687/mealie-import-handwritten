import json

from mealie_import_handwritten.structure import (
    Draft,
    Page,
    check,
    compare_words,
    find_titles,
    sort_words,
    split_recipes,
)


class FakeModel:
    def __init__(self, reply):
        self.reply = reply if isinstance(reply, str) else json.dumps(reply)

    def ask(self, prompt, schema):
        return self.reply


def page(text, photo="1.jpg", card=1):
    return Page(photo, f"hash-of-{photo}", card, "x.jpg", text)


def organized(**changes):
    fields = {"servings": "", "prep_time": "", "cook_time": "", "total_time": ""}
    return fields | {"ingredients": [], "steps": [], "notes": []} | changes


def test_titles_are_checked():
    text = "Bean Stew:\nFor broth:\n2 c water\nTopping:\n1. Boil\nFlat Bread\n(note)"
    model = FakeModel({"title_lines": [1, 2, 3, 4, 5, 6, 7, 99]})
    assert find_titles(page(text), model) == [0, 5]
    assert find_titles(page(text), FakeModel("not json")) == []


def test_recipes_are_split_and_joined_across_pages():
    first = page("Stew\n2 c water\n(next pg)", "1.jpg")
    second = page("Boil it.\nBread\n1 c flour", "2.jpg")
    stew, bread = split_recipes([(first, [0]), (second, [1])])
    assert (stew.title, stew.lines) == ("Stew", ["2 c water", "Boil it."])
    assert [p.photo for p in stew.pages] == ["1.jpg", "2.jpg"]
    assert (bread.title, bread.lines) == ("Bread", ["1 c flour"])
    assert stew.key != bread.key


def test_recipes_do_not_run_on_into_another_folder():
    drafts = split_recipes([(page("Stew\nBoil", "a/1.jpg"), [0]), (page("Bake", "b/1.jpg"), [])])
    assert [d.title for d in drafts] == ["Stew", "Untitled recipe (b/1.jpg)"]
    assert drafts[1].flags == ["No recipe name was found."]


def test_compare_words():
    assert compare_words("1. Mix 1½ c flour\n② Bake", "Mix 1 1/2 c flour\nBake") == ([], [])
    assert compare_words("Mix 1/2 c", "Mix 1/4 c") == (["1/2"], ["1/4"])


def test_organize_flags_doubts_and_changes():
    draft = Draft(
        "k", "Stew", ["1 T salt", "2 [?] beans", "Heat oven to 950", "1. Bake", "Serves 4"]
    )
    model = FakeModel(
        organized(
            servings="Serves 4",
            ingredients=[
                {"section": "Base", "text": "1 T salt"},
                {"section": "Base", "text": "2 [?] beans"},
            ],
            steps=[
                {"section": "Base", "text": "Heat oven to 950"},
                {"section": "", "text": "1. Bake well"},
            ],
            notes=["(Serves 4)"],
        )
    )
    recipe = check(draft, sort_words(draft, model))
    assert [step.text for step in recipe.steps] == ["Heat oven to 950", "Bake well"]
    assert recipe.steps[0].section == "" and recipe.notes == []
    assert draft.flags == [
        "Not in the transcription: base, well",
        "Unreadable words marked [?]: 1",
        "Tablespoon or teaspoon? 1 T salt",
        "Unusual temperature: 950°",
    ]


def test_text_is_kept_when_sorting_fails():
    for reply in ("{", organized(steps=[{"section": "", "text": "Boil"}])):
        draft = Draft("k", "Stew", ["2 c water", "3 c beans", "Boil"])
        recipe = check(draft, sort_words(draft, FakeModel(reply)))
        assert recipe.steps[0].text == "2 c water\n3 c beans\nBoil"
        assert "kept as text" in draft.flags[-1]


def test_continued_page_joins_the_recipe_before_it():
    first, second = page("Pie\n1 c flour", "1.jpg"), page("Pie (cont)\nBake it", "2.jpg")
    [pie] = split_recipes([(first, [0]), (second, [0])])
    assert (pie.title, pie.lines) == ("Pie", ["1 c flour", "Bake it"])


def test_steps_repeated_as_ingredients_are_removed():
    draft = Draft("k", "Pie", ["1 c flour", "Preheat the oven to 350", "Mix 2 c milk in a bowl"])
    ingredients = ["1 c flour", "2 c milk", "Preheat the oven to 350"]
    steps = ["Preheat the oven to 350", "Mix 2 c milk in a bowl"]
    reply = organized(
        ingredients=[{"section": "", "text": text} for text in ingredients],
        steps=[{"section": "", "text": text} for text in steps],
    )
    recipe = check(draft, sort_words(draft, FakeModel(reply)))
    assert [entry.text for entry in recipe.ingredients] == ["1 c flour", "2 c milk"]
    assert len(recipe.steps) == 2 and draft.flags == []


def test_ingredient_with_a_rough_amount_is_not_taken_for_a_step():
    draft = Draft("k", "Pie", ["Add app. 1 cup chopped nuts"])
    reply = organized(
        ingredients=[{"section": "", "text": "app. 1 cup chopped nuts"}],
        steps=[{"section": "", "text": "Add app. 1 cup chopped nuts"}],
    )
    assert len(check(draft, sort_words(draft, FakeModel(reply))).ingredients) == 1
