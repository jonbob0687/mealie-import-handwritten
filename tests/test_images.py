import cv2
import numpy as np
from PIL import Image

from mealie_import_handwritten.images import (
    even_lighting,
    find_book_page,
    find_cards,
    load_photo,
    prepare_photo,
    shareable_copy,
    straighten,
)

TABLE = (70, 50, 40)
PAPER = (240, 235, 220)


def table(width=1200, height=900):
    return np.full((height, width, 3), TABLE, np.uint8)


def add_card(photo, center, size, angle=0):
    box = cv2.boxPoints((center, size, angle)).astype(np.int32)
    cv2.fillConvexPoly(photo, box, PAPER)
    return photo


def test_one_card_is_found_and_straightened():
    photo = add_card(table(), (600, 450), (800, 500), 8)
    cards = find_cards(photo)
    assert len(cards) == 1
    card = straighten(photo, cards[0])
    height, width = card.shape[:2]
    assert abs(width / height - 1.6) < 0.1
    assert (card.min(axis=2) > 200).mean() > 0.88


def test_four_cards_are_in_reading_order():
    photo = table()
    centers = [(300, 230), (900, 240), (300, 680), (900, 670)]
    for center in reversed(centers):
        add_card(photo, center, (480, 340), 3)
    found = [corners.mean(axis=0) for corners in find_cards(photo)]
    assert len(found) == 4
    for actual, expected in zip(found, centers, strict=True):
        assert np.linalg.norm(actual - expected) < 15


def test_unclear_photos_are_kept_whole():
    assert find_cards(table()) == []
    assert find_cards(add_card(table(), (600, 450), (300, 250))) == []
    # A card beside something much smaller is not a set of cards.
    photo = add_card(add_card(table(), (400, 450), (700, 800)), (1000, 450), (250, 300))
    assert find_cards(photo) == []


def open_book(spine=700, right=1200, shade=60):
    """A full left page, a spine, and a facing page that runs off the photo."""
    photo = table()
    photo[100:800, 100:right] = PAPER
    distance = np.abs(np.arange(100, right) - spine)
    shadow = (shade * np.exp(-((distance / 15) ** 2)))[None, :, None]
    photo[100:800, 100:right] = (photo[100:800, 100:right] - shadow).astype(np.uint8)
    return photo


def test_facing_page_is_cropped_at_the_spine():
    left, top, right, bottom = find_book_page(open_book())
    assert abs(left - 100) < 8 and abs(top - 100) < 8 and abs(bottom - 800) < 8
    assert 700 < right < 745

    mirrored = open_book()[:, ::-1].copy()
    left, _, right, _ = find_book_page(mirrored)
    assert 455 < left < 500 and abs(right - 1100) < 8


def test_shadow_across_the_page_does_not_move_the_crop_into_the_text():
    photo = table()
    photo[100:800, :1000] = PAPER
    # The full page starts at 350, but its shadow is darkest 90 pixels further in.
    shadow = np.interp(np.arange(350, 1000), [350, 356, 440, 600, 1000], [0, 35, 60, 25, 15])
    photo[100:800, 350:1000] = (photo[100:800, 350:1000] - shadow[None, :, None]).astype(np.uint8)
    left, _, right, _ = find_book_page(photo)
    assert 300 < left <= 356 and abs(right - 1000) < 8


def test_page_separated_from_the_facing_page_by_a_dark_spine():
    photo = table()
    photo[100:800, 100:700] = PAPER
    photo[100:800, 712:1200] = PAPER
    left, _, right, _ = find_book_page(photo)
    assert 60 < left <= 100 and 700 <= right < 740


def test_other_photos_are_not_treated_as_books():
    assert find_book_page(table()) is None
    assert find_book_page(open_book(shade=0)) is None  # no spine
    assert find_book_page(open_book(spine=650, right=1100)) is None  # nothing cut off


def test_shadow_is_reduced_but_faint_writing_survives():
    ramp = np.linspace(110, 230, 800, dtype=np.uint8)
    card = np.repeat(np.tile(ramp, (500, 1))[:, :, None], 3, axis=2)
    card[250:253, 100:700] = (card[250:253, 100:700] * 0.85).astype(np.uint8)
    out = even_lighting(card).astype(int)
    assert np.ptp(out[100, :, 0]) < 0.7 * np.ptp(card[100, :, 0].astype(int))
    assert (out[240, 110:690, 0] - out[251, 110:690, 0]).min() > 8


def test_rotation_is_applied_and_metadata_removed(tmp_path):
    source = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif[274] = 6  # stored sideways
    exif.get_ifd(34853)[1] = "N"
    Image.new("RGB", (600, 400), "white").save(source, exif=exif)
    assert load_photo(source).shape[:2] == (600, 400)

    [card] = prepare_photo(source, tmp_path / "out", max_edge=300)
    with Image.open(card) as image:
        assert image.size == (200, 300)
        assert not image.getexif()


def test_shareable_copy_is_small_and_has_no_metadata(tmp_path):
    source = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif.get_ifd(34853)[1] = "N"
    noise = np.random.default_rng(0).integers(0, 255, (900, 1200, 3), np.uint8)
    Image.fromarray(cv2.resize(noise, (4000, 3000))).save(source, exif=exif)
    copy = shareable_copy(source, tmp_path / "out" / "copy.jpg", max_bytes=600_000)
    assert copy.stat().st_size <= 600_000
    with Image.open(copy) as image:
        assert not image.getexif()
