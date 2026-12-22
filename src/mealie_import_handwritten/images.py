"""Turn a raw phone photo into one evenly lit image per notebook page or recipe card."""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}

# Card detection is deliberately cautious: a missed crop costs little, a wrong one loses text.
_DETECT_EDGE = 1000  # detection runs on a copy this many pixels long
_MIN_CARD_AREA = 0.06  # of the photo, when there are several cards
_MIN_SINGLE_AREA = 0.25  # of the photo, when there is only one
_MAX_CARD_AREA = 0.97
_MIN_RECTANGULARITY = 0.85  # contour area / area of its rotated bounding box
_MIN_SIZE_RATIO = 0.35  # smallest card / largest card
_MARGIN = 0.02
_MIN_SPINE_DIP = 10  # how much darker than the paper around it a spine must be (0-255)
_MIN_SPLIT_PAGE_AREA = 0.15  # of the photo, for a page separated from its facing page by the spine
_SHADOW_REACH = 0.12  # of the paper's width: how far a shadow's darkest part may be from the spine
_MIN_EDGE_SLOPE = 1.5  # brightness change per pixel at the spine's edge
_SPINE_MARGIN = 0.04  # of the page width, because writing often runs into the spine


def is_photo(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in PHOTO_SUFFIXES


def load_photo(path: Path) -> np.ndarray:
    """Read a photo as an upright RGB array. Metadata such as GPS is dropped here."""
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()


def _shrink(photo: np.ndarray) -> tuple[np.ndarray, float]:
    """Return a small, blurred, grayscale copy for detection, and its scale."""
    scale = min(1.0, _DETECT_EDGE / max(photo.shape[:2]))
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (7, 7), 0), scale


def _paper_mask(blurred: np.ndarray) -> np.ndarray:
    _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def _smooth(row: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(row.reshape(1, -1).astype(np.float32), (0, 0), sigma).ravel()


def _page_beside_slice(
    contours: Sequence[np.ndarray], page: np.ndarray, shape: tuple[int, ...], scale: float
) -> tuple[int, int, int, int] | None:
    """Return the page if a dark spine separates it from a slice of the facing page."""
    if cv2.contourArea(page) < _MIN_SPLIT_PAGE_AREA * shape[0] * shape[1]:
        return None
    x, y, w, h = cv2.boundingRect(page)
    for other in contours:
        left, top, width, height = cv2.boundingRect(other)
        at_edge = left <= 2 or left + width >= shape[1] - 2
        gap = max(left - (x + w), x - (left + width))
        shared = min(y + h, top + height) - max(y, top)
        if other is not page and at_edge and gap <= 0.05 * w and shared >= 0.7 * h:
            margin = round(_SPINE_MARGIN * w)
            right, bottom = min(x + w + margin, shape[1]), min(y + h + margin, shape[0])
            x, y = max(x - margin, 0), max(y - margin, 0)
            return round(x / scale), round(y / scale), round(right / scale), round(bottom / scale)
    return None


def find_book_page(photo: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the full page of an open book whose facing page is cut off by the photo's edge.

    Returns left, top, right, bottom, or None if the photo does not look like that. Without this
    the visible slice of the facing page would be read as garbled half-lines.
    """
    blurred, scale = _shrink(photo)
    mask = _paper_mask(blurred)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    paper = max(contours, key=cv2.contourArea)
    left, top, width, height = cv2.boundingRect(paper)
    cut_left = left <= 2
    cut_right = left + width >= mask.shape[1] - 2
    if not cut_left and not cut_right:
        return _page_beside_slice(contours, paper, mask.shape, scale)
    if cv2.contourArea(paper) < _MIN_SINGLE_AREA * mask.size or cut_left == cut_right:
        return None

    # The spine is a dark vertical valley. A high percentile per column ignores the ink.
    band = blurred[top + height // 5 : top + height * 4 // 5, left : left + width]
    brightness = _smooth(np.percentile(band, 80, axis=0), 3)
    dip = _smooth(brightness, 40) - brightness
    # The page facing the cut must be the larger part.
    low, high = (0.12, 0.5) if cut_left else (0.5, 0.88)
    start = int(low * width)
    spine = start + int(dip[start : int(high * width)].argmax())
    if dip[spine] < _MIN_SPINE_DIP:
        return None

    # A shadow can fall across the page, with its darkest part well inside the text. The spine is
    # then the sharp edge where the shadow starts, on the side of the facing page.
    reach = round(_SHADOW_REACH * width)
    slope = np.gradient(brightness)
    if cut_left:
        first = max(spine - reach, 0)
        edge = first + int(slope[first : spine + 1].argmin())
    else:
        edge = spine + int(slope[spine : spine + reach].argmax())
    page_width = width - spine if cut_left else spine
    margin = round(_SPINE_MARGIN * page_width)
    # When they are close, the margin already covers the gap.
    if abs(slope[edge]) >= _MIN_EDGE_SLOPE and abs(edge - spine) > 1.5 * margin:
        spine = edge
    page = np.zeros_like(mask)
    cv2.drawContours(page, [paper], -1, 255, cv2.FILLED)
    if cut_left:
        page[:, : left + spine - margin] = 0
    else:
        page[:, left + spine + margin :] = 0
    x, y, w, h = cv2.boundingRect(page)
    return round(x / scale), round(y / scale), round((x + w) / scale), round((y + h) / scale)


def _order_corners(points: np.ndarray) -> np.ndarray:
    """Order four corners: top-left, top-right, bottom-right, bottom-left."""
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]  # clockwise on screen, since y points down
    return np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0).astype(np.float32)


def _corners(contour: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(contour)
    outline = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    if len(outline) == 4:
        return outline.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(contour))


def _candidates(blurred: np.ndarray) -> list[tuple[float, np.ndarray]]:
    edges = cv2.dilate(cv2.Canny(blurred, 40, 120), np.ones((5, 5), np.uint8))
    masks = (_paper_mask(blurred), edges)
    found = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            width, height = cv2.minAreaRect(contour)[1]
            fraction = area / blurred.size
            if (
                _MIN_CARD_AREA <= fraction <= _MAX_CARD_AREA
                and area >= _MIN_RECTANGULARITY * width * height
            ):
                found.append((fraction, _corners(contour)))
    return found


def find_cards(photo: np.ndarray) -> list[np.ndarray]:
    """Return the corners of each card in reading order, or [] to use the whole photo."""
    blurred, scale = _shrink(photo)
    cards: list[tuple[float, np.ndarray]] = []
    for fraction, corners in sorted(_candidates(blurred), key=lambda item: -item[0]):
        hull = cv2.convexHull(corners)
        overlaps = any(
            cv2.intersectConvexConvex(hull, cv2.convexHull(kept))[0] > 0.2 * cv2.contourArea(hull)
            for _, kept in cards
        )
        if not overlaps:
            cards.append((fraction, corners))

    if not cards:
        return []
    if len(cards) == 1 and cards[0][0] < _MIN_SINGLE_AREA:
        return []
    if cards[-1][0] < _MIN_SIZE_RATIO * cards[0][0]:
        return []

    # Reading order: group cards into rows by vertical center, then go left to right.
    corners = sorted((c for _, c in cards), key=lambda c: c[:, 1].mean())
    rows: list[list[np.ndarray]] = []
    for card in corners:
        if rows and card[:, 1].mean() < rows[-1][0][:, 1].max():
            rows[-1].append(card)
        else:
            rows.append([card])
    return [c / scale for row in rows for c in sorted(row, key=lambda c: c[:, 0].mean())]


def straighten(photo: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Cut out one card and correct its perspective, keeping a small margin."""
    quad = _order_corners(corners)
    center = quad.mean(axis=0)
    quad = (center + (quad - center) * (1 + 2 * _MARGIN)).astype(np.float32)
    top_left, top_right, bottom_right, bottom_left = quad
    width = round(
        max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    )
    height = round(
        max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    )
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    matrix = cv2.getPerspectiveTransform(quad, target)
    return cv2.warpPerspective(photo, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def even_lighting(card: np.ndarray) -> np.ndarray:
    """Soften shadows while keeping color and faint strokes. Never thresholds to black and white."""
    lab = cv2.cvtColor(card, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0].astype(np.float32)
    background = cv2.GaussianBlur(light, (0, 0), max(card.shape[:2]) / 20)
    flat = light * (np.percentile(background, 90) / np.maximum(background, 1))
    lab[:, :, 0] = np.clip(0.4 * light + 0.6 * flat, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def limit_size(image: np.ndarray, max_edge: int) -> np.ndarray:
    scale = max_edge / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def shareable_copy(path: Path, target: Path, max_bytes: int = 950_000) -> Path:
    """Write the whole photo, upright and without metadata such as GPS.

    The size limit is for Mealie servers behind nginx, which refuses uploads over 1 MB by default.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    photo = load_photo(path)
    for max_edge in (3000, 2700, 2400, 2100, 1800, 1500, 1200):
        Image.fromarray(limit_size(photo, max_edge)).save(target, quality=80)
        if target.stat().st_size <= max_bytes:
            break
    return target


def prepare_photo(path: Path, out_dir: Path, max_edge: int = 1600) -> list[Path]:
    """Write one cleaned JPEG per page or card found in the photo and return their paths."""
    photo = load_photo(path)
    if page := find_book_page(photo):
        left, top, right, bottom = page
        cards = [photo[top:bottom, left:right]]
    else:
        cards = [straighten(photo, corners) for corners in find_cards(photo)] or [photo]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for number, card in enumerate(cards, start=1):
        target = out_dir / f"{path.stem}-card{number}.jpg"
        Image.fromarray(even_lighting(limit_size(card, max_edge))).save(target, quality=92)
        written.append(target)
    return written
