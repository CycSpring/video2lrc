"""Normalized display-frame rectangles and ROI-local exclusion masks."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence


NormalizedRegion = tuple[float, float, float, float]


def parse_normalized_region(
    value: str | Sequence[float], *, label: str = "region"
) -> NormalizedRegion:
    """Validate finite x/y/width/height inside the normalized display frame."""

    parts = value.split(",") if isinstance(value, str) else value
    try:
        coordinates = tuple(float(part) for part in parts)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be four numbers in x,y,w,h form") from exc
    if len(coordinates) != 4:
        raise ValueError(f"{label} must contain exactly four numbers: x,y,w,h")
    if not all(math.isfinite(item) for item in coordinates):
        raise ValueError(f"{label} values must be finite numbers")
    x, y, width, height = coordinates
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"{label} x/y must be non-negative and width/height must be positive")
    if max(coordinates) > 1 or x + width > 1 + 1e-9 or y + height > 1 + 1e-9:
        raise ValueError(f"{label} must stay inside normalized bounds 0..1")
    return x, y, width, height


def normalize_exclude_regions(
    values: Iterable[Sequence[float]] = (),
) -> tuple[NormalizedRegion, ...]:
    """Freeze validated exclusions so worker arguments and cache keys agree."""

    if isinstance(values, (str, bytes)):
        raise ValueError("exclude_regions must be a sequence of x,y,w,h rectangles")
    try:
        return tuple(
            parse_normalized_region(value, label=f"exclude_regions[{index}]")
            for index, value in enumerate(values)
        )
    except TypeError as exc:
        raise ValueError("exclude_regions must be a sequence of x,y,w,h rectangles") from exc


def region_to_pixels(
    region: Sequence[float], frame_width: int, frame_height: int
) -> tuple[int, int, int, int]:
    """Return x/y/width/height with half-up edges and at least one pixel."""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")
    x, y, width, height = parse_normalized_region(region)
    left = min(frame_width - 1, max(0, math.floor(x * frame_width + 0.5)))
    top = min(frame_height - 1, max(0, math.floor(y * frame_height + 0.5)))
    right = min(frame_width, max(left + 1, math.floor((x + width) * frame_width + 0.5)))
    bottom = min(frame_height, max(top + 1, math.floor((y + height) * frame_height + 0.5)))
    return left, top, right - left, bottom - top


def exclusion_rectangles(
    image_width: int,
    image_height: int,
    exclude_regions: Iterable[Sequence[float]] = (),
    resolved_roi: Mapping[str, Any] | None = None,
) -> tuple[tuple[int, int, int, int], ...]:
    """Map display-space exclusions to clipped x/y/width/height crop rectangles.

    Without ROI metadata the image is the complete, already oriented frame.
    With metadata, use the actual integer crop origin rather than rescaling
    normalized coordinates against the crop's nominal floating-point extent.
    """

    exclusions = normalize_exclude_regions(exclude_regions)
    if not exclusions:
        return ()
    if resolved_roi is None:
        frame_width, frame_height = image_width, image_height
        crop_x = crop_y = 0
    else:
        try:
            frame_width = int(resolved_roi["frame_width"])
            frame_height = int(resolved_roi["frame_height"])
            pixels = resolved_roi.get("pixels", resolved_roi)
            crop_x, crop_y = int(pixels["x"]), int(pixels["y"])
            crop_width, crop_height = int(pixels["width"]), int(pixels["height"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Exclusion masks require resolved ROI display and crop dimensions") from exc
        if (crop_width, crop_height) != (image_width, image_height):
            raise ValueError("OCR image dimensions do not match the resolved ROI crop")
    if (
        min(frame_width, frame_height, image_width, image_height) <= 0
        or min(crop_x, crop_y) < 0
        or crop_x + image_width > frame_width
        or crop_y + image_height > frame_height
    ):
        raise ValueError("Resolved ROI crop must stay inside the display frame")

    rectangles = []
    for region in exclusions:
        x, y, width, height = region_to_pixels(region, frame_width, frame_height)
        left, top = max(0, x - crop_x), max(0, y - crop_y)
        right = min(image_width, x + width - crop_x)
        bottom = min(image_height, y + height - crop_y)
        if left < right and top < bottom:
            rectangles.append((left, top, right - left, bottom - top))
    return tuple(rectangles)


def mask_excluded_regions(
    image: Any,
    exclude_regions: Iterable[Sequence[float]] = (),
    resolved_roi: Mapping[str, Any] | None = None,
) -> Any:
    """Black out exclusions in a copy, using the same rectangles as OCR filtering."""

    exclusions = normalize_exclude_regions(exclude_regions)
    if not exclusions:
        return image
    height, width = image.shape[:2]
    rectangles = exclusion_rectangles(width, height, exclusions, resolved_roi)
    masked = image.copy()
    for x, y, width, height in rectangles:
        masked[y : y + height, x : x + width] = 0
    return masked


def _polygon_area(points: Sequence[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    return abs(sum(
        start[0] * end[1] - end[0] * start[1]
        for start, end in zip(points, (*points[1:], points[0]))
    )) / 2


def _clip_polygon(
    points: Sequence[tuple[float, float]], rectangle: tuple[float, float, float, float]
) -> list[tuple[float, float]]:
    """Clip an ordered OCR polygon to axis-aligned left/top/right/bottom edges."""

    left, top, right, bottom = rectangle
    polygon = list(points)
    for axis, edge, keep_greater in ((0, left, True), (0, right, False), (1, top, True), (1, bottom, False)):
        if not polygon:
            break
        clipped = []
        previous = polygon[-1]
        previous_inside = previous[axis] >= edge if keep_greater else previous[axis] <= edge
        for current in polygon:
            current_inside = current[axis] >= edge if keep_greater else current[axis] <= edge
            if current_inside != previous_inside:
                fraction = (edge - previous[axis]) / (current[axis] - previous[axis])
                clipped.append((
                    previous[0] + fraction * (current[0] - previous[0]),
                    previous[1] + fraction * (current[1] - previous[1]),
                ))
            if current_inside:
                clipped.append(current)
            previous, previous_inside = current, current_inside
        polygon = clipped
    return polygon


def box_exclusion_overlap(
    box: Sequence[Sequence[float]], rectangles: Sequence[Sequence[float]]
) -> float:
    """Return the fraction of an OCR polygon covered by the union of masks.

    Degenerate or unavailable OCR geometry cannot establish an overlap. Two
    diagonal corners are accepted for legacy axis-aligned boxes. Strip the
    rectangle union into disjoint pieces before clipping, so overlapping masks
    never count the same part of the text twice.
    """

    try:
        points = [(float(point[0]), float(point[1])) for point in box]
    except (TypeError, ValueError, IndexError, OverflowError):
        return 0.0
    if not all(math.isfinite(coordinate) for point in points for coordinate in point):
        return 0.0
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    area = _polygon_area(points)
    if area <= 0 or not math.isfinite(area):
        return 0.0
    x_min, x_max = min(point[0] for point in points), max(point[0] for point in points)
    y_min, y_max = min(point[1] for point in points), max(point[1] for point in points)
    clipped_rectangles = []
    for x, y, width, height in rectangles:
        left, top = max(x_min, x), max(y_min, y)
        right, bottom = min(x_max, x + width), min(y_max, y + height)
        if left < right and top < bottom:
            clipped_rectangles.append((left, top, right, bottom))
    edges = sorted({edge for left, _, right, _ in clipped_rectangles for edge in (left, right)})
    overlap = 0.0
    for left, right in zip(edges, edges[1:]):
        intervals = sorted(
            (top, bottom) for x1, top, x2, bottom in clipped_rectangles
            if x1 < right and x2 > left
        )
        merged: list[tuple[float, float]] = []
        for top, bottom in intervals:
            if merged and top <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], bottom))
            else:
                merged.append((top, bottom))
        for top, bottom in merged:
            overlap += _polygon_area(_clip_polygon(points, (left, top, right, bottom)))
    return min(1.0, overlap / area)
