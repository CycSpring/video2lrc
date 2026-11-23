from __future__ import annotations

import pytest

from extractor import resolve_roi
from regions import mask_excluded_regions, normalize_exclude_regions, region_to_pixels


@pytest.mark.parametrize(
    "region",
    [
        (0, 0, 1),
        (0, 0, 1, 1, 1),
        (float("nan"), 0, 0.1, 0.1),
        (0, 0, float("inf"), 0.1),
        (-0.01, 0, 0.1, 0.1),
        (0, 0, 0, 0.1),
        (0, 0, 0.1, -0.1),
        (0.9, 0, 0.2, 0.1),
        (0, 0.9, 0.1, 0.2),
        (0, 0, 1.1, 0.1),
        ("invalid", 0, 0.1, 0.1),
        None,
    ],
)
def test_rejects_invalid_exclusion_rectangles(region: object) -> None:
    with pytest.raises(ValueError, match="exclude_regions"):
        normalize_exclude_regions((region,))


def test_offset_roi_multiple_overlapping_and_edge_masks_do_not_modify_input() -> None:
    np = pytest.importorskip("numpy")
    original = np.full((100, 200, 3), 173, dtype=np.uint8)
    roi = resolve_roi({"display_width": 200, "display_height": 100}, (0.25, 0.4, 0.5, 0.4))
    cropped = original[40:80, 50:150]
    exclusions = (
        (0.2, 0.35, 0.15, 0.15),
        (0.3, 0.45, 0.15, 0.2),
        (0.7, 0.75, 0.3, 0.25),
        (0, 0, 0.1, 0.1),
        (0.75, 0.4, 0.1, 0.4),  # Merely touches the right crop edge.
    )

    masked = mask_excluded_regions(cropped, exclusions, roi)

    expected = np.full((40, 100, 3), 173, dtype=np.uint8)
    expected[0:10, 0:20] = 0
    expected[5:25, 10:40] = 0
    expected[35:40, 90:100] = 0
    np.testing.assert_array_equal(masked, expected)
    assert not np.shares_memory(masked, cropped)
    assert np.all(original == 173)


def test_tiny_roi_at_display_edge_is_one_pixel_and_can_be_masked() -> None:
    np = pytest.importorskip("numpy")
    region = (0.99, 0.99, 0.01, 0.01)
    roi = resolve_roi({"display_width": 7, "display_height": 5}, region)
    image = np.full((1, 1, 3), 255, dtype=np.uint8)

    assert region_to_pixels(region, 7, 5) == (6, 4, 1, 1)
    assert roi["pixels"] == {"x": 6, "y": 4, "width": 1, "height": 1}
    assert not mask_excluded_regions(image, (region,), roi).any()
    assert image.all()


def test_crop_origin_uses_rounded_display_pixels_instead_of_normalized_scaling() -> None:
    np = pytest.importorskip("numpy")
    roi = resolve_roi({"display_width": 9, "display_height": 7}, (0.15, 0.2, 0.5, 0.5))
    assert roi["pixels"] == {"x": 1, "y": 1, "width": 5, "height": 4}
    image = np.full((4, 5, 3), 255, dtype=np.uint8)

    masked = mask_excluded_regions(image, ((0.3, 0.4, 0.2, 0.2),), roi)

    expected = image.copy()
    expected[2:3, 2:4] = 0
    np.testing.assert_array_equal(masked, expected)


def test_empty_configuration_preserves_input_and_nonmatching_crop_fails_explicitly() -> None:
    np = pytest.importorskip("numpy")
    image = np.full((4, 5, 3), 255, dtype=np.uint8)
    assert mask_excluded_regions(image) is image
    roi = resolve_roi({"display_width": 10, "display_height": 8}, (0, 0, 1, 1))
    with pytest.raises(ValueError, match="dimensions do not match"):
        mask_excluded_regions(image, ((0, 0, 1, 1),), roi)


def test_border_artifact_overlap_uses_polygon_area_not_its_bounding_rectangle() -> None:
    from regions import box_exclusion_overlap

    artifact = [[526, 0], [719, 0], [716, 151], [524, 151]]
    lyric = [[743, 42], [1176, 41], [1177, 151], [744, 151]]
    assert box_exclusion_overlap(artifact, ((0, 0, 538, 151),)) == pytest.approx(0.06753246753246753)
    assert box_exclusion_overlap(lyric, ((0, 0, 538, 151),)) == 0
    diamond = [[0, 50], [50, 0], [100, 50], [50, 100]]
    assert box_exclusion_overlap(diamond, ((0, 0, 10, 10),)) == 0
    assert box_exclusion_overlap(diamond, ((0, 0, 50, 50),)) == pytest.approx(0.25)


def test_overlap_combines_disjoint_masks_without_double_counting_duplicate_masks() -> None:
    from regions import box_exclusion_overlap

    box = [[0, 0], [100, 0], [100, 20], [0, 20]]
    assert box_exclusion_overlap(box, ((0, 0, 3, 20),) * 2) == pytest.approx(0.03)
    assert box_exclusion_overlap(box, ((0, 0, 3, 20), (97, 0, 3, 20))) == pytest.approx(0.06)
    assert box_exclusion_overlap(box, ((0, 0, 3, 20), (2, 0, 3, 20))) == pytest.approx(0.05)
    assert box_exclusion_overlap(box, ((100, 0, 10, 20),)) == 0
    assert box_exclusion_overlap(box, ((-100, -100, 300, 300),)) == 1


@pytest.mark.parametrize("box", [[], [[0, 0]], [[0, 0], [0, 0]], [[0, 0], [float("nan"), 10]], [[None, 0], [10, 10]]])
def test_overlap_keeps_items_without_usable_geometry(box: object) -> None:
    from regions import box_exclusion_overlap

    assert box_exclusion_overlap(box, ((0, 0, 100, 100),)) == 0


def test_overlap_accepts_legacy_two_corner_boxes() -> None:
    from regions import box_exclusion_overlap

    assert box_exclusion_overlap([[0, 0], [100, 20]], ((0, 0, 3, 20),)) == pytest.approx(0.03)
