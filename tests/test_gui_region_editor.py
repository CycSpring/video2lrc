from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QDoubleSpinBox

from video2lrc_ui.models import ROI
from video2lrc_ui.region_editor import IgnoreRegionsDialog


@pytest.fixture(scope="module")
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def samples(app: QApplication, tmp_path: Path) -> list[dict[str, Any]]:
    result = []
    for index, (width, height) in enumerate(((800, 400), (400, 800))):
        path = tmp_path / f"完整画面 {index}.png"
        image = QImage(width, height, QImage.Format.Format_RGB32)
        image.fill(QColor("#708090"))
        assert image.save(str(path))
        result.append({"time": 1.25 + index * 60, "image_path": str(path)})
    return result


@pytest.fixture
def make_dialog(app: QApplication, samples: list[dict[str, Any]]) -> Any:
    dialogs: list[IgnoreRegionsDialog] = []

    def create(**kwargs: Any) -> IgnoreRegionsDialog:
        kwargs.setdefault("samples", samples)
        kwargs.setdefault("roi", ROI(0.1, 0.7, 0.8, 0.2))
        dialog = IgnoreRegionsDialog(**kwargs)
        dialogs.append(dialog)
        dialog.show()
        dialog.canvas.setFixedSize(640, 480)
        app.processEvents()
        return dialog

    yield create
    for dialog in dialogs:
        dialog.close()
        dialog.deleteLater()
    app.processEvents()


def _point(dialog: IgnoreRegionsDialog, x: float, y: float) -> QPoint:
    image = dialog.canvas.image_rect()
    return QPoint(round(image.x() + x * image.width()), round(image.y() + y * image.height()))


def _drag(
    dialog: IgnoreRegionsDialog,
    start: QPoint,
    end: QPoint,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    QTest.mousePress(dialog.canvas, Qt.MouseButton.LeftButton, modifiers, start)
    QTest.mouseMove(dialog.canvas, end, delay=1)
    QTest.mouseRelease(dialog.canvas, Qt.MouseButton.LeftButton, modifiers, end)
    QApplication.processEvents()


def _assert_region(region: ROI, values: tuple[float, float, float, float]) -> None:
    assert region.as_tuple() == pytest.approx(values, abs=0.004)
    assert region.width > 0 and region.height > 0
    assert 0 <= region.x < region.x + region.width <= 1
    assert 0 <= region.y < region.y + region.height <= 1


def test_module_import_does_not_load_video_or_ocr_backends() -> None:
    script = """
import importlib.abc
import sys
class NoBackends(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'cv2', 'ocr', 'extractor', 'pipeline', 'rapidocr', 'onnxruntime'}:
            raise AssertionError('Unexpected heavyweight import: ' + fullname)
sys.meta_path.insert(0, NoBackends())
from video2lrc_ui.region_editor import IgnoreRegionsDialog
assert IgnoreRegionsDialog.__name__ == 'IgnoreRegionsDialog'
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("frame_index", "bounds", "blank"),
    [
        (0, (0, 80, 640, 320), QPoint(320, 20)),
        (1, (200, 0, 240, 480), QPoint(20, 240)),
    ],
)
def test_letterboxing_preserves_aspect_and_excludes_blank_margins(
    make_dialog: Callable[..., IgnoreRegionsDialog],
    frame_index: int,
    bounds: tuple[int, int, int, int],
    blank: QPoint,
) -> None:
    dialog = make_dialog()
    dialog.sample_combo.setCurrentIndex(frame_index)
    image = dialog.canvas.image_rect()
    assert image.getRect() == pytest.approx(bounds)

    _drag(dialog, blank, _point(dialog, 0.5, 0.5))
    assert dialog.regions() == ()

    _drag(dialog, _point(dialog, 0.25, 0.25), _point(dialog, 0.75, 0.75))
    assert len(dialog.regions()) == 1
    _assert_region(dialog.regions()[0], (0.25, 0.25, 0.5, 0.5))


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ((0.2, 0.25), (0.8, 0.75)),
        ((0.8, 0.75), (0.2, 0.25)),
        ((0.8, 0.25), (0.2, 0.75)),
        ((0.2, 0.75), (0.8, 0.25)),
    ],
)
def test_drag_creates_same_normalized_rectangle_in_all_directions(
    make_dialog: Callable[..., IgnoreRegionsDialog],
    start: tuple[float, float],
    end: tuple[float, float],
) -> None:
    dialog = make_dialog()
    _drag(dialog, _point(dialog, *start), _point(dialog, *end))
    assert len(dialog.regions()) == 1
    _assert_region(dialog.regions()[0], (0.2, 0.25, 0.6, 0.5))


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ((0.2, 0.2), (-0.2, -0.2), (0, 0, 0.2, 0.2)),
        ((0.8, 0.8), (1.2, 1.2), (0.8, 0.8, 0.2, 0.2)),
        ((0.2, 0.8), (-0.2, 1.2), (0, 0.8, 0.2, 0.2)),
        ((0.8, 0.2), (1.2, -0.2), (0.8, 0, 0.2, 0.2)),
    ],
)
def test_drawing_clamps_each_frame_boundary(
    make_dialog: Callable[..., IgnoreRegionsDialog],
    start: tuple[float, float],
    end: tuple[float, float],
    expected: tuple[float, float, float, float],
) -> None:
    dialog = make_dialog()
    _drag(dialog, _point(dialog, *start), _point(dialog, *end))
    assert len(dialog.regions()) == 1
    _assert_region(dialog.regions()[0], expected)


@pytest.mark.parametrize("delta", [QPoint(0, 0), QPoint(1, 1), QPoint(80, 0), QPoint(0, 80)])
def test_clicks_and_zero_or_tiny_area_do_not_create_regions(
    make_dialog: Callable[..., IgnoreRegionsDialog], delta: QPoint
) -> None:
    dialog = make_dialog()
    start = _point(dialog, 0.3, 0.3)
    _drag(dialog, start, start + delta)
    assert dialog.regions() == ()


@pytest.mark.parametrize(
    ("end", "expected"),
    [
        ((1.2, -0.2), (0.8, 0, 0.2, 0.25)),
        ((-0.2, 1.2), (0, 0.75, 0.2, 0.25)),
    ],
)
def test_existing_region_can_move_without_resizing_or_leaving_frame(
    make_dialog: Callable[..., IgnoreRegionsDialog],
    end: tuple[float, float],
    expected: tuple[float, float, float, float],
) -> None:
    dialog = make_dialog(regions=[ROI(0.2, 0.2, 0.2, 0.25)])
    _drag(dialog, _point(dialog, 0.3, 0.325), _point(dialog, *end))
    assert len(dialog.regions()) == 1
    _assert_region(dialog.regions()[0], expected)
    assert dialog.region_list.currentRow() == 0


def test_shift_drag_can_add_a_region_over_an_existing_region(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    original = ROI(0.1, 0.1, 0.8, 0.8)
    dialog = make_dialog(regions=[original])
    _drag(dialog, _point(dialog, 0.2, 0.2), _point(dialog, 0.4, 0.4), Qt.KeyboardModifier.ShiftModifier)
    assert len(dialog.regions()) == 2
    assert dialog.regions()[0] == original
    _assert_region(dialog.regions()[1], (0.2, 0.2, 0.2, 0.2))


def test_mouse_selects_frontmost_overlapping_region(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    dialog = make_dialog(regions=[ROI(0.1, 0.1, 0.6, 0.6), ROI(0.2, 0.2, 0.2, 0.2)])
    QTest.mouseClick(dialog.canvas, Qt.MouseButton.LeftButton, pos=_point(dialog, 0.3, 0.3))
    assert dialog.region_list.currentRow() == 1
    assert dialog.coordinate_spins["width"].value() == pytest.approx(20)


def test_numeric_edits_change_size_and_enforce_nonzero_frame_bounds(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    dialog = make_dialog(regions=[ROI(0.2, 0.25, 0.3, 0.25)])
    QTest.mouseClick(
        dialog.region_list.viewport(),
        Qt.MouseButton.LeftButton,
        pos=dialog.region_list.visualItemRect(dialog.region_list.item(0)).center(),
    )
    width: QDoubleSpinBox = dialog.coordinate_spins["width"]
    width.setFocus()
    width.selectAll()
    QTest.keyClicks(width, "42.5")
    QTest.keyClick(width, Qt.Key.Key_Tab)
    _assert_region(dialog.regions()[0], (0.2, 0.25, 0.425, 0.25))

    width.setValue(100)
    _assert_region(dialog.regions()[0], (0.2, 0.25, 0.8, 0.25))
    dialog.coordinate_spins["height"].setValue(100)
    _assert_region(dialog.regions()[0], (0.2, 0.25, 0.8, 0.75))
    dialog.coordinate_spins["x"].setValue(100)
    dialog.coordinate_spins["y"].setValue(100)
    _assert_region(dialog.regions()[0], (0.2, 0.25, 0.8, 0.75))
    width.setValue(0)
    assert 0 < dialog.regions()[0].width < 0.001
    assert dialog.regions()[0].x + dialog.regions()[0].width <= 1


def test_delete_selected_clear_all_and_disabled_controls(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    dialog = make_dialog(regions=[ROI(0.1, 0.1, 0.1, 0.1), ROI(0.6, 0.6, 0.2, 0.2)])
    assert dialog.delete_button.isEnabled()
    dialog.region_list.setCurrentRow(0)
    QTest.mouseClick(dialog.delete_button, Qt.MouseButton.LeftButton)
    assert dialog.regions() == (ROI(0.6, 0.6, 0.2, 0.2),)
    QTest.mouseClick(dialog.clear_button, Qt.MouseButton.LeftButton)
    assert dialog.regions() == ()
    assert dialog.region_list.count() == 0
    assert not dialog.delete_button.isEnabled()
    assert not dialog.clear_button.isEnabled()
    assert all(not spin.isEnabled() for spin in dialog.coordinate_spins.values())


def test_delete_key_removes_canvas_selection(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    dialog = make_dialog(regions=[ROI(0.1, 0.1, 0.3, 0.3)])
    QTest.mouseClick(dialog.canvas, Qt.MouseButton.LeftButton, pos=_point(dialog, 0.2, 0.2))
    QTest.keyClick(dialog.canvas, Qt.Key.Key_Delete)
    assert dialog.regions() == ()


def test_different_size_frames_share_one_set_and_allow_editing_from_either_frame(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    original = [ROI(0.1, 0.1, 0.1, 0.1)]
    dialog = make_dialog(regions=original)
    assert dialog.sample_combo.count() == 2
    assert "00:01.250" in dialog.sample_combo.itemText(0)
    assert "01:01.250" in dialog.sample_combo.itemText(1)
    assert not dialog.previous_button.isEnabled()
    _drag(dialog, _point(dialog, 0.5, 0.4), _point(dialog, 0.7, 0.7))
    first_snapshot = dialog.regions()

    QTest.mouseClick(dialog.next_button, Qt.MouseButton.LeftButton)
    assert dialog.canvas.image_rect().getRect() == pytest.approx((200, 0, 240, 480))
    assert dialog.regions() == first_snapshot
    assert not dialog.next_button.isEnabled()
    _drag(dialog, _point(dialog, 0.6, 0.55), _point(dialog, 0.7, 0.65))
    _assert_region(dialog.regions()[1], (0.6, 0.5, 0.2, 0.3))

    QTest.mouseClick(dialog.previous_button, Qt.MouseButton.LeftButton)
    _assert_region(dialog.regions()[1], (0.6, 0.5, 0.2, 0.3))
    assert original == [ROI(0.1, 0.1, 0.1, 0.1)]
    _assert_region(first_snapshot[1], (0.5, 0.4, 0.2, 0.3))


@pytest.mark.parametrize("cancel", ["button", "escape", "close", "done"])
def test_cancel_discards_edits_without_mutating_input_collection(
    make_dialog: Callable[..., IgnoreRegionsDialog], cancel: str
) -> None:
    original = [ROI(0.1, 0.1, 0.2, 0.2)]
    dialog = make_dialog(regions=original)
    _drag(dialog, _point(dialog, 0.6, 0.5), _point(dialog, 0.8, 0.8))
    assert len(dialog.regions()) == 2
    if cancel == "button":
        QTest.mouseClick(dialog.button_box.button(QDialogButtonBox.StandardButton.Cancel), Qt.MouseButton.LeftButton)
    elif cancel == "escape":
        QTest.keyClick(dialog.canvas, Qt.Key.Key_Escape)
    elif cancel == "close":
        dialog.close()
    else:
        dialog.done(QDialog.DialogCode.Rejected)
    assert dialog.result() == QDialog.DialogCode.Rejected
    assert dialog.regions() == tuple(original) == (ROI(0.1, 0.1, 0.2, 0.2),)
    assert isinstance(original, list)


def test_accept_returns_new_immutable_snapshot_and_keeps_input_unchanged(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    original = (ROI(0.1, 0.1, 0.2, 0.2),)
    dialog = make_dialog(regions=original)
    _drag(dialog, _point(dialog, 0.6, 0.5), _point(dialog, 0.8, 0.8))
    QTest.mouseClick(dialog.button_box.button(QDialogButtonBox.StandardButton.Ok), Qt.MouseButton.LeftButton)
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert isinstance(dialog.regions(), tuple)
    assert len(dialog.regions()) == 2
    assert original == (ROI(0.1, 0.1, 0.2, 0.2),)


def test_resize_recalculates_mapping_without_changing_normalized_regions(
    make_dialog: Callable[..., IgnoreRegionsDialog], app: QApplication
) -> None:
    original = ROI(0.1, 0.1, 0.1, 0.1)
    dialog = make_dialog(regions=[original])
    dialog.canvas.setFixedSize(800, 400)
    app.processEvents()
    assert dialog.canvas.image_rect().getRect() == pytest.approx((0, 0, 800, 400))
    assert dialog.regions() == (original,)
    _drag(dialog, _point(dialog, 0.25, 0.25), _point(dialog, 0.75, 0.75))
    _assert_region(dialog.regions()[1], (0.25, 0.25, 0.5, 0.5))
    dialog.canvas.setFixedSize(480, 640)
    app.processEvents()
    assert dialog.canvas.image_rect().getRect() == pytest.approx((0, 200, 480, 240))
    _assert_region(dialog.regions()[1], (0.25, 0.25, 0.5, 0.5))


def test_render_shows_translucent_red_ignore_box_and_green_positive_roi(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    dialog = make_dialog(regions=[ROI(0.1, 0.1, 0.2, 0.2)])
    pixmap = dialog.canvas.grab()
    image = pixmap.toImage()
    ratio = pixmap.devicePixelRatio()

    def color(x: float, y: float) -> QColor:
        point = _point(dialog, x, y)
        return image.pixelColor(round(point.x() * ratio), round(point.y() * ratio))

    background = color(0.5, 0.4)
    red = color(0.2, 0.2)
    green = color(0.4, 0.7)
    assert background == QColor("#708090")
    assert background.red() < red.red() < 235
    assert 66 < red.green() < background.green()
    assert green.green() > green.red() + 80
    assert green.green() > green.blue() + 50


@pytest.mark.parametrize("bad_kind", ["missing", "corrupt"])
def test_bad_frame_has_friendly_hint_and_never_reuses_previous_image(
    make_dialog: Callable[..., IgnoreRegionsDialog],
    samples: list[dict[str, Any]],
    tmp_path: Path,
    bad_kind: str,
) -> None:
    bad_path = tmp_path / "无法读取.png"
    if bad_kind == "corrupt":
        bad_path.write_bytes(b"not an image")
    dialog = make_dialog(samples=[samples[0], {"time": 9.0, "image_path": str(bad_path)}, samples[1]])
    _drag(dialog, _point(dialog, 0.2, 0.2), _point(dialog, 0.4, 0.4))
    saved = dialog.regions()
    dialog.sample_combo.setCurrentIndex(1)
    assert "无法读取" in dialog.preview_status.text()
    assert "其他时间点" in dialog.preview_status.text()
    assert dialog.canvas.image_rect().isEmpty()
    _drag(dialog, QPoint(50, 50), QPoint(250, 250))
    assert dialog.regions() == saved
    dialog.sample_combo.setCurrentIndex(2)
    assert not dialog.canvas.image_rect().isEmpty()
    assert dialog.regions() == saved


def test_empty_samples_allow_safe_cancel_and_existing_numeric_editing(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    original = [ROI(0.2, 0.2, 0.3, 0.3)]
    dialog = make_dialog(samples=[], regions=original)
    assert "先生成预览" in dialog.preview_status.text()
    assert dialog.canvas.image_rect().isEmpty()
    assert not dialog.sample_combo.isEnabled()
    assert not dialog.previous_button.isEnabled()
    assert not dialog.next_button.isEnabled()
    _drag(dialog, QPoint(50, 50), QPoint(250, 250))
    assert dialog.regions() == tuple(original)
    dialog.region_list.setCurrentRow(0)
    dialog.coordinate_spins["width"].setValue(40)
    _assert_region(dialog.regions()[0], (0.2, 0.2, 0.4, 0.3))
    dialog.reject()
    assert dialog.regions() == tuple(original)


def test_single_frame_explains_preview_limit(
    make_dialog: Callable[..., IgnoreRegionsDialog], samples: list[dict[str, Any]]
) -> None:
    dialog = make_dialog(samples=samples[:1])
    assert "仅有 1 个时间点" in dialog.preview_status.text()
    assert "避免遮住歌词" in dialog.instructions.text()
    assert not dialog.next_button.isEnabled()


def test_escape_cancels_in_progress_drag_before_closing_dialog(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    dialog = make_dialog()
    QTest.mousePress(dialog.canvas, Qt.MouseButton.LeftButton, pos=_point(dialog, 0.2, 0.2))
    QTest.mouseMove(dialog.canvas, _point(dialog, 0.6, 0.6), delay=1)
    QTest.keyClick(dialog.canvas, Qt.Key.Key_Escape)
    QTest.mouseRelease(dialog.canvas, Qt.MouseButton.LeftButton, pos=_point(dialog, 0.6, 0.6))
    assert dialog.regions() == ()
    assert dialog.isVisible()
    QTest.keyClick(dialog.canvas, Qt.Key.Key_Escape)
    assert not dialog.isVisible()


def test_frame_switch_cancels_unfinished_drag(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    dialog = make_dialog()
    QTest.mousePress(dialog.canvas, Qt.MouseButton.LeftButton, pos=_point(dialog, 0.2, 0.2))
    QTest.mouseMove(dialog.canvas, _point(dialog, 0.6, 0.6), delay=1)
    dialog.sample_combo.setCurrentIndex(1)
    QTest.mouseRelease(dialog.canvas, Qt.MouseButton.LeftButton, pos=_point(dialog, 0.6, 0.6))
    assert dialog.regions() == ()


def test_resizing_dialog_updates_canvas_and_preserves_full_frame_mapping(
    make_dialog: Callable[..., IgnoreRegionsDialog], app: QApplication
) -> None:
    dialog = make_dialog(regions=[ROI(0.1, 0.1, 0.1, 0.1)])
    dialog.canvas.setMinimumSize(320, 180)
    dialog.canvas.setMaximumSize(16777215, 16777215)
    app.processEvents()
    before = dialog.canvas.size()
    dialog.resize(dialog.width() + 220, dialog.height() + 120)
    app.processEvents()
    assert dialog.canvas.width() > before.width()
    assert dialog.canvas.height() > before.height()
    image = dialog.canvas.image_rect()
    assert image.width() / image.height() == pytest.approx(2)
    assert image.center() == dialog.canvas.contentsRect().toRectF().center()
    _drag(dialog, _point(dialog, 0.25, 0.25), _point(dialog, 0.75, 0.75))
    assert len(dialog.regions()) == 2
    _assert_region(dialog.regions()[1], (0.25, 0.25, 0.5, 0.5))


def test_accept_commits_current_spin_text_even_without_focus_change(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    dialog = make_dialog(regions=[ROI(0.2, 0.2, 0.2, 0.2)])
    dialog.region_list.setCurrentRow(0)
    spin = dialog.coordinate_spins["width"]
    spin.setFocus()
    spin.selectAll()
    QTest.keyClicks(spin, "35")
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    _assert_region(dialog.regions()[0], (0.2, 0.2, 0.35, 0.2))


def test_existing_regions_select_first_and_enable_numeric_edits_on_open(
    make_dialog: Callable[..., IgnoreRegionsDialog],
) -> None:
    first = ROI(0.12, 0.23, 0.34, 0.45)
    second = ROI(0.6, 0.1, 0.2, 0.2)
    dialog = make_dialog(regions=[first, second])
    assert dialog.region_list.currentRow() == 0
    assert dialog.delete_button.isEnabled()
    assert dialog.clear_button.isEnabled()
    for key, expected in zip(("x", "y", "width", "height"), first.as_tuple()):
        assert dialog.coordinate_spins[key].isEnabled()
        assert dialog.coordinate_spins[key].value() == pytest.approx(expected * 100)
    dialog.coordinate_spins["width"].setValue(40)
    _assert_region(dialog.regions()[0], (0.12, 0.23, 0.4, 0.45))
    assert dialog.regions()[1] == second
