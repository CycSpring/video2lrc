"""Native Qt editor for ignore regions normalized against complete video frames."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .models import ROI

__all__ = ["IgnoreRegionsDialog"]


def _bounded_roi(x: float, y: float, width: float, height: float) -> ROI | None:
    """Clamp floating-point calculations before applying ROI's strict validation."""
    x = min(1.0, max(0.0, x))
    y = min(1.0, max(0.0, y))
    width = min(1.0 - x, max(0.0, width))
    height = min(1.0 - y, max(0.0, height))
    if width <= 0 or height <= 0:
        return None
    return ROI(x, y, width, height)


class _RegionCanvas(QWidget):
    regions_changed = Signal()
    selection_changed = Signal(int)

    def __init__(self, roi: ROI, regions: Sequence[ROI], parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("ignoreRegionCanvas")
        self.setAccessibleName("忽略区域画面编辑器")
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self._roi = roi
        self._regions = list(regions)
        self._selected = 0 if self._regions else -1
        self._pixmap = QPixmap()
        self._empty_text = "尚无预览画面"
        self._anchor: QPointF | None = None
        self._moving: ROI | None = None
        self._draft: ROI | None = None

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(720, 405)

    def regions(self) -> tuple[ROI, ...]:
        return tuple(self._regions)

    def selected_index(self) -> int:
        return self._selected

    def select(self, index: int) -> None:
        index = index if 0 <= index < len(self._regions) else -1
        if index != self._selected:
            self._selected = index
            self.selection_changed.emit(index)
            self.update()

    def set_regions(self, regions: Sequence[ROI]) -> None:
        self._cancel_gesture()
        self._regions = list(regions)
        self.select(-1)
        self.regions_changed.emit()
        self.update()

    def replace_selected(self, region: ROI) -> None:
        if self._selected < 0:
            return
        self._cancel_gesture()
        self._regions[self._selected] = region
        self.regions_changed.emit()
        self.update()

    def delete_selected(self) -> None:
        if self._selected < 0:
            return
        self._cancel_gesture()
        index = self._selected
        del self._regions[index]
        self._selected = min(index, len(self._regions) - 1)
        self.regions_changed.emit()
        self.selection_changed.emit(self._selected)
        self.update()

    def set_preview(self, pixmap: QPixmap, empty_text: str = "") -> None:
        self._cancel_gesture()
        self._pixmap = pixmap
        self._empty_text = empty_text
        self.setCursor(Qt.CursorShape.CrossCursor if not pixmap.isNull() else Qt.CursorShape.ArrowCursor)
        self.update()

    def image_rect(self) -> QRectF:
        """Return the fitted image in widget coordinates, excluding letterboxing."""
        if self._pixmap.isNull():
            return QRectF()
        bounds = QRectF(self.contentsRect())
        scale = min(bounds.width() / self._pixmap.width(), bounds.height() / self._pixmap.height())
        width = self._pixmap.width() * scale
        height = self._pixmap.height() * scale
        return QRectF(bounds.center().x() - width / 2, bounds.center().y() - height / 2, width, height)

    def _frame_point(self, point: QPointF, *, clamp: bool = False) -> QPointF | None:
        image = self.image_rect()
        if image.isEmpty() or (not clamp and not image.contains(point)):
            return None
        return QPointF(
            min(1.0, max(0.0, (point.x() - image.x()) / image.width())),
            min(1.0, max(0.0, (point.y() - image.y()) / image.height())),
        )

    def _screen_rect(self, region: ROI) -> QRectF:
        image = self.image_rect()
        return QRectF(
            image.x() + region.x * image.width(),
            image.y() + region.y * image.height(),
            region.width * image.width(),
            region.height * image.height(),
        )

    def _hit(self, point: QPointF) -> int:
        for index in reversed(range(len(self._regions))):
            region = self._regions[index]
            if QRectF(region.x, region.y, region.width, region.height).contains(point):
                return index
        return -1

    def _cancel_gesture(self) -> None:
        self._anchor = None
        self._moving = None
        self._draft = None
        self.update()

    def _update_gesture(self, position: QPointF) -> None:
        point = self._frame_point(position, clamp=True)
        if self._anchor is None or point is None:
            return
        if self._moving is not None:
            origin = self._moving
            self._draft = _bounded_roi(
                min(1.0 - origin.width, max(0.0, origin.x + point.x() - self._anchor.x())),
                min(1.0 - origin.height, max(0.0, origin.y + point.y() - self._anchor.y())),
                origin.width,
                origin.height,
            )
        else:
            self._draft = _bounded_roi(
                min(self._anchor.x(), point.x()),
                min(self._anchor.y(), point.y()),
                abs(point.x() - self._anchor.x()),
                abs(point.y() - self._anchor.y()),
            )
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        point = self._frame_point(event.position())
        if point is None:
            event.ignore()
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._cancel_gesture()
        index = -1 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else self._hit(point)
        self.select(index)
        self._anchor = point
        self._moving = self._regions[index] if index >= 0 else None
        self.setCursor(Qt.CursorShape.ClosedHandCursor if index >= 0 else Qt.CursorShape.CrossCursor)
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._anchor is not None:
            self._update_gesture(event.position())
            event.accept()
            return
        point = self._frame_point(event.position())
        cursor = Qt.CursorShape.ArrowCursor
        if point is not None:
            cursor = Qt.CursorShape.OpenHandCursor if self._hit(point) >= 0 else Qt.CursorShape.CrossCursor
        self.setCursor(cursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._anchor is None:
            super().mouseReleaseEvent(event)
            return
        self._update_gesture(event.position())
        if self._draft is not None:
            if self._moving is not None:
                self._regions[self._selected] = self._draft
            else:
                image = self.image_rect()
                if self._draft.width * image.width() >= 3 and self._draft.height * image.height() >= 3:
                    self._regions.append(self._draft)
                    self.select(len(self._regions) - 1)
            self.regions_changed.emit()
        self._cancel_gesture()
        self.setCursor(Qt.CursorShape.CrossCursor)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape and self._anchor is not None:
            self._cancel_gesture()
            event.accept()
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
            event.accept()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#20252b"))
        if self._pixmap.isNull():
            painter.setPen(QColor("#e1e5ea"))
            painter.drawText(
                self.rect().adjusted(24, 24, -24, -24),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._empty_text,
            )
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        image = self.image_rect()
        painter.drawPixmap(image, self._pixmap, QRectF(self._pixmap.rect()))
        painter.setClipRect(image)
        regions = list(self._regions)
        if self._draft is not None:
            if self._moving is not None:
                regions[self._selected] = self._draft
            else:
                regions.append(self._draft)
        for index, region in enumerate(regions):
            selected = index == self._selected or index == len(self._regions)
            painter.setBrush(QColor(235, 66, 76, 72))
            pen = QPen(QColor("#ff5964"), 3 if selected else 1.5)
            if selected:
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            rect = self._screen_rect(region)
            painter.drawRect(rect)
            if rect.width() >= 28 and rect.height() >= 24:
                painter.setPen(QColor("#ffffff"))
                painter.drawText(rect.topLeft() + QPointF(5, 17), str(index + 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#36df83"), 2))
        painter.drawRect(self._screen_rect(self._roi))


class IgnoreRegionsDialog(QDialog):
    """Edit a private set of full-frame normalized regions across preview samples.

    Only read regions() after exec() returns QDialog.Accepted. Rejection also
    restores this dialog's initial values; callers' collections are never mutated.
    Images are loaded by Qt without importing video decoders or OCR libraries.
    """

    def __init__(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        roi: ROI,
        regions: Sequence[ROI] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("编辑忽略区域")
        self.setModal(True)
        self.resize(1040, 740)
        self._samples = tuple(dict(sample) for sample in samples)
        self._original_regions = tuple(ROI(*region.as_tuple()) for region in regions)

        self.instructions = QLabel(
            "在画面空白处按住鼠标左键并拖动，框出水印、台标等不需要识别的内容。"
            "请避免遮住歌词：红框内的文字会被忽略。拖动已有红框可移动，右侧数值可调整大小；"
            "按住 Shift 拖动可在已有红框上新建。所有时间点共享同一套忽略框。",
            self,
        )
        self.instructions.setWordWrap(True)
        self.sample_combo = QComboBox(self)
        self.sample_combo.setAccessibleName("预览时间点")
        self.previous_button = QPushButton("上一帧", self)
        self.next_button = QPushButton("下一帧", self)
        navigation = QHBoxLayout()
        navigation.addWidget(QLabel("预览时间点：", self))
        navigation.addWidget(self.sample_combo, 1)
        navigation.addWidget(self.previous_button)
        navigation.addWidget(self.next_button)

        self.canvas = _RegionCanvas(roi, self._original_regions, self)
        self.region_list = QListWidget(self)
        self.region_list.setAccessibleName("忽略区域列表")
        self.region_list.setMinimumHeight(100)
        self.coordinate_spins: dict[str, QDoubleSpinBox] = {}
        form = QFormLayout()
        for key, label in (("x", "左侧位置"), ("y", "顶部位置"), ("width", "宽度"), ("height", "高度")):
            spin = QDoubleSpinBox(self)
            spin.setDecimals(4)
            spin.setRange(0.0001 if key in ("width", "height") else 0.0, 100.0)
            spin.setSingleStep(0.5)
            spin.setSuffix(" %")
            spin.setKeyboardTracking(False)
            spin.setAccessibleName(f"忽略区域{label}（整幅画面百分比）")
            spin.valueChanged.connect(lambda value, field=key: self._edit_coordinate(field, value))
            self.coordinate_spins[key] = spin
            form.addRow(f"{label}：", spin)
        self.delete_button = QPushButton("删除选中", self)
        self.clear_button = QPushButton("清空全部", self)
        edit_buttons = QHBoxLayout()
        edit_buttons.addWidget(self.delete_button)
        edit_buttons.addWidget(self.clear_button)
        side = QVBoxLayout()
        side.addWidget(QLabel("忽略区域（红色）", self))
        side.addWidget(self.region_list, 1)
        coordinate_hint = QLabel("位置和大小均按整幅画面的百分比填写。", self)
        coordinate_hint.setWordWrap(True)
        side.addWidget(coordinate_hint)
        side.addLayout(form)
        side.addLayout(edit_buttons)
        side_widget = QWidget(self)
        side_widget.setLayout(side)
        side_widget.setMinimumWidth(230)
        side_widget.setMaximumWidth(290)
        content = QHBoxLayout()
        content.addWidget(self.canvas, 1)
        content.addWidget(side_widget)

        legend = QLabel(
            '<span style="color:#218746">绿色框：字幕识别区域</span>　'
            '<span style="color:#d83a47">红色半透明框：忽略区域</span>　'
            "（画面外的留白不能框选）",
            self,
        )
        legend.setWordWrap(True)
        self.preview_status = QLabel(self)
        self.preview_status.setWordWrap(True)
        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        self.button_box.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
        self.button_box.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        layout = QVBoxLayout(self)
        layout.addWidget(self.instructions)
        layout.addLayout(navigation)
        layout.addLayout(content, 1)
        layout.addWidget(legend)
        layout.addWidget(self.preview_status)
        layout.addWidget(self.button_box)

        self.canvas.regions_changed.connect(self._sync_controls)
        self.canvas.selection_changed.connect(self._sync_controls)
        self.region_list.currentRowChanged.connect(self.canvas.select)
        self.delete_button.clicked.connect(self.canvas.delete_selected)
        self.clear_button.clicked.connect(lambda: self.canvas.set_regions(()))
        self.previous_button.clicked.connect(
            lambda: self.sample_combo.setCurrentIndex(self.sample_combo.currentIndex() - 1)
        )
        self.next_button.clicked.connect(
            lambda: self.sample_combo.setCurrentIndex(self.sample_combo.currentIndex() + 1)
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        for index, sample in enumerate(self._samples):
            self.sample_combo.addItem(f"{index + 1} · {self._time_label(sample.get('time'))}")
        self.sample_combo.currentIndexChanged.connect(self._load_sample)
        self.sample_combo.setEnabled(bool(self._samples))
        self._sync_controls()
        self._load_sample(self.sample_combo.currentIndex())

    @staticmethod
    def _time_label(value: Any) -> str:
        try:
            seconds = float(value)
        except (TypeError, ValueError, OverflowError):
            return "时间未知"
        if not math.isfinite(seconds) or seconds < 0:
            return "时间未知"
        milliseconds = round(seconds * 1000)
        minutes, remainder = divmod(milliseconds, 60000)
        return f"{minutes:02d}:{remainder // 1000:02d}.{remainder % 1000:03d}"

    def _load_sample(self, index: int) -> None:
        self.previous_button.setEnabled(index > 0)
        self.next_button.setEnabled(0 <= index < len(self._samples) - 1)
        if not 0 <= index < len(self._samples):
            text = "尚无完整画面预览，请先生成预览后再框选。已有忽略框仍可通过右侧数值调整。"
            self.canvas.set_preview(QPixmap(), text)
            self.preview_status.setText(text)
            return
        sample = self._samples[index]
        path = sample.get("image_path")
        pixmap = QPixmap()
        try:
            loaded = bool(path) and pixmap.load(str(path))
        except (OSError, TypeError, ValueError):
            loaded = False
        if not loaded or pixmap.isNull():
            text = "此预览帧无法读取，文件可能缺失或损坏。请切换其他时间点，或重新生成完整画面预览。"
            self.canvas.set_preview(QPixmap(), text)
            self.preview_status.setText(text)
            return
        self.canvas.set_preview(pixmap)
        text = f"第 {index + 1}/{len(self._samples)} 帧 · {pixmap.width()} × {pixmap.height()} 像素；忽略框按整幅画面归一化保存。"
        if len(self._samples) == 1:
            text += " 目前仅有 1 个时间点，建议补充预览确认红框不会遮住歌词。"
        self.preview_status.setText(text)

    def _sync_controls(self, *_: Any) -> None:
        regions = self.canvas.regions()
        selected = self.canvas.selected_index()
        blocker = QSignalBlocker(self.region_list)
        self.region_list.clear()
        for index, region in enumerate(regions):
            self.region_list.addItem(
                f"{index + 1}  位置 {region.x * 100:.2f}%, {region.y * 100:.2f}%\n"
                f"    大小 {region.width * 100:.2f}% × {region.height * 100:.2f}%"
            )
        self.region_list.setCurrentRow(selected)
        del blocker
        self.delete_button.setEnabled(selected >= 0)
        self.clear_button.setEnabled(bool(regions))
        region = regions[selected] if selected >= 0 else None
        for key, spin in self.coordinate_spins.items():
            spin.setEnabled(region is not None)
            blocker = QSignalBlocker(spin)
            if region is not None:
                limit = {
                    "x": 1.0 - region.width,
                    "y": 1.0 - region.height,
                    "width": 1.0 - region.x,
                    "height": 1.0 - region.y,
                }[key]
                spin.setMaximum(max(spin.minimum(), limit * 100))
                spin.setValue(getattr(region, key) * 100)
            del blocker

    def _edit_coordinate(self, key: str, value: float) -> None:
        selected = self.canvas.selected_index()
        if selected < 0:
            return
        region = self.canvas.regions()[selected]
        values = dict(zip(("x", "y", "width", "height"), region.as_tuple()))
        values[key] = value / 100
        if key == "x":
            values[key] = min(values[key], 1.0 - region.width)
        elif key == "y":
            values[key] = min(values[key], 1.0 - region.height)
        updated = _bounded_roi(**values)
        if updated is not None:
            self.canvas.replace_selected(updated)

    def regions(self) -> tuple[ROI, ...]:
        """Return the current normalized regions as an immutable snapshot."""
        return self.canvas.regions()

    def done(self, result: int) -> None:
        if result == QDialog.DialogCode.Accepted:
            for spin in self.coordinate_spins.values():
                spin.interpretText()
            self.canvas._cancel_gesture()
        else:
            self.canvas.set_regions(self._original_regions)
        super().done(result)
