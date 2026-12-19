from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QCloseEvent, QColor, QDesktopServices, QFont, QFontDatabase, QIcon
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QMessageBox, QScrollArea, QStyle, QStyleFactory,
    QStyleOptionSlider, QStyleOptionSpinBox,
)

from video2lrc_ui.main_window import MainWindow
from video2lrc_ui.app import application_icon_path
from video2lrc_ui.models import ROI
from video2lrc_ui.process_runner import RunnerState
from video2lrc_ui.theme import COLORS, apply_theme


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    instance.setApplicationName("Video2LRC-Test")
    apply_theme(instance)
    return instance


def _settings(tmp_path: Path, name: str) -> QSettings:
    return QSettings(str(tmp_path / f"{name}.ini"), QSettings.Format.IniFormat)


def test_application_icon_is_loadable(app: QApplication) -> None:
    path = application_icon_path()

    assert app is QApplication.instance()
    assert path.is_file()
    assert not QIcon(str(path)).isNull()


def test_default_workdir_matches_frozen_cli_root(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    window = MainWindow(settings=_settings(tmp_path, "workdir"))

    assert window._default_workdir() == tmp_path / "Video2LRC" / "work"
    window.close()


def test_window_builds_stable_desktop_layout(
    app: QApplication,
    tmp_path: Path,
) -> None:
    window = MainWindow(settings=_settings(tmp_path, "layout"))
    window.resize(1180, 760)
    window.show()
    app.processEvents()

    assert window.minimumWidth() == 720
    assert window.minimumHeight() == 600
    assert window.main_splitter.count() == 2
    assert window.result_tabs.count() == 2
    assert window.log_view.maximumBlockCount() == 2000
    assert window.run_button.height() >= 38
    assert window.cancel_button.isEnabled() is False
    window.close()


def test_window_maps_bottom_and_custom_roi_to_job_spec(
    app: QApplication,
    tmp_path: Path,
) -> None:
    video = tmp_path / "示例 & 视频.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "roi"))

    bottom = window._build_job_spec()
    assert bottom.crop_bottom_ratio == pytest.approx(0.4)
    assert bottom.roi is None

    window.roi_mode.setCurrentIndex(window.roi_mode.findData("custom"))
    app.processEvents()
    custom = window._build_job_spec()
    assert isinstance(custom.roi, ROI)
    assert custom.roi.as_tuple() == pytest.approx((0.18, 0.76, 0.78, 0.22))
    assert custom.crop_bottom_ratio is None
    window.close()


def test_existing_output_requires_explicit_overwrite(
    app: QApplication,
    tmp_path: Path,
) -> None:
    video = tmp_path / "song.mp4"
    output = tmp_path / "song.lrc"
    video.write_bytes(b"video")
    output.write_text("[00:00.00]歌词\n", encoding="utf-8")
    window = MainWindow(video, settings=_settings(tmp_path, "overwrite"))
    app.processEvents()

    assert window.run_button.isEnabled() is False
    assert window.banner.status() == "warning"

    window.force_check.setChecked(True)
    app.processEvents()
    assert window.run_button.isEnabled() is True
    window.close()


def test_start_preview_passes_validated_spec_without_shell(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "video with spaces & symbols.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "preview"))
    calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        window.runner,
        "start",
        lambda spec, preview=False: calls.append((spec, preview)) or "job-id",
    )

    window._start_preview()

    assert len(calls) == 1
    spec, preview = calls[0]
    assert preview is True
    assert str(spec.video_path) == str(video)
    window.close()


def test_changing_video_preserves_custom_output(
    app: QApplication,
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    custom = tmp_path / "custom-name.lrc"
    window = MainWindow(first, settings=_settings(tmp_path, "custom-output"))
    window.output_field.set_path(custom)

    window.set_video_path(second)
    app.processEvents()

    assert window.output_field.path() == str(custom)
    window.close()


def test_reset_parameters_requires_confirmation_and_preserves_paths(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "keep-video.mp4"
    output = tmp_path / "keep-output.lrc"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "reset-parameters"))
    window.output_field.set_path(output)

    window.roi_mode.setCurrentIndex(window.roi_mode.findData("custom"))
    window.bottom_ratio.setValue(70)
    window.active_row.setCurrentIndex(window.active_row.findData("bottom"))
    for key, value in {"x": 5.0, "y": 60.0, "width": 80.0, "height": 30.0}.items():
        window.roi_spins[key].setValue(value)
    window.fps.setValue(10.0)
    window.workers.setValue(window.workers.maximum())
    window.style_combo.setCurrentIndex(window.style_combo.findData("typewriter"))
    window.offset_ms.setValue(5_000)
    window.confidence.setValue(75)
    window.same_threshold.setValue(70)
    window.confirm_frames.setValue(5)
    window.min_gap_ms.setValue(2_000)
    window.max_blank_frames.setValue(8)
    window.resume_check.setChecked(False)
    window.keep_workdir_check.setChecked(True)
    window.force_check.setChecked(True)
    window.strict_check.setChecked(True)
    window.advanced.set_expanded(True)

    responses = iter(
        (QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_args, **_kwargs: next(responses),
    )

    window.reset_parameters_button.click()
    assert window.fps.value() == 10.0

    window.reset_parameters_button.click()
    app.processEvents()

    assert window.video_field.path() == str(video)
    assert window.output_field.path() == str(output)
    assert window.roi_mode.currentData() == "bottom"
    assert window.bottom_ratio.value() == 40
    assert window.active_row.currentData() == "auto"
    assert {key: spin.value() for key, spin in window.roi_spins.items()} == {
        "x": 18.0,
        "y": 76.0,
        "width": 78.0,
        "height": 22.0,
    }
    assert window.fps.value() == 4.0
    assert window.workers.value() == min(4, window.workers.maximum())
    assert window.style_combo.currentData() == "line"
    assert window.offset_ms.value() == 0
    assert window.confidence.value() == 50
    assert window.same_threshold.value() == 90
    assert window.confirm_frames.value() == 2
    assert window.min_gap_ms.value() == 800
    assert window.max_blank_frames.value() == 2
    assert window.resume_check.isChecked() is True
    assert window.keep_workdir_check.isChecked() is False
    assert window.force_check.isChecked() is False
    assert window.strict_check.isChecked() is False
    assert window.advanced.is_expanded() is False
    assert "参数已恢复" in window.statusBar().currentMessage()
    window.close()


def test_running_job_disables_and_rejects_drag_and_drop(
    app: QApplication,
    tmp_path: Path,
) -> None:
    video = tmp_path / "running.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "active-drop"))

    class IgnoredEvent:
        ignored = False

        def ignore(self) -> None:
            self.ignored = True

        def mimeData(self):  # noqa: N802
            raise AssertionError("active-state handlers must not inspect dropped data")

    window.runner._set_state(RunnerState.RUNNING)
    app.processEvents()
    original_path = window.video_field.path()

    drag_event = IgnoredEvent()
    drop_event = IgnoredEvent()
    window.dragEnterEvent(drag_event)
    window.dropEvent(drop_event)

    assert window.acceptDrops() is False
    assert window.reset_parameters_button.isEnabled() is False
    assert drag_event.ignored is True
    assert drop_event.ignored is True
    assert window.video_field.path() == original_path

    window.runner._set_state(RunnerState.SUCCEEDED)
    app.processEvents()
    assert window.acceptDrops() is True
    assert window.reset_parameters_button.isEnabled() is True
    window.close()


def test_close_rechecks_runner_after_confirmation_dialog(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = MainWindow(settings=_settings(tmp_path, "close-race"))
    window.show()
    window.runner._set_state(RunnerState.RUNNING)

    def finish_while_confirming(*_args, **_kwargs):
        window.runner._set_state(RunnerState.SUCCEEDED)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", finish_while_confirming)
    close_event = QCloseEvent()

    window.closeEvent(close_event)

    assert close_event.isAccepted() is True
    assert window._close_after_finish is False
    window.close()


def test_corrupt_settings_fall_back_to_safe_defaults(
    app: QApplication,
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, "corrupt")
    invalid_values = {
        "window/geometry": "not-a-qbytearray",
        "window/main_splitter": "not-a-qbytearray",
        "window/result_splitter": "not-a-qbytearray",
        "options/bottom_ratio": "many",
        "options/fps": "nan",
        "options/workers": "999999999999999999999",
        "options/offset_ms": "999999",
        "options/resume": "sometimes",
        "options/advanced": "perhaps",
    }
    for key, value in invalid_values.items():
        settings.setValue(key, value)

    window = MainWindow(settings=settings)

    assert window.bottom_ratio.value() == 40
    assert window.fps.value() == 4.0
    assert window.workers.value() == min(4, window.workers.maximum())
    assert window.offset_ms.value() == 0
    assert window.resume_check.isChecked() is True
    assert window.advanced.is_expanded() is False
    assert all(not settings.contains(key) for key in invalid_values)
    window.close()


def test_ignore_regions_are_saved_per_video_and_sent_to_jobs(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PySide6.QtGui import QColor, QPixmap
    from PySide6.QtWidgets import QDialog
    import video2lrc_ui.main_window as window_module

    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    first.write_bytes(b"first video")
    second.write_bytes(b"second video")
    sample = tmp_path / "sample.png"
    pixmap = QPixmap(320, 180)
    pixmap.fill(QColor("white"))
    assert pixmap.save(str(sample))
    settings = _settings(tmp_path, "ignore-per-video")
    window = MainWindow(first, settings=settings)
    window._preview_samples = [{"time": 1.0, "image_path": str(sample)}]
    regions = (ROI(0, 0.6, 0.2, 0.4),)

    class AcceptedEditor:
        def __init__(self, samples, **kwargs):
            assert kwargs["regions"] == ()
            assert samples[0]["image_path"] == str(sample)

        def exec(self):
            return QDialog.DialogCode.Accepted

        def regions(self):
            return regions

    monkeypatch.setattr(window_module, "IgnoreRegionsDialog", AcceptedEditor)
    window._edit_ignore_regions()
    assert window._build_job_spec().exclude_regions == regions
    assert window.clear_ignore_regions_button.isEnabled()
    assert window.preview_label.source_pixmap().isNull() is False

    window.set_video_path(second)
    assert window._build_job_spec().exclude_regions == ()
    assert window._preview_samples == []
    window.set_video_path(first)
    assert window._build_job_spec().exclude_regions == regions
    window.close()

    reopened = MainWindow(first, settings=settings)
    assert reopened._build_job_spec().exclude_regions == regions
    reopened._clear_ignore_regions()
    assert reopened._build_job_spec().exclude_regions == ()
    reopened.set_video_path(second)
    reopened.set_video_path(first)
    assert reopened._build_job_spec().exclude_regions == ()
    reopened.close()


def test_replacing_video_at_same_path_does_not_reuse_ignore_regions(
    app: QApplication, tmp_path: Path,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"old")
    window = MainWindow(video, settings=_settings(tmp_path, "ignore-fingerprint"))
    window._exclude_regions = (ROI(0, 0, 0.2, 0.2),)
    window._save_video_regions()
    video.write_bytes(b"replacement video with different dimensions")
    window._restore_video_regions()
    assert window._exclude_regions == ()
    window.close()


def test_ignore_region_editor_cancel_keeps_current_regions(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PySide6.QtWidgets import QDialog
    import video2lrc_ui.main_window as window_module

    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "ignore-cancel"))
    original = (ROI(0, 0.7, 0.25, 0.3),)
    window._exclude_regions = original
    window._preview_samples = [{"time": 1, "image_path": "unused.png"}]

    class CancelledEditor:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return QDialog.DialogCode.Rejected

        def regions(self):
            raise AssertionError("Cancelled dialog must not change ignore regions")

    monkeypatch.setattr(window_module, "IgnoreRegionsDialog", CancelledEditor)
    window._open_ignore_regions_editor()
    assert window._exclude_regions == original
    window.close()


def test_setting_ignore_regions_generates_preview_then_opens_editor(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "ignore-preview-first"))
    starts = []
    opens = []
    monkeypatch.setattr(window.runner, "start", lambda spec, preview=False: starts.append(preview))
    monkeypatch.setattr(window, "_open_ignore_regions_editor", lambda: opens.append(True))
    window._edit_ignore_regions()
    assert starts == [True]
    assert window._edit_after_preview is True
    window.runner._state = RunnerState.SUCCEEDED
    window._on_finished(0)
    app.processEvents()
    assert opens == [True]
    assert window._edit_after_preview is False
    window.close()


def test_preview_metadata_ignores_other_videos_and_invalid_samples(
    app: QApplication, tmp_path: Path,
) -> None:
    import json
    from PySide6.QtGui import QColor, QPixmap

    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    preview = tmp_path / "preview.png"
    pixmap = QPixmap(320, 180)
    pixmap.fill(QColor("white"))
    assert pixmap.save(str(preview))
    window = MainWindow(video, settings=_settings(tmp_path, "ignore-preview-metadata"))
    metadata = {
        "video_path": str(tmp_path / "other.mp4"),
        "samples": [{"status": "ok", "image_path": str(preview), "time": 1}],
    }
    preview.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    window._on_preview_ready(str(preview))
    assert window._preview_samples == []
    metadata["video_path"] = str(video)
    metadata["samples"] = [None, {"status": "ok", "image_path": str(preview), "time": "nan"},
                           {"status": "ok", "image_path": str(preview), "time": 1}]
    preview.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    window._on_preview_ready(str(preview))
    assert len(window._preview_samples) == 1
    assert window._preview_samples[0]["time"] == 1
    window.close()


def test_invalid_video_path_does_not_crash_ignore_region_settings(
    app: QApplication, tmp_path: Path,
) -> None:
    window = MainWindow(settings=_settings(tmp_path, "ignore-invalid-video"))
    window.set_video_path("invalid\x00video.mp4")
    assert window._video_regions_key() is None
    assert window._exclude_regions == ()
    assert window.banner.status() == "error"
    assert not window.ignore_regions_button.isEnabled()
    window.close()


def _stub_gui_process(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[object, bool]]:
    calls: list[tuple[object, bool]] = []

    def start(spec, preview=False):
        calls.append((spec, preview))
        window.runner._set_state(RunnerState.STARTING)
        window.runner._set_state(RunnerState.RUNNING)
        return "gui-test-job"

    monkeypatch.setattr(window.runner, "start", start)
    return calls


def _complete_gui_generation(window: MainWindow) -> Path:
    output = window._build_job_spec().default_output_path
    window.run_button.click()
    assert window.run_button.isEnabled() is False
    output.write_text("[00:00.00]第一句\n[00:01.00]第二句\n", encoding="utf-8")
    window.runner._set_state(RunnerState.SUCCEEDED)
    window.runner.succeeded.emit({"output_path": str(output)})
    window.runner.finished.emit(0)
    return output


def test_successful_generation_primary_button_opens_lrc_via_default_association(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "中文 song & music.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "primary-open"))
    calls = _stub_gui_process(window, monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl",
                        lambda url: opened.append(url.toLocalFile()) or True)
    try:
        output = _complete_gui_generation(window)
        assert window.run_button.text() == "打开 LRC"
        assert window.run_button.isEnabled()
        assert window.run_button.accessibleName() == "打开 LRC"
        assert window.stage_label.text() == "生成完成"
        assert window.result_summary.text() == "2 行"
        assert window.banner.status() == "success"
        assert "已生成 2 行" in window.banner.text()
        assert not window.force_check.isChecked()
        window.run_button.click()
        window.run_button.click()
        assert [Path(value) for value in opened] == [output, output]
        assert len(calls) == 1
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


@pytest.mark.parametrize("parameter", [
    "output", "roi_mode", "bottom_ratio", "active_row", "fps", "workers",
    "style_combo", "offset_ms", "confidence", "same_threshold", "confirm_frames",
    "min_gap_ms", "max_blank_frames", "resume_check", "keep_workdir_check",
    "force_check", "strict_check", "ignore_regions",
])
def test_changed_generation_parameters_restore_generate_button(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    parameter: str,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "changed-" + parameter))
    _stub_gui_process(window, monkeypatch)
    try:
        _complete_gui_generation(window)
        if parameter == "output":
            window.output_field.set_path(tmp_path / "different.lrc")
        elif parameter == "ignore_regions":
            window._exclude_regions = (ROI(0, 0, 0.1, 0.1),)
            window._validate_form()
        elif parameter in {"roi_mode", "active_row", "style_combo"}:
            widget = getattr(window, parameter)
            widget.setCurrentIndex((widget.currentIndex() + 1) % widget.count())
        elif parameter.endswith("_check"):
            widget = getattr(window, parameter)
            widget.setChecked(not widget.isChecked())
        else:
            widget = getattr(window, parameter)
            step = widget.singleStep()
            target = (
                widget.value() + step
                if widget.value() + step <= widget.maximum()
                else widget.value() - step
            )
            widget.setValue(target)
        assert window.run_button.text() == "生成 LRC"
        assert not window.open_lrc_button.isEnabled()
        assert not window.copy_lrc_button.isEnabled()
        assert not window.open_output_folder_button.isEnabled()
        assert window._output_path is None
        assert window.lrc_preview.toPlainText() == ""
        if parameter in {"output", "force_check"}:
            assert window.run_button.isEnabled()
        else:
            assert not window.run_button.isEnabled()
            assert window.banner.status() == "warning"
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_changing_video_restores_generate_button_and_never_opens_previous_result(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    window = MainWindow(first, settings=_settings(tmp_path, "primary-change-video"))
    calls = _stub_gui_process(window, monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl",
                        lambda url: opened.append(url.toLocalFile()) or True)
    try:
        _complete_gui_generation(window)
        window.set_video_path(second)
        assert window.run_button.text() == "生成 LRC"
        assert window.run_button.isEnabled()
        assert not window.open_lrc_button.isEnabled()
        assert window._output_path is None
        window.open_lrc_button.click()
        window._open_lrc()
        assert opened == []
        window.run_button.click()
        assert len(calls) == 2
        assert Path(calls[-1][0].video_path) == second
        assert opened == []
        window.runner._set_state(RunnerState.CANCELLED)
        window.runner.cancelled.emit("任务已取消")
        window.runner.finished.emit(130)
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_preview_only_does_not_turn_primary_button_into_open(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "preview.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "primary-preview"))
    calls = _stub_gui_process(window, monkeypatch)
    try:
        window.preview_button.click()
        assert window.run_button.text() == "预览中…"
        assert not window.run_button.isEnabled()
        window.runner._set_state(RunnerState.SUCCEEDED)
        window.runner.succeeded.emit({"status": "preview_complete"})
        window.runner.finished.emit(0)
        assert calls[0][1] is True
        assert window.run_button.text() == "生成 LRC"
        assert window.run_button.isEnabled()
        assert not window.open_lrc_button.isEnabled()
        assert window.stage_label.text() == "区域预览完成"
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_preview_after_generation_temporarily_disables_open_then_restores_it(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "primary-preview-after-run"))
    _stub_gui_process(window, monkeypatch)
    try:
        _complete_gui_generation(window)
        window.preview_button.click()
        assert window.run_button.text() == "预览中…"
        assert not window.run_button.isEnabled()
        window.runner._set_state(RunnerState.SUCCEEDED)
        window.runner.succeeded.emit({"status": "preview_complete"})
        window.runner.finished.emit(0)
        assert window.run_button.text() == "打开 LRC"
        assert window.run_button.isEnabled()
        assert window.banner.status() == "success"
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


@pytest.mark.parametrize("outcome", ["failed", "cancelled", "missing", "unreadable"])
def test_unsuccessful_generation_never_offers_open_lrc(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "primary-" + outcome))
    _stub_gui_process(window, monkeypatch)
    try:
        window.run_button.click()
        assert window.run_button.text() == "生成中…"
        assert not window.run_button.isEnabled()
        if outcome in {"missing", "unreadable"}:
            output = window._build_job_spec().default_output_path
            if outcome == "unreadable":
                output.write_bytes(b"\xff\xfe\xfa")
            window.runner._set_state(RunnerState.SUCCEEDED)
            window.runner.succeeded.emit({"output_path": str(output)})
            window.runner.finished.emit(0)
        else:
            state = RunnerState.FAILED if outcome == "failed" else RunnerState.CANCELLED
            window.runner._set_state(state)
            if outcome == "failed":
                window.runner.failed.emit("识别失败")
            else:
                window.runner.cancelled.emit("任务已取消")
            window.runner.finished.emit(1)
        assert window.run_button.text() == "生成 LRC"
        assert not window.open_lrc_button.isEnabled()
        assert window.stage_label.text() in {"处理失败", "已取消"}
        if outcome != "cancelled":
            assert window.banner.status() == "error"
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_deleted_generated_lrc_is_not_opened_and_can_be_regenerated(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "primary-deleted-output"))
    calls = _stub_gui_process(window, monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl",
                        lambda url: opened.append(url.toLocalFile()) or True)
    try:
        output = _complete_gui_generation(window)
        output.unlink()
        window.run_button.click()
        assert opened == []
        assert len(calls) == 2
        assert window.run_button.text() == "生成中…"
        window.runner._set_state(RunnerState.CANCELLED)
        window.runner.cancelled.emit("任务已取消")
        window.runner.finished.emit(130)
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


@pytest.mark.parametrize("replacement", ["different_size", "same_size", "same_metadata"])
def test_replacing_video_at_same_path_invalidates_lrc(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    replacement: str,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"first")
    window = MainWindow(video, settings=_settings(tmp_path, "lrc-fingerprint-" + replacement))
    _stub_gui_process(window, monkeypatch)
    try:
        window._exclude_regions = (ROI(0, 0, 0.1, 0.1),)
        window._save_video_regions()
        window._validate_form()
        _complete_gui_generation(window)
        original = video.stat()
        if replacement == "same_metadata":
            new_file = tmp_path / "replacement.mp4"
            new_file.write_bytes(b"other")
            os.utime(new_file, ns=(original.st_atime_ns, original.st_mtime_ns))
            new_file.replace(video)
        else:
            video.write_bytes(b"other" if replacement == "same_size" else b"long replacement video")
            os.utime(video, ns=(original.st_atime_ns, original.st_mtime_ns + 2_000_000_000))
        window.set_video_path(video)
        assert window.run_button.text() == "生成 LRC"
        assert not window.open_lrc_button.isEnabled()
        assert not window.copy_lrc_button.isEnabled()
        assert window._output_path is None
        assert window.lrc_preview.toPlainText() == ""
        if replacement != "same_metadata":
            assert window._exclude_regions == ()
        assert window._preview_samples == []
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_toolbar_open_rechecks_video_fingerprint_before_opening(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "toolbar-source-replaced"))
    _stub_gui_process(window, monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl",
                        lambda url: opened.append(url.toLocalFile()) or True)
    try:
        _complete_gui_generation(window)
        video.write_bytes(b"replacement without reselecting")
        window.open_lrc_button.click()
        assert opened == []
        assert window.run_button.text() == "生成 LRC"
        assert not window.open_lrc_button.isEnabled()
        assert window._output_path is None
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_preview_success_with_output_path_never_promotes_an_existing_lrc(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "preview.mp4"
    video.write_bytes(b"video")
    other_lrc = tmp_path / "other.lrc"
    other_lrc.write_text("[00:00.00]旧歌词\n", encoding="utf-8")
    window = MainWindow(video, settings=_settings(tmp_path, "preview-with-lrc"))
    _stub_gui_process(window, monkeypatch)
    try:
        window.preview_button.click()
        window.runner._set_state(RunnerState.SUCCEEDED)
        window.runner.succeeded.emit({"output_path": str(other_lrc)})
        window.runner.finished.emit(0)
        assert window.run_button.text() == "生成 LRC"
        assert window.run_button.isEnabled()
        assert not window.open_lrc_button.isEnabled()
        assert window._output_path is None
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


@pytest.mark.parametrize("coordinate", ["x", "y", "width", "height"])
def test_custom_roi_change_immediately_invalidates_completed_lrc(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coordinate: str,
) -> None:
    video = tmp_path / "roi.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "completed-roi-" + coordinate))
    _stub_gui_process(window, monkeypatch)
    try:
        window.roi_mode.setCurrentIndex(window.roi_mode.findData("custom"))
        _complete_gui_generation(window)
        spin = window.roi_spins[coordinate]
        spin.setValue(spin.value() + spin.singleStep())
        assert window.run_button.text() == "生成 LRC"
        assert not window.open_lrc_button.isEnabled()
        assert window._output_path is None
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_video_replaced_while_running_does_not_publish_stale_lrc_actions(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "running.mp4"
    video.write_bytes(b"first video")
    window = MainWindow(video, settings=_settings(tmp_path, "replaced-while-running"))
    _stub_gui_process(window, monkeypatch)
    try:
        window.run_button.click()
        video.write_bytes(b"replacement during generation")
        output = window._build_job_spec().default_output_path
        output.write_text("[00:00.00]旧视频歌词\n", encoding="utf-8")
        window.runner._set_state(RunnerState.SUCCEEDED)
        window.runner.succeeded.emit({"output_path": str(output)})
        window.runner.finished.emit(0)
        assert window.run_button.text() == "生成 LRC"
        assert not window.open_lrc_button.isEnabled()
        assert window._output_path is None
        assert window.banner.status() == "warning"
        assert "视频或参数已变化" in window.banner.text()
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_default_lrc_association_failure_is_reported_without_regenerating(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "association-failure"))
    calls = _stub_gui_process(window, monkeypatch)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda _url: False)
    try:
        _complete_gui_generation(window)
        window.run_button.click()
        assert window.run_button.text() == "打开 LRC"
        assert window.run_button.isEnabled()
        assert window.banner.status() == "error"
        assert "默认关联程序" in window.banner.text()
        assert len(calls) == 1
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_cancelling_and_start_failure_keep_primary_action_consistent(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "song.mp4"
    video.write_bytes(b"video")
    window = MainWindow(video, settings=_settings(tmp_path, "cancelling-and-start-failure"))
    _stub_gui_process(window, monkeypatch)
    try:
        window.run_button.click()
        window.runner._set_state(RunnerState.CANCELLING)
        assert window.run_button.text() == "正在取消…"
        assert not window.run_button.isEnabled()
        assert not window.cancel_button.isEnabled()
        window.runner._set_state(RunnerState.CANCELLED)
        window.runner.cancelled.emit("任务已取消")
        window.runner.finished.emit(130)
        assert window.run_button.text() == "生成 LRC"
        assert window.run_button.isEnabled()

        def fail_to_start(*_args, **_kwargs):
            raise RuntimeError("测试：进程无法启动")

        monkeypatch.setattr(window.runner, "start", fail_to_start)
        window.run_button.click()
        assert window.run_button.text() == "生成 LRC"
        assert window.run_button.isEnabled()
        assert window.banner.status() == "error"
        assert "进程无法启动" in window.banner.text()
    finally:
        if window.runner.is_running:
            window.runner._set_state(RunnerState.CANCELLED)
        window.close()


def test_windows11_main_window_numeric_buttons_receive_real_mouse_clicks(
    app: QApplication, tmp_path: Path,
) -> None:
    if "windows11" not in QStyleFactory.keys():
        pytest.skip("Windows 11 style is unavailable on this platform")
    original_style = app.style().objectName() or "Fusion"
    original_font = app.font()
    # The offscreen plugin cannot discover Windows fonts; mirror the bootstrap
    # font only for this layout QA without changing the application theme.
    fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    font_id = -1
    for font_filename, family_hint in (
        ("msyh.ttc", "Microsoft YaHei UI"),
        ("segoeui.ttf", "Segoe UI"),
        ("arial.ttf", "Arial"),
    ):
        font_path = fonts_dir / font_filename
        if font_path.is_file():
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            if font_id >= 0:
                families = QFontDatabase.applicationFontFamilies(font_id)
                family = family_hint if family_hint in families else (families[0] if families else family_hint)
                app.setFont(QFont(family, 9))
                break
    app.setStyle("windows11")
    apply_theme(app)
    window = MainWindow(settings=_settings(tmp_path, "native-spin-mouse"))
    try:
        window.resize(720, 600)
        window.advanced.set_expanded(True)
        window.show()
        app.processEvents()
        scroll = window.findChild(QScrollArea, "settingsScroll")
        assert scroll is not None

        def click_arrows(box):
            scroll.ensureWidgetVisible(box)
            app.processEvents()
            original = box.value()
            step = box.singleStep()
            if original + step <= box.maximum():
                sequence = (
                    (QStyle.SubControl.SC_SpinBoxUp, original + step),
                    (QStyle.SubControl.SC_SpinBoxDown, original),
                )
            else:
                sequence = (
                    (QStyle.SubControl.SC_SpinBoxDown, original - step),
                    (QStyle.SubControl.SC_SpinBoxUp, original),
                )
            for control, expected in sequence:
                option = QStyleOptionSpinBox()
                box.initStyleOption(option)
                rect = box.style().subControlRect(
                    QStyle.ComplexControl.CC_SpinBox, option, control, box,
                )
                global_point = box.mapToGlobal(rect.center())
                receiver = app.widgetAt(global_point)
                assert receiver is box
                QTest.mouseClick(receiver, Qt.MouseButton.LeftButton,
                                 pos=receiver.mapFromGlobal(global_point))
                assert box.value() == pytest.approx(expected)

        for box in (window.bottom_ratio, window.fps, window.workers, window.offset_ms,
                    window.confidence, window.same_threshold, window.confirm_frames,
                    window.min_gap_ms, window.max_blank_frames):
            click_arrows(box)
        window.roi_mode.setCurrentIndex(window.roi_mode.findData("custom"))
        for box in window.roi_spins.values():
            click_arrows(box)
    finally:
        window.close()
        app.setStyle(original_style)
        app.setFont(original_font)
        if font_id >= 0:
            QFontDatabase.removeApplicationFont(font_id)
        apply_theme(app)


@pytest.mark.parametrize("size", [(720, 600), (1180, 760)])
def test_settings_and_lrc_scrollbars_show_tracks_and_both_borders_in_window(
    app: QApplication, tmp_path: Path, size: tuple[int, int],
) -> None:
    window = MainWindow(settings=_settings(tmp_path, "scrollbar-window"))
    window.resize(*size)
    window.advanced.set_expanded(True)
    window.lrc_preview.setPlainText("\n".join("[00:00.00]" + "歌词" * 200 for _ in range(200)))
    window.show()
    app.processEvents()
    try:
        settings_scroll = window.findChild(QScrollArea, "settingsScroll")
        assert settings_scroll is not None
        for bar in (settings_scroll.verticalScrollBar(),
                    window.lrc_preview.verticalScrollBar(),
                    window.lrc_preview.horizontalScrollBar()):
            assert bar.isVisible() and bar.maximum() > 0
            option = QStyleOptionSlider()
            bar.initStyleOption(option)
            track = bar.style().subControlRect(
                QStyle.ComplexControl.CC_ScrollBar, option,
                QStyle.SubControl.SC_ScrollBarAddPage, bar,
            )
            image = bar.grab().toImage()
            ratio = image.devicePixelRatio()

            def color_at(point):
                return image.pixelColor(int((point.x() + 0.5) * ratio),
                                        int((point.y() + 0.5) * ratio))

            assert color_at(track.center()) == QColor(COLORS["scrollbar_track"])
            if bar.orientation() == Qt.Orientation.Vertical:
                points = [QPoint(0, track.center().y()),
                          QPoint(bar.width() - 1, track.center().y())]
            else:
                points = [QPoint(track.center().x(), 0),
                          QPoint(track.center().x(), bar.height() - 1)]
            assert all(color_at(point) == QColor(COLORS["border_strong"]) for point in points)
    finally:
        window.close()
