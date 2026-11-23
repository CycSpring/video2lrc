from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import events
import ocr


BOX_TOP_LEFT = [[0, 10], [20, 10], [20, 20], [0, 20]]
BOX_TOP_RIGHT = [[25, 10], [50, 10], [50, 20], [25, 20]]
BOX_BOTTOM = [[5, 40], [80, 40], [80, 52], [5, 52]]


def test_adapt_current_output_object_and_numpy_values() -> None:
    np = pytest.importorskip("numpy")
    result = SimpleNamespace(
        boxes=np.asarray([BOX_TOP_LEFT, BOX_BOTTOM]),
        txts=("上行", "下行"),
        scores=(np.float32(0.91), np.float64(0.82)),
    )

    adapted = ocr.adapt_rapidocr_result(result)

    assert adapted == [
        {"text": "上行", "confidence": pytest.approx(0.91), "box": BOX_TOP_LEFT},
        {"text": "下行", "confidence": pytest.approx(0.82), "box": BOX_BOTTOM},
    ]
    json.dumps(adapted, ensure_ascii=False)


def test_adapt_legacy_tuple_and_mapping_formats() -> None:
    legacy = ([[BOX_TOP_LEFT, "第一句", 0.95], [BOX_BOTTOM, "第二句", 0.88]], 0.123)
    mapping = {
        "dt_polys": [BOX_TOP_LEFT],
        "rec_texts": ["映射结果"],
        "rec_scores": [0.77],
    }

    assert [item["text"] for item in ocr.adapt_rapidocr_result(legacy)] == [
        "第一句",
        "第二句",
    ]
    assert ocr.adapt_rapidocr_result(mapping)[0]["confidence"] == pytest.approx(0.77)


def test_group_visual_lines_sorts_y_then_x_and_keeps_rows_separate() -> None:
    items = [
        {"text": "下句", "confidence": 0.8, "box": BOX_BOTTOM},
        {"text": "世界", "confidence": 0.9, "box": BOX_TOP_RIGHT},
        {"text": "你好", "confidence": 0.95, "box": BOX_TOP_LEFT},
    ]

    lines = ocr.group_visual_lines(items)

    assert [line["text"] for line in lines] == ["你好世界", "下句"]
    assert lines[0]["source_indices"] == [2, 1]
    assert len(lines[0]["items"]) == 2
    assert len(lines[1]["items"]) == 1


def test_active_row_selection_honors_manual_and_band_modes() -> None:
    lines = ocr.group_visual_lines(
        [
            {"text": "上面", "confidence": 0.99, "box": BOX_TOP_LEFT},
            {"text": "下面活动行", "confidence": 0.70, "box": BOX_BOTTOM},
        ]
    )

    assert ocr.select_active_row(lines, "top")["text"] == "上面"
    assert ocr.select_active_row(lines, "bottom")["text"] == "下面活动行"
    assert ocr.select_active_row(lines, "auto")["text"] == "下面活动行"
    assert ocr.select_active_row(
        lines,
        "auto",
        active_band=(0.1, 0.4),
        frame_height=100,
    )["text"] == "上面"
    with pytest.raises(ValueError, match="active_row"):
        ocr.select_active_row(lines, "middle")


def test_process_output_filters_low_confidence_without_joining_two_rows() -> None:
    result = [
        [BOX_TOP_LEFT, "低分水印", 0.2],
        [BOX_TOP_RIGHT, "上行", 0.85],
        [BOX_BOTTOM, "下行歌词", 0.92],
    ]

    processed = ocr.process_ocr_output(
        result,
        confidence_threshold=0.5,
        active_row="bottom",
    )

    assert processed["text"] == "下行歌词"
    assert len(processed["visual_lines"]) == 2
    assert [item["text"] for item in processed["items"]] == ["上行", "下行歌词"]
    assert processed["rejected_items"][0]["item"]["text"] == "低分水印"
    assert processed["status"] == "ok"


def test_all_low_confidence_items_are_explicitly_recorded() -> None:
    processed = ocr.process_ocr_output(
        [[BOX_TOP_LEFT, "模糊", 0.3]], confidence_threshold=0.5
    )

    assert processed["status"] == "low_confidence"
    assert processed["text"] == ""
    assert processed["raw_items"][0]["text"] == "模糊"
    assert processed["items"] == []


def test_create_engine_uses_current_params_and_thread_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class CurrentRapidOCR:
        def __init__(self, config_path: str | None = None, params: dict[str, Any] | None = None):
            captured["config_path"] = config_path
            captured["params"] = params

    monkeypatch.setattr(ocr, "_load_rapidocr_class", lambda: CurrentRapidOCR)
    engine = ocr.create_ocr_engine(
        {"config_path": "custom.yaml", "Global.text_score": 0.6}, ort_threads=2
    )

    assert isinstance(engine, CurrentRapidOCR)
    assert captured["config_path"] == "custom.yaml"
    assert captured["params"]["Global.text_score"] == 0.6
    assert captured["params"]["EngineConfig.onnxruntime.intra_op_num_threads"] == 2
    assert captured["params"]["EngineConfig.onnxruntime.inter_op_num_threads"] == 1


def test_create_engine_supports_legacy_keyword_constructor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class LegacyRapidOCR:
        def __init__(self, det_use_cuda: bool = False):
            captured["det_use_cuda"] = det_use_cuda

    monkeypatch.setattr(ocr, "_load_rapidocr_class", lambda: LegacyRapidOCR)
    engine = ocr.create_ocr_engine({"det_use_cuda": True})

    assert isinstance(engine, LegacyRapidOCR)
    assert captured == {"det_use_cuda": True}


def test_create_engine_maps_current_text_score_for_legacy_constructor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class LegacyRapidOCR:
        def __init__(self, text_score: float = 0.5):
            captured["text_score"] = text_score

    monkeypatch.setattr(ocr, "_load_rapidocr_class", lambda: LegacyRapidOCR)
    ocr.create_ocr_engine({"Global.text_score": 0.1})

    assert captured == {"text_score": 0.1}


def test_missing_dependency_error_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> type[Any]:
        raise ocr.OCRDependencyError(
            "RapidOCR is unavailable. Install the 'rapidocr' and 'onnxruntime' packages."
        )

    monkeypatch.setattr(ocr, "_load_rapidocr_class", missing)
    with pytest.raises(ocr.OCRDependencyError) as error:
        ocr.create_ocr_engine()

    assert "rapidocr" in str(error.value)
    assert "onnxruntime" in str(error.value)


def test_ocr_frame_passes_unicode_path_and_returns_plain_dict(tmp_path: Path) -> None:
    frame = tmp_path / "中文 帧.png"
    frame.write_bytes(b"png")
    seen: list[str] = []

    class Engine:
        def __call__(self, path: str) -> list[list[Any]]:
            seen.append(path)
            return [[BOX_BOTTOM, "歌词", 0.93]]

    result = ocr.ocr_frame(frame, 1.25, engine=Engine())

    assert seen == [str(frame.resolve())]
    assert result["frame"] == frame.name
    assert result["time"] == 1.25
    assert result["text"] == "歌词"
    assert result["box"] == BOX_BOTTOM
    assert result["selected_box"] == BOX_BOTTOM
    assert result["status"] == "ok"
    json.dumps(result, ensure_ascii=False)


def test_ocr_frame_passes_text_score_to_early_rapidocr_call_api(tmp_path: Path) -> None:
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"png")
    seen: list[float] = []

    class EarlyRapidOCR:
        def __call__(self, _path: str, text_score: float = 0.5) -> list[list[Any]]:
            seen.append(text_score)
            return [[BOX_BOTTOM, "淡色歌词", 0.2]]

    result = ocr.ocr_frame(
        frame,
        engine=EarlyRapidOCR(),
        engine_kwargs={"Global.text_score": 0.1},
        confidence_threshold=0.1,
    )

    assert seen == [0.1]
    assert result["text"] == "淡色歌词"


def test_ocr_frame_records_failure_instead_of_aborting(tmp_path: Path) -> None:
    frame = tmp_path / "bad.png"
    frame.write_bytes(b"png")

    class BrokenEngine:
        def __call__(self, _path: str) -> object:
            raise RuntimeError("inference failed")

    result = ocr.ocr_frame(frame, 2.0, engine=BrokenEngine())

    assert result["status"] == "error"
    assert result["box"] is None
    assert result["selected_box"] is None
    assert result["error"] == {
        "stage": "ocr",
        "type": "RuntimeError",
        "message": "inference failed",
    }
    assert ocr.failed_frames([result]) == [
        {
            "frame": "bad.png",
            "path": str(frame.resolve()),
            "time": 2.0,
            "error": result["error"],
        }
    ]
    json.dumps(result)


def test_normalize_extractor_result_uses_index_times_and_fixed_defaults(tmp_path: Path) -> None:
    paths = [tmp_path / f"{number:06d}.png" for number in (1, 2, 3)]
    for path in paths:
        path.write_bytes(b"png")
    explicit = {
        "frame_index": [
            {"frame": paths[0].name, "path": str(paths[0]), "time": 7.5},
            {"frame": paths[1].name, "path": str(paths[1]), "time": 7.75},
        ]
    }

    assert [item["time"] for item in ocr.normalize_frame_specs(explicit)] == [7.5, 7.75]
    assert [item["time"] for item in ocr.normalize_frame_specs(paths, fps=4)] == [
        0.0,
        0.25,
        0.5,
    ]


def test_ocr_all_frames_single_worker_reuses_engine_and_records_failed_frame(
    tmp_path: Path,
) -> None:
    frames = [tmp_path / "000001.png", tmp_path / "000002.png"]
    for frame in frames:
        frame.write_bytes(b"png")

    class Engine:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, path: str) -> list[list[Any]]:
            self.calls += 1
            if path.endswith("000002.png"):
                raise ValueError("bad image")
            return [[BOX_BOTTOM, "成功", 0.9]]

    engine = Engine()
    progress: list[tuple[int, int, str]] = []
    results = ocr.ocr_all_frames(
        frames,
        workers=1,
        engine=engine,
        progress_callback=lambda done, total, result: progress.append(
            (done, total, result["status"])
        ),
    )

    assert engine.calls == 2
    assert [result["status"] for result in results] == ["ok", "error"]
    assert progress == [(1, 2, "ok"), (2, 2, "error")]


def test_process_pool_is_configured_with_windows_safe_initializer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = [tmp_path / "000001.png", tmp_path / "000002.png"]
    for frame in frames:
        frame.write_bytes(b"png")
    captured: dict[str, Any] = {}

    class Engine:
        def __call__(self, _path: str) -> list[list[Any]]:
            return [[BOX_BOTTOM, "并行", 0.9]]

    class ImmediateFuture:
        def __init__(self, value: dict[str, Any]):
            self.value = value

        def result(self) -> dict[str, Any]:
            return self.value

        def cancel(self) -> bool:
            return True

    class FakeExecutor:
        def __init__(
            self,
            max_workers: int,
            initializer: Any,
            initargs: tuple[Any, ...],
        ) -> None:
            captured.update(
                max_workers=max_workers,
                initializer=initializer,
                initargs=initargs,
            )
            ocr._WORKER_ENGINE = Engine()

        def submit(self, function: Any, *args: Any) -> ImmediateFuture:
            return ImmediateFuture(function(*args))

        def shutdown(self, **kwargs: Any) -> None:
            captured["shutdown"] = kwargs

    monkeypatch.setattr(ocr, "_load_rapidocr_class", lambda: object)
    monkeypatch.setattr(ocr.concurrent.futures, "ProcessPoolExecutor", FakeExecutor)
    results = ocr.ocr_all_frames(
        frames,
        workers=2,
        engine_kwargs={"Global.text_score": 0.6},
        ort_threads=2,
    )

    assert captured["max_workers"] == 2
    assert captured["initializer"] is ocr.initialize_ocr_worker
    assert captured["initargs"] == ({"Global.text_score": 0.6}, 2)
    assert captured["shutdown"] == {"wait": True, "cancel_futures": False}
    assert [result["text"] for result in results] == ["并行", "并行"]


def test_parallel_cancellation_is_polled_and_workers_are_joined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = [tmp_path / "000001.png", tmp_path / "000002.png"]
    for frame in frames:
        frame.write_bytes(b"png")
    captured: dict[str, Any] = {"cancelled_futures": 0}

    class PendingFuture:
        def result(self, timeout: float | None = None) -> dict[str, Any]:
            assert timeout == ocr.FUTURE_POLL_INTERVAL_SECONDS
            raise TimeoutError

        def cancel(self) -> bool:
            captured["cancelled_futures"] += 1
            return True

    class FakeExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def submit(self, _function: Any, *_args: Any) -> PendingFuture:
            return PendingFuture()

        def shutdown(self, **kwargs: Any) -> None:
            captured["shutdown"] = kwargs

    checks = 0

    def cancellation_callback() -> None:
        nonlocal checks
        checks += 1
        if checks >= 4:
            raise events.PipelineCancelled("stop")

    monkeypatch.setattr(ocr, "_load_rapidocr_class", lambda: object)
    monkeypatch.setattr(ocr.concurrent.futures, "ProcessPoolExecutor", FakeExecutor)

    with pytest.raises(events.PipelineCancelled, match="stop"):
        ocr.ocr_all_frames(
            frames,
            workers=2,
            cancellation_callback=cancellation_callback,
        )

    assert checks == 4
    assert captured["cancelled_futures"] == 2
    assert captured["shutdown"] == {"wait": True, "cancel_futures": True}


def test_initializer_creates_one_process_local_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    engines: list[object] = []

    def fake_create(_kwargs: object, *, ort_threads: int) -> object:
        engine = {"threads": ort_threads}
        engines.append(engine)
        return engine

    monkeypatch.setattr(ocr, "create_ocr_engine", fake_create)
    monkeypatch.setattr(ocr, "_configure_worker_threads", lambda _threads: None)
    ocr.initialize_ocr_worker({"x": 1}, 2)

    assert len(engines) == 1
    assert ocr._WORKER_ENGINE is engines[0]


def test_mask_removes_singer_name_beside_lyrics_before_engine_call(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.zeros((40, 100, 3), dtype=np.uint8)
    image[10:20, 0:20] = 255
    image[10:20, 25:50] = 255
    frame = tmp_path / "歌手与歌词.png"
    assert cv2.imencode(".png", image)[1].tofile(str(frame)) is None
    before = frame.read_bytes()
    seen: list[object] = []

    class PixelEngine:
        def __call__(self, source: object, text_score: float = 0.5) -> list[list[Any]]:
            seen.append(source)
            pixels = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR) if isinstance(source, str) else source
            items = []
            if pixels[10:20, 0:20].any():
                items.append([BOX_TOP_LEFT, "歌手名", 0.99])
            if pixels[10:20, 25:50].any():
                items.append([BOX_TOP_RIGHT, "真正歌词", 0.99])
            assert text_score == 0.1
            return items

    engine = PixelEngine()
    unmasked = ocr.ocr_frame(frame, engine=engine, text_score=0.1)
    masked = ocr.ocr_frame(
        frame, engine=engine, text_score=0.1, exclude_regions=((0, 0.25, 0.2, 0.25),),
    )

    assert unmasked["text"] == "歌手名真正歌词"
    assert masked["text"] == "真正歌词"
    assert [item["text"] for item in masked["raw_items"]] == ["真正歌词"]
    assert isinstance(seen[0], str)
    assert isinstance(seen[1], np.ndarray)
    assert not seen[1][10:20, 0:20].any()
    assert np.all(seen[1][10:20, 25:50] == 255)
    assert frame.read_bytes() == before


@pytest.mark.parametrize("workers", [1, 2])
def test_exclusions_and_offset_roi_reach_single_and_pool_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int,
) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from extractor import resolve_roi

    roi = resolve_roi({"display_width": 200, "display_height": 100}, (0.25, 0.4, 0.5, 0.4))
    image = np.full((40, 100, 3), 255, dtype=np.uint8)
    frames = [tmp_path / f"帧{index}.png" for index in (1, 2)]
    for frame in frames:
        cv2.imencode(".png", image)[1].tofile(str(frame))
    original_files = [frame.read_bytes() for frame in frames]
    seen: list[object] = []

    class PixelEngine:
        def run(self, pixels: object, text_score: float = 0.5) -> list[list[Any]]:
            assert not pixels[0:10, 0:20].any()
            assert np.all(pixels[10:, :] == 255)
            assert np.all(pixels[:10, 20:] == 255)
            assert text_score == 0.1
            seen.append(pixels.copy())
            pixels[:] = 0  # Even an engine mutating its input cannot alter cached PNGs.
            artifact = [[18, 0], [49, 0], [49, 10], [18, 10]]
            return [[artifact, "一", 0.9], [BOX_TOP_RIGHT, "歌词", 0.9]]

    class ImmediateFuture:
        def __init__(self, value: dict[str, Any]) -> None:
            self.value = value

        def result(self) -> dict[str, Any]:
            return self.value

    class FakeExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            monkeypatch.setattr(ocr, "_WORKER_ENGINE", PixelEngine())

        def submit(self, function: Any, *args: Any) -> ImmediateFuture:
            return ImmediateFuture(function(*args))

        def shutdown(self, **_kwargs: Any) -> None:
            pass

    monkeypatch.setattr(ocr, "_load_rapidocr_class", lambda: object)
    monkeypatch.setattr(ocr.concurrent.futures, "ProcessPoolExecutor", FakeExecutor)
    results = ocr.ocr_all_frames(
        frames, workers=workers, engine=PixelEngine() if workers == 1 else None,
        engine_kwargs={"Global.text_score": 0.1},
        exclude_regions=((0.2, 0.35, 0.15, 0.15),), resolved_roi=roi,
    )

    assert [result["text"] for result in results] == ["歌词", "歌词"]
    assert len(seen) == 2
    assert all(result["raw_items"][0]["text"] == "一" for result in results)
    assert all(result["rejected_items"][0]["reason"] == "excluded_region" for result in results)
    assert [frame.read_bytes() for frame in frames] == original_files


def test_invalid_exclusions_fail_before_starting_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_import() -> Any:
        pytest.fail("Invalid mask must fail before OCR loading or worker startup")

    monkeypatch.setattr(ocr, "_load_rapidocr_class", unexpected_import)
    with pytest.raises(ValueError, match="exclude_regions"):
        ocr.ocr_all_frames([], workers=2, exclude_regions=((0, 0, float("nan"), 1),))


class _SpawnMaskProbeEngine:
    """Small picklable engine for testing real spawned workers without models."""

    def __call__(self, pixels: Any, text_score: float = 0.5) -> list[list[Any]]:
        assert pixels.shape == (40, 100, 3)
        assert not pixels[0:10, 0:20].any()
        assert (pixels[10:, :] == 255).all()
        assert (pixels[:10, 20:] == 255).all()
        assert text_score == 0.1
        artifact = [[18, 0], [49, 0], [49, 10], [18, 10]]
        return [[artifact, "一", 0.9], [BOX_TOP_RIGHT, "子进程歌词", 0.99]]


def _initialize_spawn_mask_probe(_engine_kwargs: Any, _ort_threads: int) -> None:
    ocr._WORKER_ENGINE = _SpawnMaskProbeEngine()


def test_real_process_pool_applies_exclusions_in_spawned_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from extractor import resolve_roi

    roi = resolve_roi({"display_width": 200, "display_height": 100}, (0.25, 0.4, 0.5, 0.4))
    image = np.full((40, 100, 3), 255, dtype=np.uint8)
    frames = [tmp_path / f"实际进程{index}.png" for index in (1, 2, 3)]
    for frame in frames:
        cv2.imencode(".png", image)[1].tofile(str(frame))
    before = [frame.read_bytes() for frame in frames]
    monkeypatch.setattr(ocr, "_load_rapidocr_class", lambda: object)
    monkeypatch.setattr(ocr, "initialize_ocr_worker", _initialize_spawn_mask_probe)

    results = ocr.ocr_all_frames(
        frames, workers=2, engine_kwargs={"Global.text_score": 0.1},
        exclude_regions=((0.2, 0.35, 0.15, 0.15),), resolved_roi=roi, fail_fast=True,
    )

    assert [result["text"] for result in results] == ["子进程歌词"] * 3
    assert all(result["raw_items"][0]["text"] == "一" for result in results)
    assert all(result["rejected_items"][0]["reason"] == "excluded_region" for result in results)
    assert [result["time"] for result in results] == [0, 0.25, 0.5]
    assert [frame.read_bytes() for frame in frames] == before


def test_mask_boundary_artifact_is_rejected_before_merging_without_losing_real_lyric() -> None:
    artifact = [[526, 0], [719, 0], [716, 151], [524, 151]]
    lyric = [[743, 42], [1176, 41], [1177, 151], [744, 151]]
    raw = [[artifact, "一", 0.61171], [lyric, "如果爱没那么烦", 0.99911]]
    before = json.dumps(raw, ensure_ascii=False)

    processed = ocr.process_ocr_output(raw, exclude_rectangles=((0, 0, 538, 151),))

    assert processed["text"] == "如果爱没那么烦"
    assert processed["status"] == "ok"
    assert [item["text"] for item in processed["raw_items"]] == ["一", "如果爱没那么烦"]
    assert [item["text"] for item in processed["items"]] == ["如果爱没那么烦"]
    assert [line["text"] for line in processed["visual_lines"]] == ["如果爱没那么烦"]
    assert processed["rejected_items"][0] == {
        "item": processed["raw_items"][0], "reason": "excluded_region",
        "overlap_ratio": pytest.approx(0.06753246753246753), "overlap_threshold": 0.05,
    }
    assert json.dumps(raw, ensure_ascii=False) == before
    assert ocr.process_ocr_output(raw)["text"] == "一如果爱没那么烦"


def test_fragment_filter_keeps_tiny_overlap_and_does_not_reject_whole_visual_line() -> None:
    # The first fragment overlaps only 1%; the second merely touches the mask.
    raw = [
        [[[9, 10], [109, 10], [109, 30], [9, 30]], "保留微小交叠", 0.99],
        [[[10, 10], [110, 10], [110, 30], [10, 30]], "保留相邻歌词", 0.99],
    ]
    processed = ocr.process_ocr_output(raw, exclude_rectangles=((0, 0, 10, 40),))
    assert len(processed["items"]) == 2
    assert len(processed["visual_lines"]) == 1
    assert processed["rejected_items"] == []


def test_all_masked_fragments_are_empty_without_claiming_low_confidence() -> None:
    processed = ocr.process_ocr_output(
        [[BOX_TOP_LEFT, "黑边伪字", 0.99]], exclude_rectangles=((0, 0, 20, 30),),
    )
    assert processed["status"] == "empty"
    assert processed["text"] == ""
    assert processed["items"] == processed["visual_lines"] == []
    assert processed["raw_items"][0]["text"] == "黑边伪字"
    assert processed["rejected_items"][0]["reason"] == "excluded_region"


@pytest.mark.parametrize("threshold", [0, -0.01, 1.01, float("nan"), float("inf")])
def test_fragment_filter_rejects_invalid_overlap_thresholds(threshold: float) -> None:
    with pytest.raises(ValueError, match="exclude_overlap_threshold"):
        ocr.process_ocr_output([], exclude_overlap_threshold=threshold)


def test_real_12_second_masked_ocr_snapshot_recovers_all_five_lyrics() -> None:
    from detector import detect_line_switches
    from extractor import resolve_roi
    from regions import exclusion_rectangles

    # Engine output captured from the 33s..45s clip, 1 fps, bottom 14% ROI.
    # Keep the snapshot independent of ignored local media and OCR model files.
    samples = [
        (0.0, [
            {"text":"一","confidence":0.61171,"box":[[526,0],[719,0],[716,151],[524,151]]},
            {"text":"如果爱没那么烦","confidence":0.99911,"box":[[743,42],[1176,41],[1177,151],[744,151]]},
        ]),
        (1.0, [
            {"text":"_","confidence":0.26735,"box":[[522,0],[760,0],[755,151],[517,151]]},
            {"text":"1","confidence":0.39858,"box":[[1241,0],[1423,4],[1409,151],[1227,146]]},
            {"text":"E","confidence":0.4837,"box":[[1341,0],[1915,0],[1915,151],[1341,151]]},
            {"text":"如果爱没那么烦","confidence":0.99807,"box":[[742,42],[1173,41],[1173,151],[742,151]]},
        ]),
        (2.0, [
            {"text":"M","confidence":0.28075,"box":[[524,0],[737,0],[729,151],[517,151]]},
            {"text":"1","confidence":0.26192,"box":[[1533,0],[1919,0],[1919,151],[1533,151]]},
            {"text":"我不会吃不下晚饭","confidence":0.99963,"box":[[716,42],[1201,42],[1201,151],[716,151]]},
        ]),
        (3.0, [
            {"text":"一","confidence":0.30979,"box":[[529,0],[737,0],[725,151],[517,151]]},
            {"text":"我不会吃不下晚饭","confidence":0.99854,"box":[[715,42],[1202,42],[1202,151],[715,151]]},
        ]),
        (4.0, [
            {"text":"C","confidence":0.54704,"box":[[524,0],[741,0],[734,151],[517,151]]},
            {"text":"我不会吃不下晚饭","confidence":0.99826,"box":[[715,42],[1202,42],[1202,151],[715,151]]},
        ]),
        (5.0, [
            {"text":"M","confidence":0.22701,"box":[[522,0],[754,0],[751,151],[519,151]]},
            {"text":"也不会多么的堕落","confidence":0.99919,"box":[[714,40],[1204,41],[1204,151],[713,151]]},
        ]),
        (6.0, [
            {"text":"と","confidence":0.82545,"box":[[495,0],[707,0],[727,151],[515,151]]},
            {"text":"也不会多么的堕落","confidence":0.99832,"box":[[721,45],[1199,46],[1199,151],[721,151]]},
            {"text":"0003080000000","confidence":0.72025,"box":[[844,46],[980,50],[979,72],[844,67]]},
        ]),
        (7.0, [
            {"text":"如果你说你爱我","confidence":0.94462,"box":[[713,0],[1200,0],[1204,151],[717,151]]},
            {"text":"吧","confidence":0.31104,"box":[[507,0],[710,0],[718,151],[516,151]]},
        ]),
        (8.0, [
            {"text":"C","confidence":0.28637,"box":[[528,0],[747,0],[735,151],[516,151]]},
            {"text":"如果你说你爱我","confidence":0.99877,"box":[[745,42],[1173,44],[1173,151],[744,151]]},
        ]),
        (9.0, [
            {"text":"如果你说你爱我","confidence":0.9506,"box":[[747,43],[1173,51],[1171,151],[746,151]]},
        ]),
        (10.0, [
            {"text":"如果爱可以更简单","confidence":0.99155,"box":[[727,53],[1192,51],[1192,146],[727,148]]},
        ]),
        (11.0, [
            {"text":"LXY","confidence":0.45456,"box":[[1219,0],[1919,0],[1919,151],[1219,151]]},
            {"text":"6","confidence":0.10441,"box":[[519,0],[775,0],[771,151],[516,151]]},
            {"text":"如果爱可以更简单","confidence":0.99778,"box":[[695,46],[1198,46],[1198,151],[695,151]]},
        ]),
    ]
    roi = resolve_roi({"display_width": 1920, "display_height": 1080}, crop_bottom_ratio=0.14)
    rectangles = exclusion_rectangles(1920, 151, ((0, 0.5, 0.28, 0.5),), roi)
    assert rectangles == ((0, 0, 538, 151),)
    processed = [
        {"time": time, **ocr.process_ocr_output(items, exclude_rectangles=rectangles)}
        for time, items in samples
    ]

    result = detect_line_switches(processed)

    assert [line["text"] for line in result["lines"]] == [
        "如果爱没那么烦", "我不会吃不下晚饭", "也不会多么的堕落",
        "如果你说你爱我", "如果爱可以更简单",
    ]
    assert [line["start_time_raw"] for line in result["lines"]] == [0, 2, 5, 7, 10]
    assert [line["support_frames"] for line in result["lines"]] == [2, 3, 2, 3, 2]
    assert all("方大同" not in line["text"] and "一" not in line["text"] for line in result["lines"])
    assert processed[0]["raw_items"][0]["text"] == "一"
    assert processed[0]["rejected_items"][0]["reason"] == "excluded_region"
    before_fix = detect_line_switches([
        {"time": time, **ocr.process_ocr_output(items)} for time, items in samples
    ])
    assert len(before_fix["lines"]) == 3


def test_sparse_ascii_background_artifacts_are_rejected_beside_real_lyrics() -> None:
    """伴随正常歌词出现的超宽稀疏 ASCII 背景误检应被过滤，不影响独立短英文歌词。"""
    cases = [
        (
            "问了一整夜",
            [[790, 0], [1132, 0], [1132, 108], [790, 108]],
            "0",
            [[591, 0], [820, 0], [823, 108], [594, 108]],
            0.698,
        ),
        (
            "随性的我们唱起歌",
            [[704, 0], [1210, 0], [1210, 108], [704, 108]],
            "HYI",
            [[1188, 0], [1628, 0], [1628, 108], [1188, 108]],
            0.815,
        ),
        (
            "我走过牧笛声轻吹着",
            [[681, 2], [1239, 2], [1239, 108], [681, 108]],
            "M",
            [[1175, 0], [1573, 0], [1574, 108], [1176, 108]],
            0.725,
        ),
    ]
    for lyric, lyric_box, noise, noise_box, noise_conf in cases:
        processed = ocr.process_ocr_output([[lyric_box, lyric, 0.99], [noise_box, noise, noise_conf]])
        assert processed["text"] == lyric
        assert [item["text"] for item in processed["items"]] == [lyric]
        assert processed["rejected_items"][0]["reason"] == "sparse_ascii_artifact"

    solo_short = ocr.process_ocr_output([[[[700, 0], [1200, 0], [1200, 100], [700, 100]], "I", 0.99]])
    assert solo_short["text"] == "I"
    assert solo_short["rejected_items"] == []
