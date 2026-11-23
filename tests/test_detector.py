from __future__ import annotations

import json

import pytest

from detector import (
    detect_line_switches,
    detect_style,
    same_line,
    select_medoid,
)


def frame(time: float, text: str, confidence: float = 0.95, box=None) -> dict:
    return {
        "frame": f"{round(time * 100):06d}.png",
        "time": time,
        "text": text,
        "confidence": confidence,
        "box": box,
    }


def segmented_frame(time: float, text: str, parts: list[str]) -> dict:
    result = frame(time, text)
    result["selected_line"] = {
        "items": [{"text": part} for part in parts],
    }
    return result


def test_same_line_uses_length_aware_rules() -> None:
    assert same_line("你的美又总在两个时代", "你的美又总在两个时伐")
    assert not same_line("我爱你", "我想你")

    box = [[0, 10], [100, 10], [100, 30], [0, 30]]
    assert same_line(
        "我爱你",
        "我碍你",
        time_gap=0.25,
        box_left=box,
        box_right=box,
        confidence_left=0.93,
        confidence_right=0.62,
    )
    assert not same_line(
        "我爱你",
        "我碍你",
        time_gap=0.25,
        box_left=box,
        box_right=box,
        confidence_left=0.93,
        confidence_right=0.92,
    )
    assert same_line("你", "你好", style="typewriter")
    assert not same_line("你好", "你", style="typewriter")


def test_detect_style_distinguishes_static_and_typewriter_sequences() -> None:
    line_frames = [
        frame(0.0, "第一句歌词"),
        frame(0.25, "第一句歌词"),
        frame(0.5, "第一句歌词"),
        frame(0.75, "第二句歌词"),
        frame(1.0, "第二句歌词"),
    ]
    typewriter_frames = [
        frame(0.0, "你"),
        frame(0.25, "你好"),
        frame(0.5, "你好世"),
        frame(0.75, "你好世界"),
    ]

    assert detect_style(line_frames) == "line"
    assert detect_style(typewriter_frames) == "typewriter"
    assert detect_style([frame(0.0, "只有一帧")]) == "uncertain"


def test_line_state_machine_handles_jitter_blanks_switch_and_flush() -> None:
    frames = [
        frame(0.0, "你的美又总在两个时代"),
        frame(0.25, "你的美又总在两个时代"),
        frame(0.50, "无关水印"),
        frame(0.75, "你的美又总在两个时代"),
        frame(1.00, ""),
        frame(1.25, ""),
        frame(1.50, "你的美又总在两个时代"),
        frame(2.00, "两个不同围旋"),
        frame(2.25, "两个不同围旋"),
    ]

    result = detect_line_switches(frames)

    assert [line["text"] for line in result["lines"]] == [
        "你的美又总在两个时代",
        "两个不同围旋",
    ]
    assert result["lines"][0]["start_time_raw"] == 0.0
    assert result["lines"][0]["end_time"] == 1.5
    assert result["lines"][0]["support_frames"] == 4
    assert result["lines"][1]["start_time_raw"] == 2.0
    assert result["lines"][1]["support_frames"] == 2
    assert result["rejected_candidates"][0]["reason"] == "ocr_jitter"
    assert result["rejected_candidates"][0]["text"] == "无关水印"
    assert result["blank_intervals"][0]["frame_count"] == 2
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_unconfirmed_last_candidate_is_rejected_without_losing_current_line() -> None:
    result = detect_line_switches(
        [
            frame(0.0, "稳定歌词"),
            frame(0.25, "稳定歌词"),
            frame(0.50, "极短字幕"),
        ]
    )

    assert [line["text"] for line in result["lines"]] == ["稳定歌词"]
    assert result["rejected_candidates"][-1]["reason"] == "unconfirmed_eof"
    assert result["rejected_candidates"][-1]["text"] == "极短字幕"


def test_single_high_confidence_frame_is_traceable_as_rejected() -> None:
    result = detect_line_switches([frame(4.0, "啊")])

    assert result["lines"] == []
    assert result["rejected_candidates"][0]["support_frames"] == 1
    assert result["rejected_candidates"][0]["text"] == "啊"


def test_long_blank_breaks_continuous_interval_but_repeated_chorus_is_kept() -> None:
    result = detect_line_switches(
        [
            frame(0.0, "重复副歌"),
            frame(0.25, "重复副歌"),
            frame(0.50, ""),
            frame(0.75, ""),
            frame(1.00, ""),
            frame(4.00, "重复副歌"),
            frame(4.25, "重复副歌"),
        ]
    )

    assert [line["text"] for line in result["lines"]] == ["重复副歌", "重复副歌"]
    assert [line["start_time_raw"] for line in result["lines"]] == [0.0, 4.0]


def test_low_confidence_frames_are_logged_and_do_not_switch_lines() -> None:
    result = detect_line_switches(
        [
            frame(0.0, "主歌词"),
            frame(0.25, "主歌词"),
            frame(0.50, "错误文字", confidence=0.2),
            frame(0.75, "主歌词"),
        ]
    )

    assert len(result["lines"]) == 1
    assert result["lines"][0]["support_frames"] == 3
    assert result["low_confidence_frames"][0]["reason"] == "low_confidence"


def test_empty_low_confidence_status_is_not_counted_as_a_blank() -> None:
    low_confidence_frame = frame(0.5, "", confidence=0.0)
    low_confidence_frame["status"] = "low_confidence"
    result = detect_line_switches(
        [
            frame(0.0, "主歌词"),
            frame(0.25, "主歌词"),
            low_confidence_frame,
            frame(0.75, "主歌词"),
        ]
    )

    assert len(result["lines"]) == 1
    assert result["blank_intervals"] == []
    assert result["low_confidence_frames"][0]["status"] == "low_confidence"


def test_short_text_context_reads_the_ocr_selected_line_box() -> None:
    box = [[0, 10], [100, 10], [100, 30], [0, 30]]
    left = frame(0.0, "我爱你", confidence=0.92)
    right = frame(0.25, "我碍你", confidence=0.60)
    left["selected_line"] = {"box": box}
    right["selected_line"] = {"box": box}

    assert same_line(left, right)


def test_typewriter_state_machine_uses_first_fragment_time_and_full_text() -> None:
    result = detect_line_switches(
        [
            frame(0.0, "你"),
            frame(0.25, "你好"),
            frame(0.50, "你好世"),
            frame(0.75, "你好世界"),
            frame(1.00, "你好世界"),
        ],
        style="typewriter",
    )

    assert len(result["lines"]) == 1
    assert result["lines"][0]["start_time_raw"] == 0.0
    assert result["lines"][0]["text"] == "你好世界"
    assert result["lines"][0]["support_frames"] == 5


def test_typewriter_shorter_prefix_starts_a_new_line_from_its_first_frame() -> None:
    result = detect_line_switches(
        [
            frame(0.0, "我爱你"),
            frame(0.25, "我爱你"),
            frame(1.0, "我"),
            frame(1.25, "我们"),
            frame(1.50, "我们走"),
        ],
        style="typewriter",
    )

    assert [item["text"] for item in result["lines"]] == ["我爱你", "我们走"]
    assert result["lines"][1]["start_time_raw"] == 1.0


def test_short_gap_is_qa_only_and_does_not_merge_lines() -> None:
    result = detect_line_switches(
        [
            frame(0.0, "第一行"),
            frame(0.2, "第一行"),
            frame(0.5, "第二行"),
            frame(0.7, "第二行"),
        ],
        min_line_gap_ms=800,
    )

    assert len(result["lines"]) == 2
    assert "short_gap" in result["lines"][1]["qa_flags"]


def test_stable_similar_long_text_is_preserved_as_a_new_line() -> None:
    first = "你的美又总在两个时代"
    second = "你的美又总在两个时伐"
    assert same_line(first, second)

    result = detect_line_switches(
        [
            frame(0.0, first),
            frame(0.25, first),
            frame(1.0, second),
            frame(1.25, second),
        ]
    )

    assert [item["text"] for item in result["lines"]] == [first, second]
    assert "similar_to_previous" in result["lines"][1]["qa_flags"]


def test_line_mode_does_not_split_two_frame_near_exact_ocr_variant() -> None:
    stable = "你的美又总在两个时代两个不同围旋两种不同期待"
    ocr_variant = "你的美又总在两个时代两个不同围旋两种不同期侍"
    assert same_line(stable, ocr_variant)

    result = detect_line_switches(
        [
            frame(0.0, stable),
            frame(0.25, stable),
            frame(0.50, stable),
            frame(0.75, ocr_variant),
            frame(1.00, ocr_variant),
        ]
    )

    assert [item["text"] for item in result["lines"]] == [stable]
    assert result["lines"][0]["support_frames"] == 3
    assert result["rejected_candidates"][0]["reason"] == "unconfirmed_eof"


def test_line_mode_promotes_persistent_near_exact_new_line() -> None:
    first = "你的美又总在两个时代两个不同围旋两种不同期待"
    second = "你的美又总在两个时代两个不同围旋两种不同期侍"

    result = detect_line_switches(
        [
            frame(0.0, first),
            frame(0.25, first),
            frame(2.0, second),
            frame(2.25, second),
            frame(2.50, second),
        ]
    )

    assert [item["text"] for item in result["lines"]] == [first, second]
    assert "similar_to_previous" in result["lines"][1]["qa_flags"]


def test_line_mode_keeps_multi_edit_similar_neighbor_as_a_new_line() -> None:
    first = "你的美又总在两个时代两个不同围旋两种不同期待"
    second = "你的美又总在两个时代两个不同围旋两种不同愿望"
    assert same_line(first, second)

    result = detect_line_switches(
        [
            frame(0.0, first),
            frame(0.25, first),
            frame(0.50, second),
            frame(0.75, second),
        ]
    )

    assert [item["text"] for item in result["lines"]] == [first, second]
    assert "similar_to_previous" in result["lines"][1]["qa_flags"]


def test_stable_aba_sequence_preserves_confirmed_lines_with_qa() -> None:
    first = "你的美又总在两个时代"
    variant = "你的美又总在两个时伐"

    result = detect_line_switches(
        [
            frame(0.0, first),
            frame(0.25, first),
            frame(0.50, variant),
            frame(0.75, variant),
            frame(1.00, first),
            frame(1.25, first),
        ]
    )

    assert [item["text"] for item in result["lines"]] == [first, variant, first]
    assert [item["support_frames"] for item in result["lines"]] == [2, 2, 2]
    assert "similar_to_previous" in result["lines"][1]["qa_flags"]
    assert "similar_to_previous" in result["lines"][2]["qa_flags"]


def test_contiguous_stable_similar_new_line_is_not_merged_without_recovery() -> None:
    first = "你的美又总在两个时代"
    second = "你的美又总在两个时伐"

    result = detect_line_switches(
        [
            frame(0.0, first),
            frame(0.25, first),
            frame(0.50, second),
            frame(0.75, second),
        ]
    )

    assert [item["text"] for item in result["lines"]] == [first, second]
    assert "similar_to_previous" in result["lines"][1]["qa_flags"]


def test_medoid_uses_total_edit_distance_then_confidence() -> None:
    candidates = [
        {"text": "你的美", "confidence": 0.80},
        {"text": "你的羌", "confidence": 0.99},
        {"text": "你的美啊", "confidence": 0.95},
    ]
    assert select_medoid(candidates) == "你的美"

    tied = [
        {"text": "甲乙", "confidence": 0.60},
        {"text": "甲丙", "confidence": 0.95},
    ]
    assert select_medoid(tied) == "甲丙"


def test_visual_fragment_boundaries_are_voted_into_display_text() -> None:
    text = "你的美又总在两个时代两个不同围旋"
    result = detect_line_switches(
        [
            segmented_frame(0.0, text, ["你的美", "又总在两个时代两个不同围旋"]),
            segmented_frame(0.25, text, ["你的美又总在两个时代", "两个不同围旋"]),
            segmented_frame(0.50, text, ["你的美", "又总在两个时代", "两个不同围旋"]),
            segmented_frame(0.75, text, [text]),
        ]
    )

    line = result["lines"][0]
    assert line["text"] == "你的美 又总在两个时代 两个不同围旋"
    assert line["visual_spaces"] == [
        {"position": 3, "votes": 2, "compatible_frames": 4, "ratio": 0.5},
        {"position": 10, "votes": 2, "compatible_frames": 4, "ratio": 0.5},
    ]


def test_single_frame_fragment_boundary_does_not_add_a_space() -> None:
    text = "这是一句完整歌词"
    result = detect_line_switches(
        [
            segmented_frame(0.0, text, ["这是一句", "完整歌词"]),
            segmented_frame(0.25, text, [text]),
            segmented_frame(0.50, text, [text]),
            segmented_frame(0.75, text, [text]),
        ]
    )

    assert result["lines"][0]["text"] == text
    assert "visual_spaces" not in result["lines"][0]


def test_repeated_explicit_ocr_space_is_preserved_for_display() -> None:
    result = detect_line_switches(
        [
            frame(0.0, "OH 山水 泼墨的感觉"),
            frame(0.25, "OH 山水 泼墨的感觉"),
            frame(0.50, "OH山水泼墨的感觉"),
        ]
    )

    assert result["lines"][0]["text"] == "OH 山水 泼墨的感觉"


def test_single_frame_and_typewriter_keep_observed_english_spaces() -> None:
    single = detect_line_switches(
        [frame(0.0, "I love you")],
        switch_confirm_frames=1,
    )
    typewriter = detect_line_switches(
        [
            frame(0.0, "I"),
            frame(0.25, "I love"),
            frame(0.50, "I love you"),
        ],
        style="typewriter",
    )

    assert single["lines"][0]["text"] == "I love you"
    assert typewriter["lines"][0]["text"] == "I love you"


def test_single_frame_keeps_spaces_around_punctuation_only_fragment() -> None:
    result = detect_line_switches(
        [frame(0.0, "I - love you")],
        switch_confirm_frames=1,
    )

    assert result["lines"][0]["text"] == "I - love you"


# Compact observations from the complete 4 fps cache. No video, OCR engine,
# model files, or private cache paths are required to run these regressions.
def test_cached_internal_drops_keep_two_events_and_complete_observed_text() -> None:
    samples = [
        (25.0, '台阶上整遍青苔蔓延到了斑驳的古墙', 0.99982, (511.0, 336.0, 1408.0, 425.0)),
        (25.25, '台阶上整遍青苔蔓延到了斑驳的古墙', 0.99982, (511.0, 336.0, 1407.0, 425.0)),
        (25.5, '太阳西晒你在等水面上的芙蓉花开', 0.9995, (527.0, 334.0, 1393.0, 427.0)),
        (25.75, '太阳西晒你在等水面上的芙蓉花开', 0.98315, (525.0, 334.0, 1394.0, 431.0)),
        (26.0, '太阳西晒你在等水面上的芙蓉花开', 0.98188, (528.0, 336.0, 1393.0, 427.0)),
        (26.25, '太阳西晒你在等水上的芙蓉花开', 0.999577, (526.0, 334.0, 1390.0, 431.0)),
        (26.5, '太阳西晒你在等水面上的芙蓉花开', 0.99973, (529.0, 338.0, 1391.0, 425.0)),
        (26.75, '太阳西晒你在等水面芙蓉花开', 0.997945, (522.0, 323.0, 1407.0, 431.0)),
        (27.0, '太阳西晒你在等水面蓉花开', 0.990882, (524.0, 332.0, 1390.0, 429.0)),
        (27.25, '太阳西晒你在等水面芊蓉花开', 0.95079, (526.0, 333.0, 1391.0, 429.0)),
        (27.5, '太阳西晒你在等水上的芙蓉花开', 0.990344, (528.0, 336.0, 1390.0, 426.0)),
        (27.75, '太阳西晒，你在等水面上的芙蓉花开', 0.98064, (527.0, 336.0, 1392.0, 427.0)),
        (28.0, '太阳西晒你在等水面上的芙蓉花开', 0.99927, (527.0, 335.0, 1391.0, 426.0)),
        (28.25, '而我偏爱我们就处在这安静的状态', 0.9994, (539.0, 337.0, 1382.0, 424.0)),
        (28.5, '而我偏爱我们就处在这安静的状态', 0.99899, (538.0, 335.0, 1384.0, 426.0)),
        (28.75, '而我偏爱我们就久这安静的状态', 0.958809, (536.0, 336.0, 1382.0, 430.0)),
        (29.0, '而我偏爱我们就处安静的状态', 0.998343, (536.0, 336.0, 1384.0, 426.0)),
        (29.25, '而我偏爱我们就处这安静的状态', 0.998992, (537.0, 337.0, 1383.0, 428.0)),
        (29.5, '而我偏爱我们就处这安静的状态', 0.999446, (538.0, 336.0, 1383.0, 426.0)),
        (29.75, '而我偏爱我们这安静的状态', 0.998688, (537.0, 336.0, 1384.0, 426.0)),
        (30.0, '而我偏爱我在这安静的状态', 0.993668, (538.0, 334.0, 1384.0, 427.0)),
        (30.25, '而我偏爱处在这安静的状态', 0.996399, (539.0, 335.0, 1386.0, 427.0)),
        (30.5, '而我偏爱尤处在这安静的状态', 0.94357, (538.0, 336.0, 1384.0, 426.0)),
        (30.75, '而我偏爱尤处在这安静的状态', 0.977959, (540.0, 338.0, 1383.0, 424.0)),
    ]
    result = detect_line_switches([
        frame(time, text, confidence, box) for time, text, confidence, box in samples
    ])

    assert [line["text"] for line in result["lines"]] == [
        "台阶上整遍青苔蔓延到了斑驳的古墙",
        "太阳西晒你在等水面上的芙蓉花开",
        "而我偏爱我们就处在这安静的状态",
    ]
    assert [line["start_time_raw"] for line in result["lines"]] == [25.0, 25.5, 28.25]
    assert [line["end_time"] for line in result["lines"]] == [25.25, 28.0, 30.75]
    assert [line["support_frames"] for line in result["lines"]] == [2, 11, 11]
    assert result["rejected_candidates"] == []
    assert all(line["start_time_offset"] == line["start_time_raw"] for line in result["lines"])
    assert len({item["frame"] for line in result["lines"] for item in line["text_candidates"]}) == 24
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_cached_fused_background_prefixes_use_clean_lyric_consensus() -> None:
    samples = [
        (142.25, '我走过牧笛声轻吹着', 0.99843, (686.0, 331.0, 1231.0, 431.0)),
        (142.5, '我走过牧笛声轻吹着', 0.98561, (685.0, 332.0, 1231.0, 430.0)),
        (142.75, '我走过牧笛声轻吹着', 0.99936, (686.0, 332.0, 1231.0, 430.0)),
        (143.0, '我走过牧笛声轻吹着', 0.99991, (685.0, 332.0, 1230.0, 428.0)),
        (143.25, '我走过牧笛声轻吹着', 0.99972, (683.0, 332.0, 1230.0, 430.0)),
        (143.5, 'no我走过牧笛声轻吹着', 0.87992, (628.0, 316.0, 1239.0, 431.0)),
        (143.75, 'mo我走过牧笛声轻吹着', 0.93282, (621.0, 307.0, 1242.0, 431.0)),
        (144.0, '我走过·牧笛声轻吹着', 0.99845, (686.0, 333.0, 1230.0, 429.0)),
        (144.25, '我走过·牧笛声轻吹着', 0.98988, (684.0, 332.0, 1231.0, 431.0)),
        (144.5, 'NOR我走过牧笛声轻吹着', 0.93238, (620.0, 327.0, 1235.0, 431.0)),
        (144.75, 'MOR我走过牧笛声轻吹着', 0.96623, (615.0, 319.0, 1237.0, 431.0)),
        (145.0, '那爱情走过这微笑不见了', 0.96922, (629.0, 332.0, 1282.0, 431.0)),
        (145.25, '那爱情走过这微笑不见了', 0.95788, (629.0, 335.0, 1277.0, 427.0)),
        (148.25, 'OH 山水 泼墨的感觉', 0.9613, (692.0, 330.0, 1226.0, 431.0)),
        (148.5, 'OH 山水 泼墨的感觉', 0.98337, (693.0, 330.0, 1227.0, 431.0)),
        (148.75, 'OH 山水 泼墨的感觉', 0.9672, (692.0, 330.0, 1227.0, 431.0)),
        (149.0, 'OH 山水 泼墨的感觉', 0.96757, (692.0, 330.0, 1226.0, 431.0)),
    ]
    result = detect_line_switches([
        frame(time, text, confidence, box) for time, text, confidence, box in samples
    ])

    assert [line["text"] for line in result["lines"]] == [
        "我走过牧笛声轻吹着",
        "那爱情走过这微笑不见了",
        "OH 山水 泼墨的感觉",
    ]
    assert [line["start_time_raw"] for line in result["lines"]] == [142.25, 145.0, 148.25]
    assert [line["end_time"] for line in result["lines"]] == [144.75, 145.25, 149.0]
    assert [line["support_frames"] for line in result["lines"]] == [11, 2, 4]
    assert {item["match_text"] for item in result["lines"][0]["text_candidates"]} == {
        "我走过牧笛声轻吹着", "no我走过牧笛声轻吹着", "mo我走过牧笛声轻吹着",
        "nor我走过牧笛声轻吹着", "mor我走过牧笛声轻吹着",
    }
    assert result["rejected_candidates"] == []


def test_internal_ocr_consensus_keeps_voted_spaces_and_every_observation() -> None:
    stable = "太阳西晒 你在等水面上的 芙蓉花开"
    readings = [
        stable, stable,
        "太阳西晒你在等水面芙蓉花开",
        "太阳西晒你在等水面蓉花开",
        "太阳西晒你在等水面芊蓉花开",
        stable, stable,
    ]
    result = detect_line_switches([
        frame(index * 0.25, text, box=[527, 334, 1393, 427])
        for index, text in enumerate(readings)
    ])

    assert len(result["lines"]) == 1
    line = result["lines"][0]
    assert line["text"] == stable
    assert line["start_time_raw"] == 0.0
    assert line["end_time"] == 1.5
    assert line["support_frames"] == len(readings)
    assert [item["raw_text"] for item in line["text_candidates"]] == readings
    assert {item["position"] for item in line["visual_spaces"]} == {4, 11}


@pytest.mark.parametrize("alternative_box", [None, [80, 10, 980, 110], [0, 150, 900, 250]])
def test_internal_ocr_consensus_requires_same_physical_extent(alternative_box) -> None:
    stable = "太阳西晒你在等水面上的芙蓉花开"
    readings = [
        stable, stable,
        "太阳西晒你在等水面芙蓉花开",
        "太阳西晒你在等水面蓉花开",
        "太阳西晒你在等水面芊蓉花开",
        stable, stable,
    ]
    result = detect_line_switches([
        frame(index * 0.25, text, box=[0, 10, 900, 110] if text == stable else alternative_box)
        for index, text in enumerate(readings)
    ])

    assert len(result["lines"]) == 3
    assert result["lines"][0]["text"] == stable
    assert result["lines"][2]["text"] == stable
    assert [line["start_time_raw"] for line in result["lines"]] == [0.0, 0.5, 1.25]


@pytest.mark.parametrize("second", [
    "我仍记得那天一起看过灿烂的烟花",
    "我仍记得那年一起看过灿烂烟花",
])
@pytest.mark.parametrize("recover", [False, True])
def test_same_box_stable_similar_lyrics_are_independent(second: str, recover: bool) -> None:
    first = "我仍记得那年一起看过灿烂的烟花"
    readings = [first, first, second, second]
    if recover:
        readings += [first, first]
    result = detect_line_switches([
        frame(index * 0.25, text, box=[0, 10, 900, 110])
        for index, text in enumerate(readings)
    ])

    assert [line["text"] for line in result["lines"]] == [first, second] + ([first] if recover else [])
    assert [line["support_frames"] for line in result["lines"]] == [2] * (3 if recover else 2)


@pytest.mark.parametrize("second", [
    "太阳西晒你在看水面上的芙蓉花开",
    "太阳西晒你在等水面上芙蓉花开",
])
@pytest.mark.parametrize("persistent_frames", [2, 3])
def test_stable_internal_alternative_after_jitter_still_starts_a_new_line(second: str, persistent_frames: int) -> None:
    first = "太阳西晒你在等水面上的芙蓉花开"
    readings = [
        first, first,
        "太阳西晒你在等水面芙蓉花开",
        "太阳西晒你在等水面蓉花开",
        first, first,
    ] + [second] * persistent_frames
    result = detect_line_switches([
        frame(index * 0.25, text, box=[0, 10, 900, 110])
        for index, text in enumerate(readings)
    ])

    assert [line["text"] for line in result["lines"]] == [first, second]
    assert [line["start_time_raw"] for line in result["lines"]] == [0.0, 1.5]
    assert [line["support_frames"] for line in result["lines"]] == [6, persistent_frames]


def test_recovered_low_confidence_internal_typo_is_ocr_jitter() -> None:
    stable = "我仍记得那年一起看过灿烂的烟花"
    wrong = "我仍记得那午一起看过灿烂的烟花"
    result = detect_line_switches([
        frame(index * 0.25, text, confidence, [0, 10, 900, 110])
        for index, (text, confidence) in enumerate([
            (stable, 0.98), (stable, 0.98), (wrong, 0.70), (wrong, 0.72),
            (stable, 0.97), (stable, 0.98),
        ])
    ])

    assert [line["text"] for line in result["lines"]] == [stable]
    assert result["lines"][0]["support_frames"] == 6
    assert result["lines"][0]["end_time"] == 1.25


@pytest.mark.parametrize("side", ["prefix", "suffix"])
@pytest.mark.parametrize("stable", ["我走过牧笛声轻吹着", "OH 山水 泼墨的感觉"])
def test_transient_latin_attachments_require_clean_observed_consensus(side: str, stable: str) -> None:
    readings = [stable, stable, stable]
    for affix in ("no", "mo"):
        readings.append(affix + stable if side == "prefix" else stable + affix)
    readings += [stable, stable]
    result = detect_line_switches([
        frame(index * 0.25, text, box=[-50, 10, 600, 110] if side == "prefix" and text != stable
              else [0, 10, 650, 110] if text != stable else [0, 10, 600, 110])
        for index, text in enumerate(readings)
    ])

    assert [line["text"] for line in result["lines"]] == [stable]
    assert result["lines"][0]["support_frames"] == 7


@pytest.mark.parametrize("side", ["prefix", "suffix"])
def test_stable_complete_latin_affixes_are_kept_as_lyrics(side: str) -> None:
    body = "我走过牧笛声轻吹着"
    first = "OH " + body if side == "prefix" else body + " OH"
    second = "HEY " + body if side == "prefix" else body + " HEY"
    readings = [body] * 3 + [first] * 2 + [second] * 2 + [body] * 3
    result = detect_line_switches([
        frame(index * 0.25, text, box=[-50, 10, 600, 110] if side == "prefix" and text != body
              else [0, 10, 650, 110] if text != body else [0, 10, 600, 110])
        for index, text in enumerate(readings)
    ])

    assert [line["text"] for line in result["lines"]] == [body, first, second, body]
    assert [line["support_frames"] for line in result["lines"]] == [3, 2, 2, 3]


@pytest.mark.parametrize("first, second", [
    ("I can feel the sunlight every single day", "I can feel the sunlight every single way"),
    ("我爱你", "我想你"),
    ("OH 山水 泼墨的感觉", "OH 山水 泼墨的感受"),
])
def test_english_short_and_stable_mixed_lyrics_keep_confirmed_aba(first: str, second: str) -> None:
    readings = [first, first, second, second, first, first]
    result = detect_line_switches([
        frame(index * 0.25, text, box=[0, 10, 900, 110])
        for index, text in enumerate(readings)
    ])

    assert [line["text"] for line in result["lines"]] == [first, second, first]
    assert [line["start_time_raw"] for line in result["lines"]] == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("text", ["重复副歌再次响起", "I love you", "爱"])
def test_identical_lyric_after_missing_sampling_interval_is_a_new_event(text: str) -> None:
    result = detect_line_switches([
        frame(time, text, box=[0, 10, 900, 110]) for time in (0.0, 0.25, 4.0, 4.25)
    ])

    assert [line["text"] for line in result["lines"]] == [text, text]
    assert [line["start_time_raw"] for line in result["lines"]] == [0.0, 4.0]
    assert [line["end_time"] for line in result["lines"]] == [0.25, 4.25]


@pytest.mark.parametrize("text", ["重复副歌再次响起", "I love you", "爱"])
@pytest.mark.parametrize("blank_count, allowed_blanks", [(3, 2), (1, 0)])
def test_identical_lyric_after_blank_event_is_preserved(text: str, blank_count: int, allowed_blanks: int) -> None:
    readings = [text, text] + [""] * blank_count + [text, text]
    result = detect_line_switches([
        frame(index * 0.25, text, box=[0, 10, 900, 110])
        for index, text in enumerate(readings)
    ], max_blank_frames_inside_line=allowed_blanks)

    assert [line["text"] for line in result["lines"]] == [text, text]
    assert [line["start_time_raw"] for line in result["lines"]] == [0.0, (2 + blank_count) * 0.25]


def test_consensus_is_disabled_by_exact_matching_threshold() -> None:
    stable = "太阳西晒你在等水面上的芙蓉花开"
    readings = [stable, stable, "太阳西晒你在等水面芙蓉花开", "太阳西晒你在等水面蓉花开", stable, stable]
    result = detect_line_switches([
        frame(index * 0.25, text, box=[0, 10, 900, 110])
        for index, text in enumerate(readings)
    ], same_threshold=100)

    assert len(result["lines"]) == 1
    assert result["lines"][0]["support_frames"] == 4
    assert result["rejected_candidates"]



def test_initial_partial_readings_keep_the_first_observed_timestamp() -> None:
    stable = "太阳西晒你在等水面上的芙蓉花开"
    readings = [
        "太阳西晒你在等水面芙蓉花开", "太阳西晒你在等水面蓉花开",
        stable, stable, stable,
    ]
    result = detect_line_switches([
        frame(20.0 + index * 0.25, text, box=[0, 10, 900, 110])
        for index, text in enumerate(readings)
    ])

    assert [line["text"] for line in result["lines"]] == [stable]
    assert result["lines"][0]["start_time_raw"] == 20.0
    assert result["lines"][0]["end_time"] == 21.0
    assert result["lines"][0]["support_frames"] == 5



@pytest.mark.parametrize("block_size, low_confidence", [(4, False), (2, False), (2, True)])
def test_repeated_stable_neighbors_use_linear_relation_calls(
    monkeypatch: pytest.MonkeyPatch, block_size: int, low_confidence: bool,
) -> None:
    import detector

    texts = ["太阳西晒你在等水面上的芙蓉花开", "太阳西晒你在等水面下的芙蓉花开"]
    original = detector._line_ocr_relation
    relation_calls = 0

    def counted(reference, candidate):
        nonlocal relation_calls
        relation_calls += 1
        return original(reference, candidate)

    monkeypatch.setattr(detector, "_line_ocr_relation", counted)
    observations = []
    for frame_count in (200, 400, 800):
        relation_calls = 0
        frames = [
            frame(
                index / 4, texts[index // block_size % 2],
                0.70 if low_confidence and index // block_size % 2
                else 0.93 + (index // block_size % 5) * 0.01 if low_confidence else 0.99,
                [0, 10, 900, 110],
            )
            for index in range(frame_count)
        ]
        result = detect_line_switches(frames)
        assert [line["text"] for line in result["lines"]] == [
            texts[index % 2] for index in range(frame_count // block_size)
        ]
        assert [line["start_time_raw"] for line in result["lines"]] == [
            index * block_size / 4 for index in range(frame_count // block_size)
        ]
        assert all(line["support_frames"] == block_size for line in result["lines"])
        # Count work rather than asserting machine-dependent elapsed times.
        # Doubling the input may add boundary probes, but cannot rescan every
        # stable anchor against the entire clip or the same failed window.
        assert relation_calls <= 8 * frame_count
        observations.append(relation_calls)
    # A bounded window can add one local cache frontier when input doubles.
    assert all(later <= earlier * 2 + 128 for earlier, later in zip(observations, observations[1:]))



@pytest.mark.parametrize("fps", [4, 32])
@pytest.mark.parametrize("vary_confidence", [False, True])
def test_geometry_drift_has_bounded_local_relation_calls(
    monkeypatch: pytest.MonkeyPatch, fps: int, vary_confidence: bool,
) -> None:
    import detector

    texts = ["太阳西晒你在等水面上的芙蓉花开", "太阳西晒你在等水面下的芙蓉花开"]
    original = detector._line_ocr_relation
    probes: dict[int, set[int]] = {}

    def counted(reference, candidate):
        start = reference["_source_index"]
        index = candidate["_source_index"]
        # Each anchor in this fixture contains exactly two complete frames.
        # Both the expansion and its stability lookahead obey the same limits.
        if index < start:
            assert start - index <= 64
            assert reference["time"] - candidate["time"] <= 8.0
        else:
            assert 0 < index - (start + 1) <= 64
            assert candidate["time"] - (reference["time"] + 1 / fps) <= 8.0
        seen = probes.setdefault(start, set())
        assert index not in seen
        seen.add(index)
        assert len(seen) <= 128
        return original(reference, candidate)

    monkeypatch.setattr(detector, "_line_ocr_relation", counted)
    observations = []
    for frame_count in (200, 400, 800):
        probes.clear()
        frames = []
        for index in range(frame_count):
            block = index // 2
            x, y = block % 20, block // 20
            confidence = 0.95 if block % 2 == 0 else 0.70
            if vary_confidence:
                confidence -= (block % 5) * 0.01
            frames.append(frame(
                index / fps, texts[block % 2], confidence, [x, 10 + y, 900 + x, 110 + y],
            ))
        result = detect_line_switches(frames)
        assert [line["text"] for line in result["lines"]] == [
            texts[block % 2] for block in range(frame_count // 2)
        ]
        assert [line["start_time_raw"] for line in result["lines"]] == [
            block * 2 / fps for block in range(frame_count // 2)
        ]
        assert all(line["support_frames"] == 2 for line in result["lines"])
        calls = sum(len(seen) for seen in probes.values())
        assert calls <= (frame_count // 2) * 128
        observations.append((frame_count, calls))
    for (before_size, before_calls), (after_size, after_calls) in zip(observations, observations[1:]):
        assert after_calls - before_calls <= ((after_size - before_size) // 2) * 128


def test_local_ocr_context_keeps_the_entire_long_stable_anchor() -> None:
    stable = "太阳西晒你在等水面上的芙蓉花开"
    partials = ["太阳西晒你在等水面芙蓉花开", "太阳西晒你在等水面蓉花开"]
    following = "而我偏爱我们就处在这安静的状态"
    readings = partials + [stable] * 400 + partials + [following] * 2
    result = detect_line_switches([
        frame(index / 4, text, box=[0, 10, 900, 110])
        for index, text in enumerate(readings)
    ])

    assert [line["text"] for line in result["lines"]] == [stable, following]
    assert [line["support_frames"] for line in result["lines"]] == [404, 2]
    assert result["lines"][0]["start_time_raw"] == 0.0
    assert result["lines"][0]["end_time"] == 100.75
    assert result["lines"][1]["start_time_raw"] == 101.0


@pytest.mark.parametrize("fps, partial_count", [(4, 31), (32, 63)])
@pytest.mark.parametrize("reverse", [False, True])
def test_stable_new_lyric_straddling_context_boundary_is_preserved(
    fps: int, partial_count: int, reverse: bool,
) -> None:
    first = "太阳西晒你在等水面上的芙蓉花开"
    following = "太阳西晒你在等水面下的芙蓉花开"
    partials = ["太阳西晒你在等水面芙蓉花开", "太阳西晒你在等水面蓉花开"]
    readings = [first] * 2 + [partials[i % 2] for i in range(partial_count)] + [following] * 4
    if reverse:
        readings.reverse()
    result = detect_line_switches([
        frame(index / fps, text, box=[0, 10, 900, 110])
        for index, text in enumerate(readings)
    ])
    assert [line["text"] for line in result["lines"]] == (
        [following, first] if reverse else [first, following]
    )
    split = partial_count + (4 if reverse else 2)
    assert [line["start_time_raw"] for line in result["lines"]] == [0.0, split / fps]
    assert [line["support_frames"] for line in result["lines"]] == (
        [split, 2] if reverse else [split, 4]
    )
    assert sum(line["support_frames"] for line in result["lines"]) == len(readings)


def test_fused_latin_affixes_at_line_end_and_short_lines_merge_cleanly() -> None:
    """无空格粘连的舞台字符与短句首尾 ASCII 噪点应合并回主歌词，不产生重复行。"""
    samples = [
        (142.25, "我走过牧笛声轻吹着", 1.00, (680.0, 0.0, 1239.0, 108.0)),
        (142.50, "我走过牧笛声轻吹着", 0.965, (681.0, 0.0, 1239.0, 108.0)),
        (142.75, "我走过牧笛声轻吹着", 1.00, (679.0, 0.0, 1236.0, 108.0)),
        (143.00, "我走过牧笛声轻吹着", 1.00, (672.0, 0.0, 1237.0, 108.0)),
        (143.25, "我走过牧笛声轻吹着", 0.992, (642.0, 0.0, 1241.0, 108.0)),
        (143.50, "o我走过 牧笛声轻吹着", 0.876, (630.0, 0.0, 1237.0, 108.0)),
        (143.75, "我走过·牧笛声轻吹着", 0.960, (625.0, 0.0, 1242.0, 108.0)),
        (144.00, "o我走过·牧笛声轻吹着X", 0.839, (616.0, 0.0, 1442.0, 108.0)),
        (144.25, "HOm我走过·牧笛声轻吹着", 0.857, (605.0, 0.0, 1244.0, 108.0)),
        (144.50, "HOR我走过牧笛声轻吹着", 0.923, (614.0, 0.0, 1243.0, 108.0)),
        (144.75, "HOR我走过牧笛声轻吹着", 0.925, (614.0, 0.0, 1240.0, 108.0)),
        (145.00, "那爱情走过这微笑不见了", 0.998, (616.0, 0.0, 1467.0, 108.0)),
        (145.25, "那爱情走过这微笑不见了", 0.998, (617.0, 0.0, 1432.0, 108.0)),
    ]
    result = detect_line_switches([
        frame(time, text, confidence, box) for time, text, confidence, box in samples
    ])
    assert [line["text"] for line in result["lines"]] == [
        "我走过牧笛声轻吹着",
        "那爱情走过这微笑不见了",
    ]
    assert result["lines"][0]["start_time_raw"] == 142.25
    assert result["lines"][0]["end_time"] == 144.75
    assert result["lines"][0]["support_frames"] == 11

    short_samples = [
        (80.00, "问了一整夜", 0.983, (790.0, 0.0, 1132.0, 108.0)),
        (80.25, "问了一整夜", 0.993, (790.0, 0.0, 1132.0, 108.0)),
        (81.00, "问了一整夜", 0.978, (790.0, 0.0, 1132.0, 108.0)),
        (81.25, "问了一整夜", 0.999, (790.0, 0.0, 1131.0, 108.0)),
        (81.50, "0问了一整夜", 0.820, (591.0, 0.0, 1132.0, 108.0)),
        (81.75, "0问了一整夜", 0.880, (601.0, 0.0, 1132.0, 108.0)),
        (82.00, "你慵懒撒野说解释很累", 0.994, (653.0, 2.0, 1259.0, 108.0)),
        (82.25, "你慵懒撒野说解释很累", 0.995, (653.0, 2.0, 1259.0, 108.0)),
    ]
    short_result = detect_line_switches([
        frame(time, text, confidence, box) for time, text, confidence, box in short_samples
    ])
    assert [line["text"] for line in short_result["lines"]] == [
        "问了一整夜",
        "你慵懒撒野说解释很累",
    ]
    assert short_result["lines"][0]["support_frames"] == 6


def test_unrepeated_near_current_ocr_variants_do_not_promote_duplicate_line() -> None:
    """与当前行高度相似的单帧互异变体（如繁简混杂叠加错字）不得抱团晋升为重复行。"""
    continuous = [
        frame(134.75 + i * 0.25, text, conf, box)
        for i, (_t, text, conf, box) in enumerate([
            (0, "爱情停格我也決定割舍", 0.994, (668.0, 6.0, 1274.0, 108.0)),
            (1, "爱情停格我也決定割舍", 0.976, (667.0, 0.0, 1282.0, 108.0)),
            (2, "爱情停格我也決定割舍", 0.963, (668.0, 6.0, 1269.0, 108.0)),
            (3, "受情停格我也决定割舍", 0.970, (604.0, 0.0, 1279.0, 108.0)),
            (4, "爱情停格 我也决定割舍", 0.915, (668.0, 7.0, 1267.0, 108.0)),
            (5, "千纸鹤故事还温热", 0.999, (714.0, 5.0, 1206.0, 108.0)),
            (6, "千纸鹤故事还温热", 0.998, (711.0, 1.0, 1207.0, 108.0)),
        ])
    ]
    result = detect_line_switches(continuous)
    assert [line["text"] for line in result["lines"]] == [
        "爱情停格我也決定割舍",
        "千纸鹤故事还温热",
    ]

    # 若后续确实出现连续两帧一致的相似新句，仍应正常晋升
    stable_similar = [
        frame(i * 0.25, text, 0.99, (668.0, 6.0, 1274.0, 108.0))
        for i, text in enumerate([
            "爱情停格我也決定割舍",
            "爱情停格我也決定割舍",
            "受情停格我也决定割舍",
            "爱情停格我也决定割舍",
            "爱情停格我也决定割舍",
        ])
    ]
    promoted = detect_line_switches(stable_similar)
    assert [line["text"] for line in promoted["lines"]] == [
        "爱情停格我也決定割舍",
        "爱情停格我也决定割舍",
    ]
