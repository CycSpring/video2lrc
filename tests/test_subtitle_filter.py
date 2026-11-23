from __future__ import annotations

import copy

import ocr


def _box(x: float, y: float, width: float, height: float) -> list[list[float]]:
    return [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]


def _frame(time: float, text: str, *, y: float = 330, height: float = 100) -> dict:
    return {"time": time, **ocr.process_ocr_output([
        [_box(700, y, 500, height), text, 0.99],
    ])}


def test_stage_equipment_labels_remain_separate_from_subtitle() -> None:
    # Actual geometry from the user's 94.5, 117.25 and 143 second frames.
    cases = [
        ("我要爬上一座天梯", _box(723, 331, 472, 100), "HOHNER", _box(792, 312, 169, 25)),
        ("窗外的世界", _box(805, 327, 310, 104), "CELCLA-", _box(1519, 357, 177, 51)),
        ("我走过牧笛声轻吹着", _box(685, 332, 545, 96), "KORG", _box(671, 403, 91, 28)),
    ]
    for lyric, lyric_box, label, label_box in cases:
        result = ocr.process_ocr_output([[lyric_box, lyric, 0.999], [label_box, label, 0.95]])
        assert result["text"] == lyric
        assert len(result["visual_lines"]) == 2
        assert {item["text"] for item in result["raw_items"]} == {lyric, label}


def test_far_columns_do_not_join_even_at_the_same_font_size() -> None:
    result = ocr.process_ocr_output([
        [_box(200, 330, 400, 80), "真实的一句歌词", 0.99],
        [_box(1100, 330, 160, 80), "LOGO", 0.99],
    ])
    assert result["text"] == "真实的一句歌词"
    assert len(result["visual_lines"]) == 2


def test_real_english_and_mixed_fragments_still_join() -> None:
    for parts, expected in [
        (("Never", "give up"), "Never give up"),
        (("Oh", "山水泼墨的感觉"), "Oh山水泼墨的感觉"),
    ]:
        result = ocr.process_ocr_output([
            [_box(300, 330, 170, 90), parts[0], 0.99],
            [_box(490, 333, 420, 88), parts[1], 0.99],
        ])
        assert result["text"] == expected
        assert len(result["visual_lines"]) == 1


def test_auto_track_rejects_background_in_a_subtitle_pause_without_editing_raw_data() -> None:
    frames = [_frame(index * 0.25, text) for index, text in enumerate([
        "Never give up", "Never give up", "天空会放晴", "天空会放晴",
        "OH 山水 泼墨的感觉", "OH 山水 泼墨的感觉", "天空会放晴", "天空会放晴",
    ])]
    frames.insert(4, _frame(0.8, "a", y=24, height=46))
    original = copy.deepcopy(frames)
    cleaned = ocr.refine_subtitle_frames(frames)
    assert frames == original
    assert cleaned[4]["text"] == ""
    assert cleaned[4]["status"] == "empty"
    assert cleaned[4]["raw_items"][0]["text"] == "a"
    assert cleaned[4]["subtitle_filter"]["reason"] == "outside_subtitle_track"
    assert [frame["text"] for i, frame in enumerate(cleaned) if i != 4] == [
        frame["text"] for i, frame in enumerate(frames) if i != 4
    ]


def test_short_real_lyrics_on_subtitle_track_are_preserved() -> None:
    frames = [_frame(i, text) for i, text in enumerate([
        "one two three", "one two three", "another lyric", "another lyric",
        "final words", "final words", "I", "a", "爱",
    ])]
    assert [frame["text"] for frame in ocr.refine_subtitle_frames(frames)] == [
        frame["text"] for frame in frames
    ]


def test_multiple_supported_subtitle_rows_are_preserved() -> None:
    frames = [_frame(i, f"lyric phrase {i // 2}", y=330 if i < 12 else 120)
              for i in range(24)]
    assert [frame["text"] for frame in ocr.refine_subtitle_frames(frames)] == [
        frame["text"] for frame in frames
    ]


def test_manual_selection_and_insufficient_track_evidence_are_preserved() -> None:
    frames = [_frame(i, "identical lyric") for i in range(8)]
    frames.append(_frame(8, "a", y=24, height=46))
    assert ocr.refine_subtitle_frames(frames) == frames
    assert ocr.refine_subtitle_frames(frames, active_row="top") == frames
    assert ocr.refine_subtitle_frames([{"time": 0, "text": "I love you"}]) == [
        {"time": 0, "text": "I love you"}
    ]


def test_shorter_clip_with_different_subtitle_font_and_position_is_preserved() -> None:
    frames = [_frame(i, f"main lyric {i // 2}") for i in range(60)]
    frames += [_frame(i + 60, text, y=100, height=40) for i, text in enumerate([
        "We are here", "We are here", "The sky is blue", "The sky is blue",
        "Let us sing", "Let us sing", "A new day", "A new day",
    ])]
    cleaned = ocr.refine_subtitle_frames(frames)
    assert [frame["text"] for frame in cleaned] == [frame["text"] for frame in frames]


def test_single_clear_ending_phrase_at_a_new_position_is_preserved() -> None:
    frames = [_frame(i, f"main lyric {i // 4}") for i in range(60)]
    frames += [_frame(60 + i, "This is the ending", y=100, height=40) for i in range(12)]
    cleaned = ocr.refine_subtitle_frames(frames)
    assert [frame["text"] for frame in cleaned] == [frame["text"] for frame in frames]


def test_geometry_free_observation_is_preserved_alongside_an_established_track() -> None:
    frames = [_frame(i, f"main lyric {i // 4}") for i in range(60)]
    frame = {"time": 15, **ocr.process_ocr_output([
        {"text": "Real lyrics without box", "confidence": 0.99},
    ])}
    frames.append(frame)
    assert ocr.refine_subtitle_frames(frames)[-1] == frame


def test_accepted_phrase_outside_track_is_not_subject_to_a_second_confidence_threshold() -> None:
    frames = [_frame(i, f"main lyric {i // 4}") for i in range(60)]
    ending = {"time": 15, **ocr.process_ocr_output([
        [_box(100, 100, 400, 40), "A quiet ending", 0.70],
    ])}
    frames.append(ending)
    assert ocr.refine_subtitle_frames(frames)[-1] == ending
