"""Dependency-free subtitle style and line transition detection."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import fmean, median
from typing import Any

from config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MAX_BLANK_FRAMES_INSIDE_LINE,
    DEFAULT_MIN_LINE_GAP_MS,
    DEFAULT_SAME_THRESHOLD,
    DEFAULT_STYLE,
    DEFAULT_SWITCH_CONFIRM_FRAMES,
    STYLE_CHOICES,
)
from utils import levenshtein_distance, normalize_match_text, text_similarity, text_variants


Frame = Mapping[str, Any]
Candidate = dict[str, Any]

_MIN_VISUAL_SPACE_VOTES = 2
_MIN_VISUAL_SPACE_RATIO = 0.30
_LINE_OCR_VARIANT_MIN_SIMILARITY = 95.0
_LINE_OCR_VARIANT_EXTRA_CONFIRM_FRAMES = 1
_LINE_OCR_CONTEXT_FRAMES = 64
_LINE_OCR_CONTEXT_SECONDS = 8.0


def _finite_float(value: object, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _confidence(value: object, default: float) -> float:
    number = _finite_float(value, default)
    if 1.0 < number <= 100.0:
        number /= 100.0
    return min(1.0, max(0.0, number))


def _space_boundaries(text: object, match_text: str) -> set[int]:
    """Return compact-text positions where OCR preserved an explicit space."""

    display_text = text_variants(text)["display_text"]
    parts = display_text.split(" ")
    if len(parts) < 2:
        return set()
    compact_parts = [normalize_match_text(part) for part in parts]
    if any(not part for part in compact_parts) or "".join(compact_parts) != match_text:
        return set()

    boundaries: set[int] = set()
    position = 0
    for part in compact_parts[:-1]:
        position += len(part)
        if 0 < position < len(match_text):
            boundaries.add(position)
    return boundaries


def _fragment_boundaries(frame: Frame, match_text: str) -> set[int]:
    """Return positions where RapidOCR split one visual row into text boxes."""

    selected_line = frame.get("selected_line")
    if not isinstance(selected_line, Mapping):
        return set()
    items = selected_line.get("items")
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return set()

    parts: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            return set()
        part = normalize_match_text(item.get("text", ""))
        if part:
            parts.append(part)
    if len(parts) < 2 or "".join(parts) != match_text:
        return set()

    boundaries: set[int] = set()
    position = 0
    for part in parts[:-1]:
        position += len(part)
        if 2 <= position <= len(match_text) - 2:
            boundaries.add(position)
    return boundaries


def _candidate_display_boundaries(frame: Frame, display_text: str, match_text: str) -> list[int]:
    boundaries = _space_boundaries(display_text, match_text)
    boundaries.update(_fragment_boundaries(frame, match_text))
    return sorted(boundaries)


def _candidate_from_frame(frame: Frame, index: int) -> Candidate:
    text = frame.get("text", frame.get("display_text", frame.get("raw_text", "")))
    variants = text_variants(text)
    display_text = variants["display_text"]
    time_value = frame.get("time", frame.get("timestamp", frame.get("time_seconds", index)))
    selected_line = frame.get("selected_line")
    selected_box = selected_line.get("box") if isinstance(selected_line, Mapping) else None
    box = frame.get("box")
    if box is None:
        box = frame.get("selected_box")
    if box is None:
        box = selected_box
    candidate: Candidate = {
        "frame": str(frame.get("frame", frame.get("frame_name", index))),
        "time": _finite_float(time_value, float(index)),
        **variants,
        "confidence": _confidence(frame.get("confidence"), 1.0 if display_text else 0.0),
        "box": box,
        "status": str(frame.get("status", "")),
        "_source_index": index,
    }
    candidate["display_boundaries"] = _candidate_display_boundaries(
        frame,
        display_text,
        candidate["match_text"],
    )
    return candidate


def _candidate_from_value(value: object) -> Candidate:
    if isinstance(value, Mapping):
        candidate = _candidate_from_frame(value, 0)
        if "match_text" in value:
            candidate["match_text"] = normalize_match_text(value["match_text"])
        return candidate
    return _candidate_from_frame({"text": value}, 0)


def _box_bounds(box: object) -> tuple[float, float, float, float] | None:
    if not isinstance(box, Sequence) or isinstance(box, (str, bytes)):
        return None
    values = list(box)
    if len(values) == 4 and all(isinstance(item, (int, float)) for item in values):
        x1, y1, x2, y2 = (float(item) for item in values)
        if x2 < x1 or y2 < y1:
            return None
        return x1, y1, x2, y2

    points: list[tuple[float, float]] = []
    for point in values:
        if (
            isinstance(point, Sequence)
            and not isinstance(point, (str, bytes))
            and len(point) >= 2
            and isinstance(point[0], (int, float))
            and isinstance(point[1], (int, float))
        ):
            points.append((float(point[0]), float(point[1])))
    if not points:
        return None
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _same_visual_row(left_box: object, right_box: object) -> bool:
    left = _box_bounds(left_box)
    right = _box_bounds(right_box)
    if left is None or right is None:
        return False
    left_height = max(left[3] - left[1], 1.0)
    right_height = max(right[3] - right[1], 1.0)
    overlap = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    vertical_overlap = overlap / min(left_height, right_height)
    left_center = (left[1] + left[3]) / 2.0
    right_center = (right[1] + right[3]) / 2.0
    center_delta = abs(left_center - right_center) / max(left_height, right_height)
    return vertical_overlap >= 0.60 and center_delta <= 0.40


def same_line(
    left: object,
    right: object,
    *,
    style: str = DEFAULT_STYLE,
    threshold: float = DEFAULT_SAME_THRESHOLD,
    time_gap: float | None = None,
    box_left: object = None,
    box_right: object = None,
    confidence_left: float | None = None,
    confidence_right: float | None = None,
) -> bool:
    """Decide whether two OCR observations can belong to one subtitle line.

    Short text is deliberately conservative: a one-character difference only
    merges when timing, row position, and confidence jointly indicate OCR noise.
    """

    if style not in STYLE_CHOICES:
        raise ValueError(f"unsupported subtitle style: {style}")
    if not 0 <= float(threshold) <= 100:
        raise ValueError("threshold must be between 0 and 100")

    left_candidate = _candidate_from_value(left)
    right_candidate = _candidate_from_value(right)
    left_text = left_candidate["match_text"]
    right_text = right_candidate["match_text"]
    if not left_text or not right_text:
        return False
    if left_text == right_text:
        return True

    if style == "typewriter" and right_text.startswith(left_text):
        return True

    if style == "auto":
        style = "line"

    if time_gap is None:
        time_gap = abs(right_candidate["time"] - left_candidate["time"])
    if box_left is None:
        box_left = left_candidate.get("box")
    if box_right is None:
        box_right = right_candidate.get("box")
    if confidence_left is None:
        confidence_left = left_candidate.get("confidence")
    if confidence_right is None:
        confidence_right = right_candidate.get("confidence")

    longest = max(len(left_text), len(right_text))
    distance = levenshtein_distance(left_text, right_text)
    similarity = 100.0 * (1.0 - distance / longest)

    if longest < 5:
        if longest < 3 or distance != 1:
            return False
        if time_gap is None or time_gap > 0.50:
            return False
        if not _same_visual_row(box_left, box_right):
            return False
        if confidence_left is None or confidence_right is None:
            return False
        return min(float(confidence_left), float(confidence_right)) < 0.80

    length_ratio = min(len(left_text), len(right_text)) / longest
    return length_ratio >= 0.70 and similarity >= float(threshold)


def detect_style_details(
    frames: Sequence[Frame],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    same_threshold: float = DEFAULT_SAME_THRESHOLD,
) -> dict[str, Any]:
    """Return a JSON-compatible explanation of the style hint."""

    candidates = [
        _candidate_from_frame(frame, index)
        for index, frame in enumerate(frames)
    ]
    candidates = [
        candidate
        for candidate in candidates
        if candidate["match_text"] and candidate["confidence"] >= confidence_threshold
    ]
    candidates.sort(key=lambda item: (item["time"], item["_source_index"]))

    exact_pairs = 0
    similar_pairs = 0
    prefix_extensions = 0
    changed_pairs = 0
    for left, right in zip(candidates, candidates[1:]):
        left_text = left["match_text"]
        right_text = right["match_text"]
        if left_text == right_text:
            exact_pairs += 1
        elif right_text.startswith(left_text) and len(right_text) > len(left_text):
            prefix_extensions += 1
        elif text_similarity(left_text, right_text, normalize=False) >= same_threshold:
            similar_pairs += 1
        else:
            changed_pairs += 1

    pair_count = max(0, len(candidates) - 1)
    stable_pairs = exact_pairs + similar_pairs
    if (
        pair_count >= 2
        and prefix_extensions >= 2
        and prefix_extensions >= changed_pairs
        and prefix_extensions / pair_count >= 0.25
    ):
        hint = "typewriter"
    elif pair_count >= 1 and stable_pairs / pair_count >= 0.40:
        hint = "line"
    else:
        hint = "uncertain"

    return {
        "style_hint": hint,
        "non_empty_frames": len(candidates),
        "pair_count": pair_count,
        "exact_pairs": exact_pairs,
        "similar_pairs": similar_pairs,
        "prefix_extensions": prefix_extensions,
        "changed_pairs": changed_pairs,
    }


def detect_style(
    frames: Sequence[Frame],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    same_threshold: float = DEFAULT_SAME_THRESHOLD,
) -> str:
    """Return ``line``, ``typewriter``, or ``uncertain`` without rerunning OCR."""

    return detect_style_details(
        frames,
        confidence_threshold=confidence_threshold,
        same_threshold=same_threshold,
    )["style_hint"]


def _candidate_text(value: object) -> tuple[str, str, float]:
    candidate = _candidate_from_value(value)
    return candidate["display_text"], candidate["match_text"], candidate["confidence"]


def select_medoid(candidates: Sequence[object]) -> str:
    """Select the observed text with minimum total edit distance."""

    observations = [_candidate_text(candidate) for candidate in candidates]
    observations = [item for item in observations if item[1]]
    if not observations:
        return ""

    variants: dict[str, dict[str, Any]] = {}
    for index, (display, match, confidence) in enumerate(observations):
        entry = variants.setdefault(
            display,
            {"match": match, "confidences": [], "first_index": index},
        )
        entry["confidences"].append(confidence)

    def rank(item: tuple[str, dict[str, Any]]) -> tuple[float, float, int, int]:
        display, entry = item
        total_distance = sum(
            levenshtein_distance(entry["match"], other_match)
            for _, other_match, _ in observations
        )
        average_confidence = fmean(entry["confidences"])
        return (
            float(total_distance),
            -average_confidence,
            -len(entry["match"]),
            int(entry["first_index"]),
        )

    return min(variants.items(), key=rank)[0]


def _public_candidate(candidate: Candidate) -> dict[str, Any]:
    result = {
        "frame": candidate["frame"],
        "time": candidate["time"],
        "raw_text": candidate["raw_text"],
        "display_text": candidate["display_text"],
        "match_text": candidate["match_text"],
        "confidence": candidate["confidence"],
    }
    if candidate.get("display_boundaries"):
        result["display_boundaries"] = list(candidate["display_boundaries"])
    if candidate.get("status"):
        result["status"] = candidate["status"]
    if candidate.get("box") is not None:
        result["box"] = candidate["box"]
    return result


def _representative_candidate(cluster: Sequence[Candidate], style: str) -> Candidate:
    reference = cluster[0].get("_ocr_reference") if style == "line" else None
    if reference:
        matching = [item for item in cluster if item["match_text"] == reference]
        if matching:
            return max(matching, key=lambda item: item["confidence"])
    if style == "typewriter":
        tail = cluster[-max(3, min(5, len(cluster))):]
        return max(
            tail,
            key=lambda item: (
                len(item["match_text"]),
                item["confidence"],
                item["time"],
            ),
        )
    medoid_text = select_medoid(cluster)
    matching = [item for item in cluster if item["display_text"] == medoid_text]
    return max(matching or list(cluster), key=lambda item: item["confidence"])


def _insert_display_spaces(display_text: str, boundaries: Sequence[int]) -> str:
    boundary_set = set(boundaries)
    result: list[str] = []
    match_position = 0
    pending_space = False

    for character in display_text:
        if character.isspace():
            if result and result[-1] != " ":
                result.append(" ")
            pending_space = False
            continue
        contribution = normalize_match_text(character)
        if contribution and pending_space and result and result[-1] != " ":
            result.append(" ")
        if contribution:
            pending_space = False
        result.append(character)
        match_position += len(contribution)
        if match_position in boundary_set:
            pending_space = True
    return "".join(result).strip()


def _display_text_from_cluster(
    cluster: Sequence[Candidate],
    representative: Candidate,
) -> tuple[str, list[dict[str, float | int]]]:
    compatible = [
        item
        for item in cluster
        if item["match_text"] == representative["match_text"]
    ]
    votes: Counter[int] = Counter()
    for item in compatible:
        votes.update(set(item.get("display_boundaries", [])))

    minimum_votes = max(
        _MIN_VISUAL_SPACE_VOTES,
        math.ceil(len(compatible) * _MIN_VISUAL_SPACE_RATIO),
    )
    accepted = sorted(
        position
        for position, vote_count in votes.items()
        if vote_count >= minimum_votes
        and 0 < position < len(representative["match_text"])
    )
    details = (
        [
            {
                "position": position,
                "votes": votes[position],
                "compatible_frames": len(compatible),
                "ratio": round(votes[position] / len(compatible), 6),
            }
            for position in accepted
        ]
        if compatible
        else []
    )
    return _insert_display_spaces(representative["display_text"], accepted), details


def _cluster_matches(
    cluster: Sequence[Candidate],
    candidate: Candidate,
    *,
    style: str,
    threshold: float,
) -> bool:
    if style == "line" and _same_ocr_event(cluster, candidate):
        return True
    representative = _representative_candidate(cluster, style)
    return same_line(
        representative,
        candidate,
        style=style,
        threshold=threshold,
    )


def _same_ocr_event(cluster: Sequence[Candidate], candidate: Candidate) -> bool:
    event = candidate.get("_ocr_event")
    return event is not None and cluster[-1].get("_ocr_event") == event


def _same_line_extent(left: Candidate, right: Candidate) -> bool:
    left_box = _box_bounds(left.get("box"))
    right_box = _box_bounds(right.get("box"))
    if left_box is None or right_box is None:
        return False
    if not all(math.isfinite(value) for value in (*left_box, *right_box)):
        return False
    if not _same_visual_row(left_box, right_box):
        return False
    height = max(left_box[3] - left_box[1], right_box[3] - right_box[1], 1.0)
    return max(abs(left_box[0] - right_box[0]), abs(left_box[2] - right_box[2])) <= height * 0.45


def _split_ascii_affix(left: str, right: str) -> tuple[str, str] | None:
    """拆分紧贴中文主体的首尾短 ASCII 字母/数字附着串。"""

    if len(right) <= len(left):
        return None
    start = right.find(left)
    if start == -1:
        return None
    prefix = right[:start]
    suffix = right[start + len(left):]
    total_extra = len(prefix) + len(suffix)
    if not 1 <= total_extra <= 6:
        return None
    if not all(char.isascii() and char.isalnum() for char in prefix + suffix):
        return None
    return prefix, suffix


def _is_fused_ascii_affix(reference: Candidate, candidate: Candidate) -> bool:
    """判断附着短 ASCII 缀是否在显示文本中与歌词主体无空格直接粘连。"""

    left = reference["match_text"]
    right = candidate["match_text"]
    parts = _split_ascii_affix(left, right)
    if parts is None:
        return False
    prefix, suffix = parts
    display_text = str(candidate.get("display_text", ""))
    if not display_text:
        return False

    prefix_end = len(prefix)
    body_end = prefix_end + len(left)
    saw_prefix_end = prefix_end == 0
    prefix_gap_has_space = False
    saw_body_end = False
    suffix_gap_has_space = False
    match_pos = 0

    for char in display_text:
        if char.isspace():
            if prefix_end > 0 and saw_prefix_end and match_pos == prefix_end:
                prefix_gap_has_space = True
            if suffix and saw_body_end and match_pos == body_end:
                suffix_gap_has_space = True
            continue
        contribution = normalize_match_text(char)
        if not contribution:
            continue
        match_pos += len(contribution)
        if prefix_end > 0 and not saw_prefix_end and match_pos >= prefix_end:
            saw_prefix_end = True
        if suffix and not saw_body_end and match_pos >= body_end:
            saw_body_end = True

    if prefix and prefix_gap_has_space:
        return False
    if suffix and suffix_gap_has_space:
        return False
    return True


def _line_ocr_relation(reference: Candidate, candidate: Candidate) -> str | None:
    """Recognize bounded internal corruption or a small Latin edge attachment.

    This is only a proposal for a complete, continuously sampled event. Multiple
    observations must corroborate it before the state machine accepts a variant.
    """

    left = reference["match_text"]
    right = candidate["match_text"]
    if left == right:
        return "exact" if _same_line_extent(reference, candidate) else None
    if not _same_visual_row(reference.get("box"), candidate.get("box")):
        return None

    if len(right) <= len(left) and _same_line_extent(reference, candidate):
        prefix = 0
        for first, second in zip(left, right):
            if first != second:
                break
            prefix += 1
        suffix = 0
        for first, second in zip(left[prefix:][::-1], right[prefix:][::-1]):
            if first != second:
                break
            suffix += 1
        if (
            prefix >= 3
            and suffix >= 3
            and levenshtein_distance(left, right) <= min(4, len(left) // 4)
        ):
            return "internal"

    affix_parts = _split_ascii_affix(left, right)
    if affix_parts is None:
        return None
    affix_prefix, affix_suffix = affix_parts
    reference_box = _box_bounds(reference.get("box"))
    candidate_box = _box_bounds(candidate.get("box"))
    if reference_box is None or candidate_box is None:
        return None
    if not all(math.isfinite(value) for value in (*reference_box, *candidate_box)):
        return None
    height = max(reference_box[3] - reference_box[1], candidate_box[3] - candidate_box[1], 1.0)
    ref_width = max(reference_box[2] - reference_box[0], 1.0)

    def valid_extension(extra: str, *, is_suffix: bool) -> bool:
        moving_edge = 2 if is_suffix else 0
        extension = (candidate_box[moving_edge] - reference_box[moving_edge]) * (1 if is_suffix else -1)
        expected = max(
            (len(extra) + 1) * ref_width / len(left),
            height * 4.5,
        )
        return -height * 0.25 <= extension <= expected

    if affix_prefix and affix_suffix:
        if valid_extension(affix_prefix, is_suffix=False) and valid_extension(affix_suffix, is_suffix=True):
            return "affix"
        return None

    is_suffix = bool(affix_suffix)
    extra = affix_suffix if is_suffix else affix_prefix
    fixed_edge = 0 if is_suffix else 2
    if (
        abs(reference_box[fixed_edge] - candidate_box[fixed_edge]) <= height * 0.65
        and valid_extension(extra, is_suffix=is_suffix)
    ):
        return "affix"
    return None


def _mark_line_ocr_events(
    candidates: Sequence[Candidate],
    *,
    confidence_threshold: float,
    switch_confirm_frames: int,
    continuity_gap: float,
) -> None:
    """Use stable observed text as an anchor; never chain fuzzy comparisons.

    Missing interior characters leave the physical line extent unchanged. An
    attached background word can extend one edge while the other stays fixed.
    Both need several inconsistent readings, or a low-confidence error bracketed
    by the same text. Stable A/B and A/B/A lyrics remain independent events.
    """

    def usable(candidate: Candidate) -> bool:
        return bool(
            candidate["match_text"]
            and candidate.get("status") != "low_confidence"
            and candidate["confidence"] >= confidence_threshold
            and _box_bounds(candidate.get("box")) is not None
        )

    def runs(start: int, end: int) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        for index in range(start, end):
            if result and candidates[index]["match_text"] == candidates[result[-1][0]]["match_text"]:
                result[-1] = (result[-1][0], index + 1)
            else:
                result.append((index, index + 1))
        return result

    # Requiring two real observations also protects a requested one-frame mode
    # from acquiring a consensus based on one lucky OCR reading.
    anchor_frames = max(2, switch_confirm_frames)
    anchors: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(candidates) + 1):
        if (
            index < len(candidates)
            and usable(candidates[index - 1])
            and usable(candidates[index])
            and candidates[index]["time"] - candidates[index - 1]["time"] <= continuity_gap
            and candidates[index]["match_text"] == candidates[start]["match_text"]
            and _same_line_extent(candidates[start], candidates[index])
        ):
            continue
        if index - start >= anchor_frames and usable(candidates[start]):
            anchors.append((start, index))
        start = index

    anchors.sort(key=lambda span: (-len(candidates[span[0]]["match_text"]), span[0]))
    stable_limit = max(3, switch_confirm_frames + 1)
    text_runs = [(0, 0)] * len(candidates)
    for begin, end in runs(0, len(candidates)):
        for index in range(begin, end):
            text_runs[index] = (begin, end)
    checked_windows: dict[tuple[Any, ...], tuple[int, int, int]] = {}
    generation = 0
    for anchor_start, anchor_end in anchors:
        reference = candidates[anchor_start]
        text = reference["match_text"]
        hanzi_count = sum("\u3400" <= char <= "\u9fff" for char in text)
        if reference.get("_ocr_event") is not None or hanzi_count < 4:
            continue
        allow_internal = len(text) >= 8 and hanzi_count >= 5
        # Time/frame do not affect a relation. Equivalent anchors can reuse a
        # failed window until another reference marks frames inside that window.
        signature = (text, _box_bounds(reference.get("box")), min(reference["confidence"], 0.90))
        checked = checked_windows.get(signature)
        if checked and checked[2] == generation and checked[0] <= anchor_start and anchor_end <= checked[1]:
            continue
        left, right = anchor_start, anchor_end
        # Keep the complete stable anchor. Only extra context used to merge OCR
        # jitter is bounded, including lookahead probes for stable alternatives.
        left_limit = max(0, anchor_start - _LINE_OCR_CONTEXT_FRAMES)
        right_limit = min(len(candidates), anchor_end + _LINE_OCR_CONTEXT_FRAMES)
        left_time = candidates[anchor_start]["time"] - _LINE_OCR_CONTEXT_SECONDS
        right_time = candidates[anchor_end - 1]["time"] + _LINE_OCR_CONTEXT_SECONDS
        relations: dict[int, str | None] = {}

        def in_context(index: int) -> bool:
            return (
                left_limit <= index < right_limit
                and left_time <= candidates[index]["time"] <= right_time
            )

        def same_shifted_line(neighbor: Candidate, candidate: Candidate) -> bool:
            """容忍同一句完整字幕在镜头微移时的平滑边界偏移。"""
            neighbor_box = _box_bounds(neighbor.get("box"))
            candidate_box = _box_bounds(candidate.get("box"))
            if neighbor_box is None or candidate_box is None:
                return False
            if not _same_visual_row(neighbor_box, candidate_box):
                return False
            height = max(neighbor_box[3] - neighbor_box[1], candidate_box[3] - candidate_box[1], 1.0)
            return max(
                abs(neighbor_box[0] - candidate_box[0]),
                abs(neighbor_box[2] - candidate_box[2]),
            ) <= height * 0.65

        def extends(index: int, direction: int) -> bool:
            if not (
                in_context(index)
                and usable(candidates[index])
                and abs(candidates[index]["time"] - candidates[index - direction]["time"]) <= continuity_gap
                and candidates[index].get("_ocr_event") is None
            ):
                return False
            if index not in relations:
                relation = _line_ocr_relation(reference, candidates[index])
                if (
                    relation is None
                    and candidates[index]["match_text"] == text
                    and same_shifted_line(candidates[index - direction], candidates[index])
                ):
                    relation = "exact"
                relations[index] = relation
            return relations[index] is not None

        def stable_alternative(index: int, direction: int) -> bool:
            alternative = candidates[index]["match_text"]
            if alternative == text:
                return False
            begin, end = text_runs[index]
            available = end - index if direction == 1 else index - begin + 1
            required = stable_limit if available >= stable_limit else anchor_frames
            if available < required:
                return False
            indices = [index + offset * direction for offset in range(required)]
            # A stable text run straddling the context edge is a possible new
            # lyric. Missing lookahead is not evidence that it is OCR jitter.
            if any(not in_context(position) for position in indices):
                return True
            if not all(extends(position, direction) for position in indices):
                return False
            if required == stable_limit:
                return True
            if all(
                relations.get(position) == "affix"
                and _is_fused_ascii_affix(reference, candidates[position])
                for position in indices
            ):
                # 无空格紧粘在主句上的短 ASCII 附着可能是持续 2 帧的背景文字粘连，先纳入窗口再统一校验
                return False
            confidence = max(candidates[position]["confidence"] for position in indices)
            # Whether both stable neighbors are reachable is checked below.
            # Defer this possible recovered error instead of cutting it early.
            if confidence < 0.80 and reference["confidence"] - confidence >= 0.10:
                return False
            return len(alternative) == len(text) or all(
                left <= index - offset * direction < right
                and candidates[index - offset * direction]["match_text"] == text
                for offset in range(1, anchor_frames + 1)
            )

        while left > 0 and extends(left - 1, -1):
            if stable_alternative(left - 1, -1):
                break
            left -= 1
        while right < len(candidates) and extends(right, 1):
            if stable_alternative(right, 1):
                break
            right += 1

        # Confirmed alternatives next to a stable anchor are transitions, even
        # when a different part of this window contains genuine OCR jitter.
        blocks = runs(left, right)
        for position, (run_start, run_end) in enumerate(blocks):
            alternative = candidates[run_start]["match_text"]
            if alternative == text:
                continue
            neighbors = blocks[max(0, position - 1):position] + blocks[position + 1:position + 2]
            stable_neighbors = sum(
                candidates[begin]["match_text"] == text and end - begin >= anchor_frames
                for begin, end in neighbors
            )
            confidence = max(item["confidence"] for item in candidates[run_start:run_end])
            fused_affix = (
                run_end - run_start < stable_limit
                and all(
                    relations.get(idx) == "affix"
                    and _is_fused_ascii_affix(reference, candidates[idx])
                    for idx in range(run_start, run_end)
                )
            )
            recovered_error = (
                stable_neighbors == 2
                and confidence < 0.80
                and reference["confidence"] - confidence >= 0.10
            )
            confirmed_change = (
                run_end - run_start >= anchor_frames
                and (len(alternative) == len(text) or stable_neighbors > 0)
                and not recovered_error
                and not fused_affix
            )
            if run_end - run_start < stable_limit and not confirmed_change:
                continue
            if run_end <= anchor_start:
                left = run_end
            elif run_start >= anchor_end:
                right = min(right, run_start)
        checked_windows[signature] = (left, right, generation)
        window = candidates[left:right]
        alternatives = [item for item in window if item["match_text"] != text]
        if not alternatives:
            continue
        kinds = {
            relations[index]
            for index in range(left, right)
            if candidates[index]["match_text"] != text
        }
        distinct = {item["match_text"] for item in alternatives}
        reference_count = len(window) - len(alternatives)
        alternative_runs = [
            (run_start, run_end)
            for run_start, run_end in runs(left, right)
            if candidates[run_start]["match_text"] != text
        ]
        recovered = (
            window[0]["match_text"] == text
            and window[-1]["match_text"] == text
        )
        if kinds == {"affix"}:
            all_fused = all(_is_fused_ascii_affix(reference, item) for item in alternatives)
            corroborated = (
                reference_count >= max(3, anchor_frames)
                and len(alternatives) <= reference_count
                and (
                    (
                        len(distinct) >= 2
                        and all(end - begin < anchor_frames for begin, end in alternative_runs)
                    )
                    or (
                        all_fused
                        and all(end - begin < stable_limit for begin, end in alternative_runs)
                        and (
                            len(distinct) >= 2
                            or reference["confidence"] > max(item["confidence"] for item in alternatives)
                        )
                    )
                )
            )
        elif kinds == {"internal"} and allow_internal:
            unstable_readings = any(end - begin < anchor_frames for begin, end in alternative_runs)
            corroborated = (
                len(distinct) >= 2
                and unstable_readings
                and (recovered or any(len(variant) < len(text) for variant in distinct))
            ) or (
                recovered
                and len(alternative_runs) == 1
                and len(alternatives) < stable_limit
                and max(item["confidence"] for item in alternatives) < 0.80
                and reference["confidence"] - max(item["confidence"] for item in alternatives) >= 0.10
            )
        else:
            corroborated = False
        if corroborated:
            generation += 1
            for item in window:
                item["_ocr_event"] = anchor_start
                item["_ocr_reference"] = text


def _is_near_exact_line_variant(
    cluster: Sequence[Candidate],
    candidate: Candidate,
    *,
    threshold: float,
) -> bool:
    """Accept only a very narrow class of repeated whole-line OCR noise.

    ``same_line`` is intentionally broad enough to flag similar neighboring
    lyrics for QA. This narrower check only selects transitions that need one
    extra confirmation frame; it never merges the candidate by itself.
    """

    representative = _representative_candidate(cluster, "line")
    left_text = representative["match_text"]
    right_text = candidate["match_text"]
    if not left_text or len(left_text) != len(right_text):
        return False
    if not any("\u3400" <= char <= "\u9fff" for char in left_text):
        return False
    if levenshtein_distance(left_text, right_text) != 1:
        return False
    strict_threshold = max(float(threshold), _LINE_OCR_VARIANT_MIN_SIMILARITY)
    return text_similarity(left_text, right_text, normalize=False) >= strict_threshold


def _text_was_observed(cluster: Sequence[Candidate], candidate: Candidate) -> bool:
    return any(item["match_text"] == candidate["match_text"] for item in cluster)


def _line_from_cluster(cluster: Sequence[Candidate], style: str) -> dict[str, Any]:
    representative = _representative_candidate(cluster, style)
    display_text, visual_spaces = _display_text_from_cluster(cluster, representative)
    start_time = min(item["time"] for item in cluster)
    end_time = max(item["time"] for item in cluster)
    result = {
        "start_time_raw": start_time,
        "start_time_offset": start_time,
        "end_time": end_time,
        "text": display_text,
        "confidence": round(fmean(item["confidence"] for item in cluster), 6),
        "support_frames": len(cluster),
        "text_candidates": [_public_candidate(item) for item in cluster],
        "qa_flags": [],
    }
    if visual_spaces:
        result["visual_spaces"] = visual_spaces
    return result


def _rejected_from_cluster(
    cluster: Sequence[Candidate],
    reason: str,
    style: str,
) -> dict[str, Any]:
    representative = _representative_candidate(cluster, style)
    display_text, visual_spaces = _display_text_from_cluster(cluster, representative)
    result = {
        "reason": reason,
        "start_time": min(item["time"] for item in cluster),
        "end_time": max(item["time"] for item in cluster),
        "text": display_text,
        "confidence": round(fmean(item["confidence"] for item in cluster), 6),
        "support_frames": len(cluster),
        "text_candidates": [_public_candidate(item) for item in cluster],
    }
    if visual_spaces:
        result["visual_spaces"] = visual_spaces
    return result


def _blank_intervals(candidates: Sequence[Candidate]) -> list[dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    current: list[Candidate] = []
    for candidate in candidates:
        if not candidate["display_text"] and candidate.get("status") != "low_confidence":
            current.append(candidate)
            continue
        if current:
            intervals.append(
                {
                    "start_time": current[0]["time"],
                    "end_time": current[-1]["time"],
                    "frame_count": len(current),
                    "frames": [item["frame"] for item in current],
                }
            )
            current = []
    if current:
        intervals.append(
            {
                "start_time": current[0]["time"],
                "end_time": current[-1]["time"],
                "frame_count": len(current),
                "frames": [item["frame"] for item in current],
            }
        )
    return intervals


def detect_line_switches(
    frames: Sequence[Frame],
    *,
    style: str = DEFAULT_STYLE,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    same_threshold: float = DEFAULT_SAME_THRESHOLD,
    switch_confirm_frames: int = DEFAULT_SWITCH_CONFIRM_FRAMES,
    min_line_gap_ms: int = DEFAULT_MIN_LINE_GAP_MS,
    max_blank_frames_inside_line: int = DEFAULT_MAX_BLANK_FRAMES_INSIDE_LINE,
) -> dict[str, Any]:
    """Cluster sequential OCR frames into line events with diagnostics."""

    if style not in STYLE_CHOICES:
        raise ValueError(f"unsupported subtitle style: {style}")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if not 0 <= same_threshold <= 100:
        raise ValueError("same_threshold must be between 0 and 100")
    if switch_confirm_frames < 1:
        raise ValueError("switch_confirm_frames must be at least 1")
    if min_line_gap_ms < 0:
        raise ValueError("min_line_gap_ms cannot be negative")
    if max_blank_frames_inside_line < 0:
        raise ValueError("max_blank_frames_inside_line cannot be negative")

    style_details = detect_style_details(
        frames,
        confidence_threshold=confidence_threshold,
        same_threshold=same_threshold,
    )
    effective_style = style
    if style == "auto":
        effective_style = style_details["style_hint"]
        if effective_style == "uncertain":
            effective_style = "line"

    candidates = [
        _candidate_from_frame(frame, index)
        for index, frame in enumerate(frames)
    ]
    candidates.sort(key=lambda item: (item["time"], item["_source_index"]))

    sampling_gaps = [
        right["time"] - left["time"]
        for left, right in zip(candidates, candidates[1:])
        if right["time"] > left["time"]
    ]
    continuity_gap = max(0.75, median(sampling_gaps) * 3) if sampling_gaps else 0.75
    if effective_style == "line" and same_threshold < 100:
        _mark_line_ocr_events(
            candidates,
            confidence_threshold=confidence_threshold,
            switch_confirm_frames=switch_confirm_frames,
            continuity_gap=continuity_gap,
        )

    lines: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    low_confidence: list[dict[str, Any]] = []
    current: list[Candidate] = []
    pending: list[Candidate] = []
    blank_streak = 0

    def close_current() -> None:
        nonlocal current
        if current:
            lines.append(_line_from_cluster(current, effective_style))
            current = []

    def reject_pending(reason: str) -> None:
        nonlocal pending
        if pending:
            rejected.append(_rejected_from_cluster(pending, reason, effective_style))
            pending = []

    def promote_pending() -> None:
        nonlocal current, pending
        required_frames = switch_confirm_frames
        if (
            current
            and pending
            and effective_style == "line"
            and _is_near_exact_line_variant(
                current,
                pending[0],
                threshold=same_threshold,
            )
        ):
            required_frames += _LINE_OCR_VARIANT_EXTRA_CONFIRM_FRAMES
        if len(pending) < required_frames:
            return
        if (
            current
            and effective_style == "line"
            and switch_confirm_frames >= 2
            and pending[0].get("_ocr_event") is None
            and max(Counter(item["match_text"] for item in pending).values()) < switch_confirm_frames
            and any(
                _cluster_matches(
                    current,
                    item,
                    style=effective_style,
                    threshold=same_threshold,
                )
                for item in pending
            )
        ):
            # 防止与当前行高度相似的单帧 OCR 抖动（如繁简混杂叠加单字误识）互不重复却抱团晋升为新行
            return
        close_current()
        current = pending
        pending = []

    for index, candidate in enumerate(candidates):
        if index and candidate["time"] - candidates[index - 1]["time"] > continuity_gap:
            close_current()
            reject_pending("time_gap")
            blank_streak = 0
        if candidate.get("status") == "low_confidence":
            item = _public_candidate(candidate)
            item["reason"] = "low_confidence"
            low_confidence.append(item)
            continue
        if not candidate["display_text"]:
            blank_streak += 1
            if blank_streak > max_blank_frames_inside_line:
                close_current()
                reject_pending("blank_timeout")
            continue

        if candidate["confidence"] < confidence_threshold:
            item = _public_candidate(candidate)
            item["reason"] = "low_confidence"
            low_confidence.append(item)
            continue
        blank_streak = 0

        if not current:
            if not pending:
                pending = [candidate]
            elif _cluster_matches(
                pending,
                candidate,
                style=effective_style,
                threshold=same_threshold,
            ):
                pending.append(candidate)
            else:
                reject_pending("unstable_pending")
                pending = [candidate]
            promote_pending()
            continue

        if (
            _text_was_observed(current, candidate)
            or (effective_style == "line" and _same_ocr_event(current, candidate))
            or (
                effective_style == "typewriter"
                and _cluster_matches(
                    current,
                    candidate,
                    style=effective_style,
                    threshold=same_threshold,
                )
            )
        ):
            reject_pending("ocr_jitter")
            current.append(candidate)
            continue

        if not pending:
            pending = [candidate]
        elif _cluster_matches(
            pending,
            candidate,
            style=effective_style,
            threshold=same_threshold,
        ):
            pending.append(candidate)
        else:
            reject_pending("unstable_pending")
            pending = [candidate]
        promote_pending()

    if pending:
        if not current and len(pending) >= switch_confirm_frames:
            current = pending
            pending = []
        else:
            reject_pending("unconfirmed_eof")
    close_current()

    lines.sort(key=lambda item: item["start_time_raw"])
    for previous, line in zip(lines, lines[1:]):
        gap_ms = (line["start_time_raw"] - previous["start_time_raw"]) * 1_000.0
        if gap_ms < min_line_gap_ms:
            line["qa_flags"].append("short_gap")
        if (
            normalize_match_text(previous.get("text", ""))
            != normalize_match_text(line.get("text", ""))
            and same_line(
                previous.get("text", ""),
                line.get("text", ""),
                threshold=same_threshold,
            )
        ):
            line["qa_flags"].append("similar_to_previous")

    return {
        "schema_version": 1,
        "style": effective_style,
        "style_hint": style_details["style_hint"],
        "style_details": style_details,
        "lines": lines,
        "blank_intervals": _blank_intervals(candidates),
        "low_confidence_frames": low_confidence,
        "rejected_candidates": rejected,
        "parameters": {
            "confidence_threshold": confidence_threshold,
            "same_threshold": same_threshold,
            "switch_confirm_frames": switch_confirm_frames,
            "min_line_gap_ms": min_line_gap_ms,
            "max_blank_frames_inside_line": max_blank_frames_inside_line,
        },
    }


detect_lines = detect_line_switches


__all__ = [
    "detect_line_switches",
    "detect_lines",
    "detect_style",
    "detect_style_details",
    "same_line",
    "select_medoid",
]
