import numpy as np
import pytest

from ownvlm.boxes import (decode_answer, flip_box, format_box, from_grid, has_left_right, has_spatial_word, iou,
                          parse_box, swap_left_right, to_grid)
from ownvlm.metrics import IOU_THRESHOLD, find_summary

GT = [60, 30, 160, 80]


def test_perfect_box_is_a_hit():
    assert iou(GT, GT) == pytest.approx(1.0)
    assert iou(GT, GT) >= IOU_THRESHOLD


def test_exercise2_overlap_and_shift():
    assert iou([10, 10, 110, 60], GT) == pytest.approx(1500 / 8500)
    assert iou([70, 30, 170, 80], GT) == pytest.approx(4500 / 5500)
    small = [200, 110, 220, 130]
    assert iou([210, 110, 230, 130], small) == pytest.approx(200 / 600)
    assert iou([70, 30, 170, 80], GT) >= IOU_THRESHOLD > iou([210, 110, 230, 130], small)


def test_disjoint_and_empty_boxes():
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0
    assert iou([5, 5, 5, 20], [0, 0, 10, 30]) == 0
    assert iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0


def test_exercise2_grid_format():
    cells = to_grid(GT, 500, 400)
    assert cells == [120, 75, 320, 200]
    assert format_box(cells, "digits") == "[120, 075, 320, 200]"
    decoded = from_grid(cells, 500, 400)
    assert np.abs(np.array(decoded) - GT).max() <= 0.25
    assert to_grid([0, 0, 500, 400], 500, 400) == [0, 0, 999, 999]


@pytest.mark.parametrize("style,text", [("digits", "[120, 075, 320, 200]"),
                                        ("loc", "<loc120><loc075><loc320><loc200>")])
def test_clean_answer_roundtrip(style, text):
    parsed = parse_box(text, style)
    assert parsed.cells == [120, 75, 320, 200] and not parsed.flags
    assert format_box(parsed.cells, style) == text
    box, _ = decode_answer(text, style, 500, 400)
    assert iou(box, GT) > 0.98


def test_swapped_corners_are_repaired():
    parsed = parse_box("[320, 200, 120, 075]", "digits")
    assert parsed.cells == [120, 75, 320, 200] and parsed.flags == {"swapped"}
    box, _ = decode_answer("[320, 200, 120, 075]", "digits", 500, 400)
    assert iou(box, GT) > 0.98


def test_extra_text_and_extra_numbers():
    parsed = parse_box("The box is [120, 075, 320, 200] in the photo.", "digits")
    assert parsed.cells == [120, 75, 320, 200] and parsed.flags == {"extra_text"}
    parsed = parse_box("[120, 075, 320, 200] [1, 2, 3, 4]", "digits")
    assert parsed.cells == [120, 75, 320, 200] and parsed.flags == {"extra_text", "extra_numbers"}
    parsed = parse_box("120 75 320 200", "digits")
    assert parsed.cells == [120, 75, 320, 200] and parsed.flags == {"extra_text"}


@pytest.mark.parametrize("style,text", [("digits", "the left zebra"), ("digits", "[120, 075, 320]"), ("digits", ""),
                                        ("loc", "<loc120><loc075><loc320>"), ("loc", "[120, 075, 320, 200]")])
def test_unparseable_answer_is_a_miss(style, text):
    box, flags = decode_answer(text, style, 500, 400)
    assert box is None and "missing" in flags
    summary = find_summary(np.array([0.0]), np.array([False]))
    assert summary["acc"] == 0 and summary["mean_iou"] == 0 and summary["parse_fail"] == 1


def test_out_of_range_and_empty():
    parsed = parse_box("[120, 075, 1320, 200]", "digits")
    assert parsed.cells == [120, 75, 999, 200] and "out_of_range" in parsed.flags
    parsed = parse_box("[120, 075, 120, 200]", "digits")
    assert "empty" in parsed.flags
    box, _ = decode_answer("[120, 075, 120, 200]", "digits", 500, 400)
    assert iou(box, GT) == 0


def test_find_summary_counts_unparsed_as_zero_iou():
    summary = find_summary(np.array([1.0, 0.6, 0.4, 0.9]), np.array([True, True, True, False]))
    assert summary == {"acc": 0.5, "mean_iou": 0.5, "parse_fail": 0.25, "n": 4}


def test_flip_is_an_involution_and_swaps_sides():
    assert flip_box(GT, 500) == [340, 30, 440, 80]
    assert flip_box(flip_box(GT, 500), 500) == GT
    assert swap_left_right("left zebra") == "right zebra"
    assert swap_left_right("Man on the Right, leftmost chair") == "Man on the Left, rightmost chair"
    assert swap_left_right(swap_left_right("guy on right in the lefthand corner")) == "guy on right in the lefthand corner"
    assert swap_left_right("the bright copyright sign") == "the bright copyright sign"
    assert has_left_right("left zebra") and not has_left_right("bright zebra")
    assert has_spatial_word("zebra in the middle") and not has_spatial_word("the lady with the blue shirt")


def test_float_format_of_the_ready_model():
    parsed = parse_box("[0.12, 0.08, 0.32, 0.2]", "floats")
    assert parsed.cells == [120, 80, 320, 200] and not parsed.flags
    assert format_box([120, 80, 320, 200], "floats") == "[0.12, 0.08, 0.32, 0.20]"
    parsed = parse_box("The person is located at [0.3, 0.5, 0.4, 0.6", "floats")
    assert parsed.cells == [300, 500, 400, 600] and parsed.flags == {"extra_text"}
    assert parse_box("[1.0, 0.5, 0.2, 0.9]", "floats").cells == [200, 500, 999, 900]
    assert not parse_box("on the left", "floats").ok
