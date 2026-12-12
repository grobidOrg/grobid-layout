"""Port of GROBID's LayoutBoxFilterTest.java, and the post-processing of PP-DocLayoutV3."""

import json
from pathlib import Path

import numpy as np

from grobid_layout import postprocess

TEXT = 2
IMAGE = 1


def boxes(*rows):
    return np.asarray(rows, dtype=np.float32).reshape(-1, 6)


def scores(result):
    return [float(s) for s in result[:, 1]]


def f32(value):
    return float(np.float32(value))


def test_threshold_keeps_only_higher_scores():
    raw = boxes(
        (TEXT, 0.5, 0, 0, 10, 10),
        (TEXT, 0.51, 100, 100, 110, 110),
        (-1, 0.9, 200, 200, 210, 210),
    )
    assert scores(postprocess.filter_boxes(raw, 600, 800, 0.5, IMAGE)) == [f32(0.51)]


def test_nms_drops_overlaps_of_the_same_class_only():
    # IoU of the two boxes (+1 pixel convention): 9191 / (10201 + 10201 - 9191) = 0.82
    best = (TEXT, 0.9, 0, 0, 100, 100)
    same_class = (TEXT, 0.8, 10, 0, 110, 100)
    other_class = (IMAGE, 0.7, 10, 0, 110, 100)
    raw = boxes(same_class, other_class, best)
    assert scores(raw[postprocess.nms(raw)]) == [f32(0.9), f32(0.7)]


def test_nms_drops_near_duplicates_of_another_class():
    raw = boxes((IMAGE, 0.6, 0, 0, 100, 99), (TEXT, 0.9, 0, 0, 100, 100))
    assert scores(raw[postprocess.nms(raw)]) == [f32(0.9)]


def test_nms_equal_scores_go_later_box_first():
    raw = boxes((TEXT, 0.9, 0, 0, 100, 100), (TEXT, 0.9, 1, 0, 101, 100))
    assert postprocess.nms(raw) == [1]


def test_iou_uses_inclusive_pixels():
    # intersection 5 x 10 = 50, areas 100 each
    iou = postprocess.iou(np.float32([0, 0, 9, 9]), np.float32([[5, 0, 14, 9]]))
    assert iou.dtype == np.float32
    assert iou[0] == np.float32(50) / np.float32(150)


def test_page_sized_image_dropped():
    raw = boxes((IMAGE, 0.9, 0, 0, 600, 800), (TEXT, 0.8, 10, 10, 100, 50))
    assert scores(postprocess.drop_page_sized_images(raw, 600, 800, IMAGE)) == [f32(0.8)]


def test_page_sized_image_kept_when_alone():
    raw = boxes((IMAGE, 0.9, 0, 0, 600, 800))
    assert scores(postprocess.drop_page_sized_images(raw, 600, 800, IMAGE)) == [f32(0.9)]


def test_page_sized_images_kept_when_nothing_else_is_left():
    raw = boxes((IMAGE, 0.9, 0, 0, 600, 800), (IMAGE, 0.8, 0, 0, 599, 800))
    assert len(postprocess.drop_page_sized_images(raw, 600, 800, IMAGE)) == 2


def test_landscape_page_uses_the_lower_share():
    # 85% of the page: above the 82% limit of landscape pages, below the 93% one of portrait pages
    text = (TEXT, 0.8, 10, 10, 100, 50)
    landscape = boxes((IMAGE, 0.9, 0, 0, 850, 600), text)
    assert len(postprocess.drop_page_sized_images(landscape, 1000, 600, IMAGE)) == 1
    portrait = boxes((IMAGE, 0.9, 0, 0, 600, 850), text)
    assert len(postprocess.drop_page_sized_images(portrait, 600, 1000, IMAGE)) == 2


def test_clip_to_the_page():
    clipped = postprocess.clip(boxes((TEXT, 0.9, -5, -3, 650, 900)), 600, 800)
    assert clipped[0, 2:].tolist() == [0.0, 0.0, 600.0, 800.0]


def test_box_outside_the_page_dropped():
    assert len(postprocess.clip(boxes((TEXT, 0.9, 650, 10, 700, 50)), 600, 800)) == 0


def test_no_box():
    result = postprocess.filter_boxes(np.zeros((0, 6), dtype=np.float32), 600, 800, 0.5, IMAGE)
    assert result.shape == (0, 6)


def test_filter_orders_by_score_and_clips():
    raw = boxes(
        (TEXT, 0.6, 10, 10, 100, 50),
        (IMAGE, 0.95, -4, 200, 300, 400),
        (TEXT, 0.3, 300, 300, 400, 400),
    )
    result = postprocess.filter_boxes(raw, 600, 800, 0.5, IMAGE)
    assert scores(result) == [f32(0.95), f32(0.6)]
    assert result[0, 2] == 0.0


# -- PP-DocLayoutV3: boxes with a reading order

LABELS = ["text", "image", "table", "inline_formula", "reference", "chart"]
V3_TEXT, V3_IMAGE, V3_TABLE, V3_INLINE, V3_REFERENCE, V3_CHART = range(6)


def ordered(*rows):
    return np.asarray(rows, dtype=np.float32).reshape(-1, 7)


def kept(raw, width=600, height=800):
    result = postprocess.filter_ordered_boxes(raw, width, height, 0.5, LABELS)
    assert result.shape[1] == 6
    return [(int(row[0]), *map(int, row[2:6])) for row in result]


def test_ordered_boxes_follow_the_reading_order_on_whole_pixels():
    raw = ordered(
        (V3_TEXT, 0.9, 10.4, 300.5, 200.6, 350.5, 2),
        (V3_TEXT, 0.6, 10.0, 100.0, 200.0, 150.0, 0),
        (V3_TEXT, 0.4, 10.0, 500.0, 200.0, 550.0, 1),
    )
    # half pixels go to the even one, like numpy.round
    assert kept(raw) == [(V3_TEXT, 10, 100, 200, 150), (V3_TEXT, 10, 300, 201, 350)]


def test_ordered_boxes_drop_the_block_of_references_and_tiny_boxes():
    raw = ordered(
        (V3_REFERENCE, 0.9, 10, 10, 500, 700, 0),
        (V3_TEXT, 0.9, 10, 10, 500, 30, 1),
        (V3_TEXT, 0.9, 10, 40, 15, 300, 2),
        (V3_TEXT, 0.9, 10, 310, 300, 315, 3),
    )
    assert kept(raw) == [(V3_TEXT, 10, 10, 500, 30)]


def test_ordered_boxes_keep_the_larger_of_two_overlapping():
    raw = ordered(
        (V3_TEXT, 0.9, 100, 100, 200, 200, 0),
        (V3_TEXT, 0.8, 90, 90, 400, 400, 1),
        (V3_TEXT, 0.9, 100, 500, 200, 600, 2),
        (V3_TEXT, 0.8, 100, 560, 200, 700, 3),
    )
    # the first is inside the second; the last two share 40% of the smaller one
    assert kept(raw) == [
        (V3_TEXT, 90, 90, 400, 400),
        (V3_TEXT, 100, 500, 200, 600),
        (V3_TEXT, 100, 560, 200, 700),
    ]


def test_ordered_boxes_drop_an_inline_formula_half_inside_another_box():
    raw = ordered(
        (V3_TEXT, 0.9, 100, 100, 400, 200, 0),
        (V3_INLINE, 0.9, 370, 120, 410, 140, 1),
        (V3_INLINE, 0.9, 380, 150, 420, 170, 2),
    )
    # three quarters of the first formula are in the text, half of the second
    assert kept(raw) == [(V3_TEXT, 100, 100, 400, 200), (V3_INLINE, 380, 150, 420, 170)]


def test_ordered_boxes_keep_an_image_inside_a_box_of_another_label():
    raw = ordered(
        (V3_TEXT, 0.9, 50, 50, 500, 500, 0),
        (V3_IMAGE, 0.9, 100, 100, 200, 200, 1),
        (V3_CHART, 0.9, 110, 110, 190, 190, 2),
        (V3_TABLE, 0.9, 300, 300, 400, 400, 3),
        (V3_IMAGE, 0.9, 310, 310, 390, 390, 4),
    )
    # the table inside the text goes, not the images and chart; a table keeps the image in it
    assert kept(raw) == [
        (V3_TEXT, 50, 50, 500, 500),
        (V3_IMAGE, 100, 100, 200, 200),
        (V3_CHART, 110, 110, 190, 190),
        (V3_IMAGE, 310, 310, 390, 390),
    ]


def test_ordered_boxes_none():
    assert kept(ordered()) == []
    assert kept(ordered((V3_TEXT, 0.2, 10, 10, 100, 100, 0))) == []


def test_ordered_boxes_as_paddlex():
    """Random boxes, against what PaddleX's own post-processing of PP-DocLayoutV3 keeps of them
    (LayoutAnalysisProcess of PaddleX 3.4.3 with layout_nms, boxes alone)."""
    fixture = json.loads((Path(__file__).parent / "fixtures" / "ordered_boxes.json").read_text())
    assert len(fixture["cases"]) == 60
    for case in fixture["cases"]:
        raw = np.asarray(case["boxes"], dtype=np.float32).reshape(-1, 7)
        result = postprocess.filter_ordered_boxes(
            raw, case["width"], case["height"], fixture["threshold"], fixture["labels"]
        )
        assert [[int(row[0]), *map(int, row[2:6])] for row in result] == case["kept"]
