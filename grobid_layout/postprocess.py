"""Post-processing of the raw boxes of a PP-DocLayout detector on one page.

For PP-DocLayout-S, -M, -L and PP-DocLayout_plus-L, what PaddleX's DetPostProcess does with
layout_nms on (PaddleX 3.4): score threshold, layout NMS, removal of "image" boxes covering
most of the page, clipping to the page. Same steps and same float32 arithmetic as GROBID's
LayoutBoxFilter.java, so that the boxes are the ones of the evaluated pipeline.

For PP-DocLayoutV3, whose boxes come with a reading order, what PaddleX's LayoutAnalysisProcess
does: the same steps on coordinates rounded to whole pixels, then the boxes in reading order
and the removal of overlapping ones (filter_ordered_boxes).

A box is a row [class id, score, x1, y1, x2, y2], in pixels of the page image, followed for
PP-DocLayoutV3 by its rank in the reading order.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# NMS IoU threshold between boxes of the same class
IOU_SAME = 0.6
# NMS IoU threshold between boxes of different classes
IOU_DIFFERENT = 0.98

_EMPTY = np.zeros((0, 6), dtype=np.float32)


def filter_boxes(
    boxes: np.ndarray, width: int, height: int, threshold: float, image_class: int
) -> np.ndarray:
    """The kept boxes of one page, highest score first, clipped to the page.

    boxes: raw boxes [n, 6]. width, height: size of the page image in pixels.
    threshold: boxes scoring above it are kept. image_class: class id of the "image" label,
    -1 if the model has none.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 6)
    kept = boxes[(boxes[:, 1] > np.float32(threshold)) & (boxes[:, 0] > -1)]
    kept = kept[nms(kept)]
    kept = drop_page_sized_images(kept, width, height, image_class)
    return clip(kept, width, height)


def nms(boxes: np.ndarray) -> list[int]:
    """Indices of the boxes kept by the layout NMS, highest score first.

    A box is dropped when it overlaps an already kept one above the IoU threshold of their
    class pair. Equal scores go later box first (a stable argsort, reversed).
    """
    if len(boxes) == 0:
        return []
    order = np.argsort(boxes[:, 1], kind="stable")[::-1]
    selected: list[int] = []
    while len(order) > 0:
        current = order[0]
        selected.append(int(current))
        rest = order[1:]
        if len(rest) == 0:
            break
        thresholds = np.where(boxes[rest, 0] == boxes[current, 0], IOU_SAME, IOU_DIFFERENT)
        order = rest[iou(boxes[current, 2:6], boxes[rest, 2:6]) < thresholds]
    return selected


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """IoU of one box [x1, y1, x2, y2] with each row of others, +1 pixel convention, float32."""
    box = np.asarray(box, dtype=np.float32)
    others = np.asarray(others, dtype=np.float32).reshape(-1, 4)
    one = np.float32(1)
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    intersection = np.maximum(np.float32(0), x2 - x1 + one) * np.maximum(np.float32(0), y2 - y1 + one)
    area = (box[2] - box[0] + one) * (box[3] - box[1] + one)
    areas = (others[:, 2] - others[:, 0] + one) * (others[:, 3] - others[:, 1] + one)
    return intersection / (area + areas - intersection)


def drop_page_sized_images(boxes: np.ndarray, width: int, height: int, image_class: int) -> np.ndarray:
    """Drop the "image" boxes covering more than 93% of a portrait page (82% of a landscape
    one), unless that would leave nothing. Only applied when there is more than one box."""
    if len(boxes) <= 1:
        return boxes
    max_area = np.float32((0.82 if width > height else 0.93) * (float(width) * float(height)))
    x1 = np.maximum(np.float32(0), boxes[:, 2])
    y1 = np.maximum(np.float32(0), boxes[:, 3])
    x2 = np.minimum(np.float32(width), boxes[:, 4])
    y2 = np.minimum(np.float32(height), boxes[:, 5])
    keep = (boxes[:, 0] != image_class) | ((x2 - x1) * (y2 - y1) <= max_area)
    return boxes[keep] if keep.any() else boxes


def clip(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip the boxes to the page, dropping those left empty."""
    if len(boxes) == 0:
        return _EMPTY
    clipped = boxes.copy()
    clipped[:, 2] = np.maximum(np.float32(0), boxes[:, 2])
    clipped[:, 3] = np.maximum(np.float32(0), boxes[:, 3])
    clipped[:, 4] = np.minimum(np.float32(width), boxes[:, 4])
    clipped[:, 5] = np.minimum(np.float32(height), boxes[:, 5])
    return clipped[(clipped[:, 4] > clipped[:, 2]) & (clipped[:, 5] > clipped[:, 3])]


# -- PP-DocLayoutV3

# Share of the smaller of two boxes inside the other above which one of them is dropped
OVERLAP_DROP = 0.7
# The same for an inline formula, which is the one dropped
OVERLAP_DROP_INLINE_FORMULA = 0.5
# Boxes narrower or lower than this, in pixels, are dropped
MIN_BOX_SIDE = 6
INLINE_FORMULA = "inline_formula"
# The block of the references is dropped: each reference has its own box (reference_content)
REFERENCE = "reference"
# Labels of the boxes kept when they overlap a box of another label, see drop_overlapping()
VISUAL_LABELS = frozenset({"image", "table", "seal", "chart"})


def filter_ordered_boxes(
    boxes: np.ndarray, width: int, height: int, threshold: float, labels: Sequence[str]
) -> np.ndarray:
    """The kept boxes [n, 6] of one page of PP-DocLayoutV3, in reading order, clipped to the
    page.

    boxes: raw boxes [n, 7], the last column being the rank in the reading order. labels: the
    labels of the model, by class id. The other arguments are those of filter_boxes().

    PaddleX also draws a polygon in the mask of each box and, when two boxes overlap, keeps
    both if their polygons overlap less than their boxes. That step is left out: on a page
    rendered from a PDF the polygons are the boxes (see the README for what was measured).
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 7).copy()
    boxes[:, 2:6] = np.round(boxes[:, 2:6])
    kept = boxes[(boxes[:, 1] > np.float32(threshold)) & (boxes[:, 0] > -1)]
    kept = kept[nms(kept)]
    image_class = labels.index("image") if "image" in labels else -1
    kept = drop_page_sized_images(kept, width, height, image_class)
    kept = kept[np.argsort(kept[:, 6], kind="stable")]
    kept = clip(kept, width, height)[:, :6]
    return kept[drop_overlapping(kept, labels)]


def drop_overlapping(boxes: np.ndarray, labels: Sequence[str]) -> list[int]:
    """Indices of the boxes PaddleX's filter_boxes keeps: no block of references, no box under
    MIN_BOX_SIDE pixels, and of two boxes one of which is mostly inside the other, the larger.

    An image, table, seal or chart and a box of another label are both kept, except a table
    and a box that is none of those four: there the larger one is kept.
    """
    names = [labels[int(class_id)] for class_id in boxes[:, 0]]
    candidates = [i for i, name in enumerate(names) if name != REFERENCE]
    coordinates = boxes[:, 2:6].astype(np.float64)
    areas = np.abs((coordinates[:, 2] - coordinates[:, 0]) * (coordinates[:, 3] - coordinates[:, 1]))
    dropped: set[int] = set()
    for position, i in enumerate(candidates):
        x1, y1, x2, y2 = coordinates[i]
        if x2 - x1 < MIN_BOX_SIDE or y2 - y1 < MIN_BOX_SIDE:
            dropped.add(i)
        for j in candidates[position + 1 :]:
            if i in dropped or j in dropped:
                continue
            overlap = _overlap_of_smaller(coordinates[i], coordinates[j], areas[i], areas[j])
            if INLINE_FORMULA in (names[i], names[j]) and overlap > OVERLAP_DROP_INLINE_FORMULA:
                dropped.update(k for k in (i, j) if names[k] == INLINE_FORMULA)
                continue
            if overlap > OVERLAP_DROP:
                pair = {names[i], names[j]}
                if pair & VISUAL_LABELS and len(pair) > 1 and ("table" not in pair or pair <= VISUAL_LABELS):
                    continue
                dropped.add(j if areas[i] >= areas[j] else i)
    return [i for i in candidates if i not in dropped]


def _overlap_of_smaller(a: np.ndarray, b: np.ndarray, area_a: float, area_b: float) -> float:
    """Share of the smaller of two boxes [x1, y1, x2, y2] that is inside the other."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min(area_a, area_b)
    return width * height / smaller if smaller else 0.0
