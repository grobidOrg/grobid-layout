"""From the boxes of a PP-DocLayout detector to GROBID typed areas.

One figure or table area per caption, plus the page headers, footers and numbers as paratext.
A port of GROBID's LayoutRegionGrouper.java, itself the "grouping" strategy of the caption
merging of the grobid-alignment pipeline (lm-inference local/caption_merging.py) with two more
rules (panel titles, paratext on the same line).

The detector fires on each panel of a composite figure, so a six-panel figure comes as six
boxes. Every figure (table) box is assigned to its nearest figure (table) caption on the same
page, and the boxes sharing a caption are merged with it into one area. A box with no caption
within MAX_CAPTION_DISTANCE stays an area on its own, so uncaptioned artwork is kept. Before
that, boxes smaller than MIN_BOX_AREA and boxes contained in a larger box of the same kind are
dropped.

A region and an area are dicts {page, x, y, width, height, type}: page from 1, coordinates in
points from the upper-left corner of the page.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# Minimum box area in square points (MINIMUM_VECTOR_BOX_AREA of GROBID's vector graphic boxes)
MIN_BOX_AREA = 3000
# Farthest a caption can be from a box, edge to edge in points, to take it in its area
MAX_CAPTION_DISTANCE = 400.0
# Share of a caption's area inside a figure box above which it is the title of a panel
PANEL_TITLE_INSIDE_RATIO = 0.5

FIGURE_LABELS = frozenset({"figure", "image", "chart"})
FIGURE_CAPTION_LABELS = frozenset({"figure_title", "chart_title"})
TABLE_LABELS = frozenset({"table"})
TABLE_CAPTION_LABELS = frozenset({"table_title"})
PARATEXT_LABELS = frozenset({"header", "header_image", "footer", "number"})

FIGURE = "figure"
TABLE = "table"
PARATEXT = "paratext"

# Raw labels kept and renamed by the `filter` modes of the service (no caption grouping)
FIGURE_TYPE_AGGREGATION = {
    "figure": ["figure", "image", "chart", "figure_text", "chart_text"],
    "table": ["table", "table_text"],
    "equation": ["equation", "formula", "equation_text", "display_formula"],
}
PARATEXT_TYPE_AGGREGATION = {"headnote": ["header"], "footer": ["footer"]}
FILTERS = {
    "display": FIGURE_TYPE_AGGREGATION,
    "paratext": PARATEXT_TYPE_AGGREGATION,
    "grobid": {**FIGURE_TYPE_AGGREGATION, **PARATEXT_TYPE_AGGREGATION},
}


@dataclass(frozen=True, eq=False)
class _Box:
    """A box in whole points, the precision of the area files the pipeline produced."""

    page: int
    x1: float
    y1: float
    x2: float
    y2: float

    @staticmethod
    def of(region: dict[str, Any]) -> _Box:
        # truncated like the pipeline did when it wrote the detector output
        x = float(int(region["x"]))
        y = float(int(region["y"]))
        return _Box(int(region["page"]), x, y, x + int(region["width"]), y + int(region["height"]))

    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def contains(self, inner: _Box) -> bool:
        return self.x1 <= inner.x1 and self.y1 <= inner.y1 and self.x2 >= inner.x2 and self.y2 >= inner.y2

    def overlap(self, other: _Box) -> float:
        """Area shared with another box, 0 when they do not overlap."""
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        return w * h if w > 0 and h > 0 else 0.0

    def same_line(self, other: _Box) -> bool:
        return self.page == other.page and min(self.y2, other.y2) > max(self.y1, other.y1)

    def gap(self, other: _Box) -> float:
        """Edge-to-edge distance, 0 when the boxes touch or overlap."""
        dx = max(0.0, other.x1 - self.x2, self.x1 - other.x2)
        dy = max(0.0, other.y1 - self.y2, self.y1 - other.y2)
        return (dx * dx + dy * dy) ** 0.5

    def to_area(self, area_type: str) -> dict[str, Any]:
        return {
            "page": self.page,
            "x": int(self.x1),
            "y": int(self.y1),
            "width": int(self.x2 - self.x1),
            "height": int(self.y2 - self.y1),
            "type": area_type,
        }


def to_typed_areas(
    regions: Iterable[dict[str, Any]], labels: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    """The GROBID typed areas (figure, table, paratext) of the detector regions of a document.

    labels: the labels of the model, when known. A model without a label for the captions of
    tables (PP-DocLayoutV3 and PP-DocLayout_plus-L have `figure_title` for every caption) gets
    its captions shared between figures and tables by what lies nearest to each.
    """
    shared_captions = labels is not None and not TABLE_CAPTION_LABELS.intersection(labels)
    figures: list[_Box] = []
    figure_captions: list[_Box] = []
    tables: list[_Box] = []
    table_captions: list[_Box] = []
    paratexts: list[_Box] = []
    others: list[_Box] = []
    for region in regions:
        label = (region.get("type") or "").lower()
        box = _Box.of(region)
        if label in PARATEXT_LABELS:
            paratexts.append(box)
            continue
        others.append(box)
        if label in FIGURE_LABELS:
            figures.append(box)
        elif label in FIGURE_CAPTION_LABELS:
            figure_captions.append(box)
        elif label in TABLE_LABELS:
            tables.append(box)
        elif label in TABLE_CAPTION_LABELS:
            table_captions.append(box)

    areas: list[dict[str, Any]] = []
    kept_figures = _prefilter(figures)
    kept_tables = _prefilter(tables)
    if shared_captions:
        figure_captions, table_captions = _share_captions(figure_captions, kept_figures, kept_tables)
    for box in _group(kept_figures, _without_panel_titles(kept_figures, figure_captions)):
        areas.append(box.to_area(FIGURE))
    for box in _group(kept_tables, table_captions):
        areas.append(box.to_area(TABLE))
    for box in _join_lines(paratexts, others):
        areas.append(box.to_area(PARATEXT))
    # stable: areas at the same height keep the figure, table, paratext order
    areas.sort(key=lambda a: (a["page"], a["y"]))
    return areas


def filter_and_aggregate(
    regions: Iterable[dict[str, Any]], type_aggregation: dict[str, list[str]]
) -> list[dict[str, Any]]:
    """Keep the regions whose label is in the aggregation, renamed to its group."""
    groups = {label: group for group, labels in type_aggregation.items() for label in labels}
    return [{**region, "type": groups[region["type"]]} for region in regions if region["type"] in groups]


def _share_captions(
    captions: list[_Box], figures: list[_Box], tables: list[_Box]
) -> tuple[list[_Box], list[_Box]]:
    """The captions of a model that does not tell those of tables from those of figures, as
    (captions of figures, captions of tables): a caption goes with the tables when the box
    nearest to it on its page is a table, with the figures otherwise."""
    of_figures: list[_Box] = []
    of_tables: list[_Box] = []
    for caption in captions:
        to_figure = min((caption.gap(b) for b in figures if b.page == caption.page), default=None)
        to_table = min((caption.gap(b) for b in tables if b.page == caption.page), default=None)
        if to_table is not None and (to_figure is None or to_table < to_figure):
            of_tables.append(caption)
        else:
            of_figures.append(caption)
    return of_figures, of_tables


def _without_panel_titles(figures: list[_Box], captions: list[_Box]) -> list[_Box]:
    """The captions to group the figure boxes with: on each page, the captions mostly inside a
    figure box are titles of panels and are left out, unless the page has no other caption.
    Their text stays in the area of the panel that holds them."""
    panel_titles = [_is_panel_title(caption, figures) for caption in captions]
    pages_with_outside = {c.page for c, inside in zip(captions, panel_titles) if not inside}
    return [c for c, inside in zip(captions, panel_titles) if not inside or c.page not in pages_with_outside]


def _is_panel_title(caption: _Box, figures: list[_Box]) -> bool:
    area = caption.area()
    if area <= 0:
        return False
    return any(
        figure.page == caption.page and figure.overlap(caption) >= PANEL_TITLE_INSIDE_RATIO * area
        for figure in figures
    )


def _join_lines(paratexts: list[_Box], others: list[_Box]) -> list[_Box]:
    """Join the paratext boxes that share a line when no other detected box lies between them.
    The detector often boxes a running header and its page number separately, leaving out what
    separates them (a bullet, a bar), which would otherwise reach the fulltext model."""
    boxes = list(paratexts)
    joined = True
    while joined:
        joined = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if not a.same_line(b):
                    continue
                between = _Box(a.page, min(a.x2, b.x2), max(a.y1, b.y1), max(a.x1, b.x1), min(a.y2, b.y2))
                if between.x2 > between.x1 and any(
                    o.page == between.page and between.overlap(o) > 0 for o in others
                ):
                    continue
                boxes[i] = _union([a, b])
                del boxes[j]
                joined = True
                break
            if joined:
                break
    return boxes


def _group(boxes: list[_Box], captions: list[_Box]) -> list[_Box]:
    """One box per caption holding all the boxes nearest to it, then the boxes with no caption."""
    groups: dict[int, list[_Box]] = {}
    orphans: list[_Box] = []
    for box in boxes:
        best = -1
        best_distance = 0.0
        for i, caption in enumerate(captions):
            if caption.page != box.page:
                continue
            distance = box.gap(caption)
            if best < 0 or distance < best_distance:
                best, best_distance = i, distance
        if best >= 0 and best_distance <= MAX_CAPTION_DISTANCE:
            groups.setdefault(best, []).append(box)
        else:
            orphans.append(box)
    merged = [_union([*groups[i], captions[i]]) for i in sorted(groups)]
    merged.extend(orphans)
    return merged


def _prefilter(boxes: list[_Box]) -> list[_Box]:
    kept = [box for box in boxes if box.area() >= MIN_BOX_AREA]
    return [
        box
        for box in kept
        if not any(
            other is not box and other.page == box.page and other.area() > box.area() and other.contains(box)
            for other in kept
        )
    ]


def _union(boxes: list[_Box]) -> _Box:
    return _Box(
        boxes[0].page,
        min(b.x1 for b in boxes),
        min(b.y1 for b in boxes),
        max(b.x2 for b in boxes),
        max(b.y2 for b in boxes),
    )
