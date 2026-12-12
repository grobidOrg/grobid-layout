"""Port of GROBID's LayoutRegionGrouperTest.java."""

import json
from pathlib import Path

from grobid_layout import grouping

FIXTURES = Path(__file__).parent / "fixtures"


def region(page, label, x, y, w, h):
    return {"page": page, "type": label, "x": x, "y": y, "width": w, "height": h, "score": 0.9}


def describe(area):
    return f"{area['type']}@{area['page']}:{area['x']},{area['y']},{area['width']},{area['height']}"


def areas_of(*regions):
    return [describe(area) for area in grouping.to_typed_areas(regions)]


def test_panels_sharing_a_caption_become_one_figure():
    assert areas_of(
        region(1, "image", 50, 100, 200, 150),
        region(1, "chart", 300, 100, 200, 150),
        region(1, "figure_title", 50, 260, 450, 30),
    ) == ["figure@1:50,100,450,190"]


def test_figure_without_caption_is_kept_on_its_own():
    assert areas_of(
        region(1, "image", 50, 100, 200, 150),
        # too far: more than MAX_CAPTION_DISTANCE below the image
        region(1, "figure_title", 50, 700, 450, 30),
        # on another page
        region(2, "figure_title", 50, 260, 450, 30),
    ) == ["figure@1:50,100,200,150"]


def test_small_and_contained_boxes_are_dropped():
    assert areas_of(
        region(1, "image", 50, 100, 200, 150),
        # inside the image
        region(1, "chart", 60, 110, 100, 100),
        # below MIN_BOX_AREA
        region(1, "image", 400, 400, 20, 20),
    ) == ["figure@1:50,100,200,150"]


def test_tables_group_with_table_captions_only_and_paratext_is_kept():
    assert areas_of(
        region(1, "header", 50, 20, 400, 15),
        region(1, "figure_title", 50, 100, 450, 20),
        region(1, "table", 50, 130, 450, 200),
        region(1, "table_title", 50, 340, 450, 20),
        region(1, "text", 50, 400, 450, 200),
        region(1, "number", 300, 760, 20, 12),
    ) == ["paratext@1:50,20,400,15", "table@1:50,130,450,230", "paratext@1:300,760,20,12"]


def test_panel_titles_do_not_take_the_caption_away():
    """Two titled chart panels above the figure caption (IRLbot, ACM TWEB, page 26)."""
    assert areas_of(
        region(26, "chart", 150, 114, 312, 156),
        region(26, "chart", 319, 117, 145, 141),
        # panel titles, mostly inside the first chart
        region(26, "chart_title", 206, 263, 46, 10),
        region(26, "chart_title", 369, 263, 36, 9),
        # the caption: "Fig. 6. Download rates during the experiment."
        region(26, "chart_title", 216, 279, 177, 8),
    ) == ["figure@26:150,114,314,173"]


def test_captions_inside_boxes_are_used_when_the_page_has_no_other():
    assert areas_of(
        region(1, "image", 50, 100, 300, 200),
        region(1, "image", 50, 320, 300, 100),
        region(1, "figure_title", 60, 280, 200, 15),
    ) == ["figure@1:50,100,300,320"]


def test_paratext_on_the_same_line_is_joined():
    """ "8:2 • H.-T. Lee et al.": page number and header boxed apart, the bullet in neither."""
    assert areas_of(
        region(2, "number", 126, 94, 13, 7),
        region(2, "header", 180, 93, 57, 8),
        region(2, "text", 124, 116, 361, 500),
        region(2, "footer", 124, 686, 271, 7),
    ) == ["paratext@2:126,93,111,8", "paratext@2:124,686,271,7"]


def test_paratext_is_not_joined_across_other_regions():
    assert areas_of(
        region(1, "number", 20, 300, 10, 8),
        region(1, "text", 50, 290, 400, 30),
        region(1, "number", 480, 300, 10, 8),
    ) == ["paratext@1:20,300,10,8", "paratext@1:480,300,10,8"]


def test_no_region_no_area():
    assert grouping.to_typed_areas([]) == []


def test_coordinates_are_truncated_to_whole_points():
    assert areas_of(region(1, "image", 50.9, 100.9, 200.9, 150.9)) == ["figure@1:50,100,200,150"]


def covered_by(inner, areas):
    return any(
        area["type"] == inner["type"]
        and area["page"] == inner["page"]
        and area["x"] <= inner["x"]
        and area["y"] <= inner["y"]
        and area["x"] + area["width"] >= inner["x"] + inner["width"]
        and area["y"] + area["height"] >= inner["y"] + inner["height"]
        for area in areas
    )


def test_same_areas_as_the_evaluated_pipeline():
    """The areas the grobid-alignment caption merging produced from these detector outputs
    ("grouping" strategy), i.e. the typed areas of the PLOS and bioRxiv benchmark runs: the same
    figure and table areas, and paratext areas covering the pipeline ones (joined when on the
    same line)."""
    for doc in ("pone.0027841", "055541v1"):
        regions = json.loads((FIXTURES / f"{doc}.regions.json").read_text())
        expected = json.loads((FIXTURES / f"{doc}.areas.json").read_text())
        actual = grouping.to_typed_areas(regions)
        for area in expected:
            if area["type"] == grouping.PARATEXT:
                assert covered_by(area, actual), f"{doc} {describe(area)}"
        assert [describe(a) for a in actual if a["type"] != grouping.PARATEXT] == [
            describe(a) for a in expected if a["type"] != grouping.PARATEXT
        ], doc


def test_filter_and_aggregate_renames_and_keeps_the_input():
    regions = [
        region(1, "image", 0, 0, 10, 10),
        region(1, "formula", 0, 20, 10, 10),
        region(1, "header", 0, 40, 10, 10),
        region(1, "text", 0, 60, 10, 10),
    ]
    assert [r["type"] for r in grouping.filter_and_aggregate(regions, grouping.FILTERS["display"])] == [
        "figure",
        "equation",
    ]
    assert [r["type"] for r in grouping.filter_and_aggregate(regions, grouping.FILTERS["paratext"])] == [
        "headnote"
    ]
    assert len(grouping.filter_and_aggregate(regions, grouping.FILTERS["grobid"])) == 3
    assert regions[0]["type"] == "image"


PLUS_LABELS = ("image", "chart", "table", "figure_title", "text", "header", "footer", "number")


def test_a_model_with_one_caption_label_shares_its_captions_between_figures_and_tables():
    """PP-DocLayout_plus-L names every caption figure_title: the caption of a table is the one
    that lies nearest to a table."""
    regions = [
        region(1, "image", 50, 100, 200, 150),
        region(1, "figure_title", 50, 255, 200, 20),
        region(1, "table", 50, 400, 300, 200),
        region(1, "figure_title", 50, 375, 300, 20),
    ]
    with_labels = [describe(a) for a in grouping.to_typed_areas(regions, PLUS_LABELS)]
    assert with_labels == ["figure@1:50,100,200,175", "table@1:50,375,300,225"]
    # without the labels of the model, a figure_title is the caption of a figure only: the
    # table is left without its caption
    without = [describe(a) for a in grouping.to_typed_areas(regions)]
    assert without == ["figure@1:50,100,200,175", "table@1:50,400,300,200"]


def test_a_model_with_table_captions_keeps_its_own():
    regions = [
        region(1, "table", 50, 400, 300, 200),
        region(1, "figure_title", 50, 375, 300, 20),
    ]
    labels = (*PLUS_LABELS, "table_title")
    assert [describe(a) for a in grouping.to_typed_areas(regions, labels)] == ["table@1:50,400,300,200"]
