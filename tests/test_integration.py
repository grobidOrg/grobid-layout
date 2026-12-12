"""The real model through the engine. Runs when the model is on this machine: in the cache of
the service (`grobid-layout export`) or in the directory GROBID_LAYOUT_MODEL_DIR names."""

import asyncio
import os

import numpy as np
import pytest

from grobid_layout import model_store
from grobid_layout.config import Settings
from grobid_layout.engine import LayoutEngine

from .conftest import make_pdf, needs_poppler

pytestmark = [pytest.mark.integration, needs_poppler]


@pytest.fixture(scope="module")
def model_dir():
    pytest.importorskip("onnxruntime")
    settings = Settings(model_dir=os.environ.get("GROBID_LAYOUT_MODEL_DIR", ""))
    directory = model_store.local_directory(settings)
    if directory is None:
        pytest.skip("no layout model on this machine")
    return directory


def test_a_pdf_through_the_model(tmp_path, model_dir):
    pdf = make_pdf(tmp_path / "blank.pdf", [595, 595, 842])
    settings = Settings(model_dir=str(model_dir), device="cpu", inference_workers=2, tmp_dir=str(tmp_path))

    async def scenario():
        engine = LayoutEngine(settings)
        await engine.start()
        try:
            document = await engine.process(pdf)
            # a page with something on it, straight to the model: a dark block on white
            image = np.full((842, 595, 3), 255, dtype=np.uint8)
            image[200:500, 100:500] = 40
            boxes = engine.model.detect([engine.model.prepare(image)])[0]
            return document, boxes, engine.info()
        finally:
            await engine.stop()

    document, boxes, info = asyncio.run(scenario())
    assert document.num_pages == 3
    assert document.typed_areas() == []
    assert info["model"] == "PP-DocLayout-L"
    assert boxes.shape[1] == 6
    for _class_id, score, x1, y1, x2, y2 in boxes.tolist():
        assert 0.5 < score <= 1
        assert 0 <= x1 < x2 <= 595 and 0 <= y1 < y2 <= 842


@pytest.mark.parametrize(
    "name", ["PP-DocLayout-S", "PP-DocLayout-M", "PP-DocLayout-L", "PP-DocLayoutV3", "PP-DocLayout_plus-L"]
)
def test_every_model_of_a_directory_of_models(name):
    """With GROBID_LAYOUT_MODEL_DIR naming a directory that holds the models, one per
    subdirectory: each takes a batch of pages, also those whose graph takes one page at a time."""
    pytest.importorskip("onnxruntime")
    from grobid_layout.model import LayoutModel  # noqa: PLC0415

    settings = Settings(model_dir=os.environ.get("GROBID_LAYOUT_MODEL_DIR", ""), model=name)
    try:
        directory = model_store.local_directory(settings)
    except Exception:
        directory = None
    if directory is None or directory.name != name:
        pytest.skip(f"no {name} on this machine")
    model = LayoutModel(directory, device="cpu", intra_op_threads=2)
    assert model.config.name == name
    image = np.full((842, 595, 3), 255, dtype=np.uint8)
    image[200:500, 100:500] = 40
    pages = [
        model.prepare(image),
        model.prepare(np.full((842, 595, 3), 255, dtype=np.uint8)),
        model.prepare(image),
    ]
    together = model.detect(pages)
    alone = [model.detect([page])[0] for page in pages]
    assert len(together) == 3
    for a, b in zip(together, alone):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, atol=0.05)
