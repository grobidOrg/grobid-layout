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
            return document, boxes, engine.info(), engine.raw_regions(document)
        finally:
            await engine.stop()

    document, boxes, info, raw = asyncio.run(scenario())
    assert document.num_pages == 3
    assert document.typed_areas() == []
    # nothing to keep on blank pages, where the model still answers its 300 boxes a page
    assert [sum(region["page"] == page for region in raw) for page in (1, 2, 3)] == [300] * 3
    assert all(region["score"] <= 0.5 for region in raw)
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


def test_one_session_per_gpu(model_dir, monkeypatch):
    """Several GPUs, played by the CPU: the model opens a session for each, on its own GPU,
    and any of them gives the same boxes."""
    from grobid_layout import hardware  # noqa: PLC0415
    from grobid_layout.model import LayoutModel  # noqa: PLC0415

    asked: list[int] = []
    broken: set[int] = set()

    def providers(device, available, gpu_visible, raw_providers=None, cache_dir=None, gpu=0):
        asked.append(gpu)
        if gpu in broken:
            raise hardware.DeviceError(f"GPU {gpu} does not answer")
        return hardware.CUDA, [hardware.CPU_PROVIDER]

    monkeypatch.setattr(hardware, "select_providers", providers)
    monkeypatch.setattr(hardware, "nvidia_gpu_count", lambda *args: 3)

    model = LayoutModel(model_dir, device="cuda", intra_op_threads=2)
    assert asked == [0, 1, 2]
    assert (model.replicas, model.gpus) == (3, [0, 1, 2])
    assert model.device_names == ["cuda:0", "cuda:1", "cuda:2"]
    assert len({id(session) for session in model.sessions}) == 3
    image = np.full((842, 595, 3), 255, dtype=np.uint8)
    image[200:500, 100:500] = 40
    pages = [model.prepare(image)]
    model.warm_up([1])
    first = model.detect(pages)[0]
    assert len(first)
    for replica in (1, 2):
        np.testing.assert_array_equal(model.detect(pages, replica)[0], first)

    # the GPUs named are those used, in the order given
    asked.clear()
    assert LayoutModel(model_dir, device="cuda:2,0", intra_op_threads=2).gpus == [2, 0]
    assert asked == [2, 0]

    # a GPU that was only counted and does not work is left out; one that was named is an error
    broken.add(1)
    assert LayoutModel(model_dir, device="cuda", intra_op_threads=2).gpus == [0, 2]
    with pytest.raises(hardware.DeviceError, match="GPU 1 does not answer"):
        LayoutModel(model_dir, device="cuda:0,1", intra_op_threads=2)
