"""The engine under several documents at once, with a model that needs no weights."""

import asyncio
import os

import pytest

from grobid_layout import render
from grobid_layout.config import Settings, Tuning
from grobid_layout.engine import LayoutEngine, Overloaded, TooManyPages

from .conftest import FakeModel, make_pdf, needs_poppler

pytestmark = needs_poppler


def run(coroutine):
    return asyncio.run(coroutine)


async def started(settings, model) -> LayoutEngine:
    engine = LayoutEngine(settings, model=model)
    await engine.start()
    return engine


def widths(document) -> list[int]:
    return [round(region["width"]) for region in document.regions]


def test_pages_come_back_in_order(tmp_path, settings):
    # 11 pages rendered 4 at a time: three pdftoppm calls, two of them at once
    pages = [200 + 10 * i for i in range(11)]
    pdf = make_pdf(tmp_path / "a.pdf", pages)

    async def scenario():
        engine = await started(settings, FakeModel())
        try:
            return await engine.process(pdf)
        finally:
            await engine.stop()

    document = run(scenario())
    assert document.num_pages == 11
    assert [region["page"] for region in document.regions] == list(range(1, 12))
    assert widths(document) == pages
    assert not os.listdir(settings.tmp_dir)


def test_batches_take_their_pages_from_several_documents(tmp_path, settings):
    settings.inference_workers = 1
    settings.max_batch_size = 8
    settings.max_batch_wait_ms = 200
    # a GPU: pages are batched; each document has two pages of a width of its own
    model = FakeModel(device="cuda")
    pdfs = [make_pdf(tmp_path / f"{i}.pdf", [200 + 20 * i] * 2) for i in range(6)]

    async def scenario():
        engine = await started(settings, model)
        try:
            return await asyncio.gather(*(engine.process(pdf) for pdf in pdfs))
        finally:
            await engine.stop()

    documents = run(scenario())
    assert [widths(d) for d in documents] == [[200 + 20 * i] * 2 for i in range(6)]
    assert model.pages == 12
    assert max(len(set(batch)) for batch in model.batches) > 1
    assert max(len(batch) for batch in model.batches) <= 8


def test_several_gpus_share_the_pages(tmp_path, settings):
    settings.max_batch_size = 2
    settings.max_batch_wait_ms = 0
    model = FakeModel(device="cuda", gpus=4, delay=0.05)
    pdfs = [make_pdf(tmp_path / f"{i}.pdf", [200 + 20 * i] * 4) for i in range(8)]

    async def scenario():
        engine = await started(settings, model)
        try:
            documents = await asyncio.gather(*(engine.process(pdf) for pdf in pdfs))
            return documents, engine.info()
        finally:
            await engine.stop()

    documents, info = run(scenario())
    assert [widths(d) for d in documents] == [[200 + 20 * i] * 4 for i in range(8)]
    assert model.pages == 32
    # two inferences per GPU, and every GPU had its share of the batches
    assert info["tuning"]["inference_workers"] == 8
    assert info["devices"] == ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
    assert set(model.batch_replicas) == {0, 1, 2, 3}
    assert min(model.batch_replicas.count(gpu) for gpu in range(4)) >= 2


def test_fewer_inferences_than_gpus_is_said(settings, caplog):
    settings.inference_workers = 2
    model = FakeModel(device="cuda", gpus=4)

    async def scenario():
        engine = await started(settings, model)
        try:
            return engine.info()
        finally:
            await engine.stop()

    with caplog.at_level("WARNING", logger="grobid_layout.engine"):
        info = run(scenario())
    assert info["tuning"]["inference_workers"] == 2
    assert "cuda:2, cuda:3 will not be used" in caplog.text


def test_on_a_cpu_pages_are_spread_over_the_idle_inferences(settings):
    settings.max_batch_size = 4
    settings.inference_workers = 4

    async def scenario():
        engine = await started(settings, FakeModel(device="cpu"))
        try:
            # every inference waits for a page: the first to take one leaves the others theirs
            await asyncio.sleep(0.05)
            idle = engine._idle
            limit_when_idle = engine._batch_limit()
            engine._idle = 0
            for _ in range(7):
                engine._queue.put_nowait(None)
            limit_when_busy = engine._batch_limit()
            while not engine._queue.empty():
                engine._queue.get_nowait()
            engine._idle = idle
            return idle, limit_when_idle, limit_when_busy
        finally:
            await engine.stop()

    idle, limit_when_idle, limit_when_busy = run(scenario())
    assert idle == 4
    assert limit_when_idle == 1
    assert limit_when_busy == 4


def test_a_bad_pdf_fails_alone(tmp_path, settings):
    good = make_pdf(tmp_path / "good.pdf", [200, 210, 220])
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4\nthis is not a PDF\n")

    async def scenario():
        engine = await started(settings, FakeModel())
        try:
            return await asyncio.gather(engine.process(good), engine.process(bad), return_exceptions=True)
        finally:
            await engine.stop()

    document, error = run(scenario())
    assert widths(document) == [200, 210, 220]
    assert isinstance(error, render.RenderError)
    assert not os.listdir(settings.tmp_dir)


def test_too_many_pages(tmp_path, settings):
    settings.max_pages = 3
    pdf = make_pdf(tmp_path / "a.pdf", [200] * 4)

    async def scenario():
        engine = await started(settings, FakeModel())
        try:
            with pytest.raises(TooManyPages):
                await engine.process(pdf)
            return engine.info()
        finally:
            await engine.stop()

    assert run(scenario())["in_flight"] == 0


def test_documents_wait_for_their_turn_then_are_refused(tmp_path, settings):
    settings.max_inflight_docs = 1
    settings.max_queued_docs = 2
    model = FakeModel(delay=0.2)
    pdfs = [make_pdf(tmp_path / f"{i}.pdf", [200 + i]) for i in range(4)]

    async def scenario():
        engine = await started(settings, model)
        try:
            outcomes = await asyncio.gather(*(engine.process(pdf) for pdf in pdfs), return_exceptions=True)
            return outcomes, engine.info()
        finally:
            await engine.stop()

    outcomes, info = run(scenario())
    # one in flight, two waiting, the fourth refused at once
    assert [widths(o) for o in outcomes[:3]] == [[200], [201], [202]]
    assert isinstance(outcomes[3], Overloaded)
    assert outcomes[3].retry_after >= 1
    assert outcomes[1].waited > 0.1
    assert info["in_flight"] == 0 and info["waiting"] == 0


def test_a_document_that_waited_too_long_is_refused_and_loses_no_place(tmp_path, settings):
    settings.max_inflight_docs = 1
    settings.queue_timeout_s = 0.1
    model = FakeModel(delay=0.4)
    pdfs = [make_pdf(tmp_path / f"{i}.pdf", [200 + i]) for i in range(3)]

    async def scenario():
        engine = await started(settings, model)
        try:
            first, second = await asyncio.gather(
                engine.process(pdfs[0]), engine.process(pdfs[1]), return_exceptions=True
            )
            third = await engine.process(pdfs[2])
            return first, second, third, engine.info()
        finally:
            await engine.stop()

    first, second, third, info = run(scenario())
    assert widths(first) == [200]
    assert isinstance(second, Overloaded)
    assert widths(third) == [202]
    assert info["in_flight"] == 0 and info["waiting"] == 0


def test_a_dropped_document_frees_its_place_and_its_pages_are_skipped(tmp_path, settings):
    settings.max_inflight_docs = 1
    settings.inference_workers = 1
    model = FakeModel(delay=0.2)
    long = make_pdf(tmp_path / "long.pdf", [300] * 12)
    short = make_pdf(tmp_path / "short.pdf", [200])

    async def scenario():
        engine = await started(settings, model)
        try:
            dropped = asyncio.create_task(engine.process(long))
            waiting = asyncio.create_task(engine.process(short))
            await asyncio.sleep(0.5)
            dropped.cancel()
            with pytest.raises(asyncio.CancelledError):
                await dropped
            document = await waiting
            return document, engine.info()
        finally:
            await engine.stop()

    document, info = run(scenario())
    assert widths(document) == [200]
    assert info["in_flight"] == 0
    # the pages of the dropped document that were still waiting never reached the model
    assert model.pages < 13
    assert not os.listdir(settings.tmp_dir)


def test_a_model_failure_fails_the_document_not_the_engine(tmp_path, settings):
    model = FakeModel(fail=True)
    pdf = make_pdf(tmp_path / "a.pdf", [200, 210])

    async def scenario():
        engine = await started(settings, model)
        try:
            with pytest.raises(RuntimeError, match="the model broke"):
                await engine.process(pdf)
            model.fail = False
            return await engine.process(pdf), engine.info()
        finally:
            await engine.stop()

    document, info = run(scenario())
    assert widths(document) == [200, 210]
    assert info["in_flight"] == 0


def test_tuning_follows_the_device():
    cpu = Tuning.resolve(Settings(), "cpu", cpus=24, cores=12)
    assert (cpu.inference_workers, cpu.intra_op_threads, cpu.max_batch_wait_ms) == (12, 1, 0.0)
    gpu = Tuning.resolve(Settings(), "cuda", cpus=8, cores=4)
    assert gpu.max_batch_size > 1 and gpu.max_batch_wait_ms > 0
    assert gpu.render_workers == 8
    # each GPU has its inferences, and the queues follow
    four = Tuning.resolve(Settings(), "cuda", cpus=8, cores=4, gpus=4)
    assert four.inference_workers == 4 * gpu.inference_workers
    assert four.page_queue_size == 4 * gpu.page_queue_size
    assert four.max_inflight_docs > gpu.max_inflight_docs
    assert Tuning.resolve(Settings(inference_workers=3), "cuda", 8, 4, gpus=4).inference_workers == 3
    # the server processes share the machine
    assert Tuning.resolve(Settings(processes=3), "cpu", cpus=24, cores=12).inference_workers == 4
    # what is set is kept
    assert Tuning.resolve(Settings(inference_workers=5, max_batch_size=3), "cpu", 24, 12).max_batch_size == 3


def test_settings_from_the_environment():
    settings = Settings.from_env({"GROBID_LAYOUT_MAX_BATCH_SIZE": "32", "GROBID_LAYOUT_DEVICE": "cuda"})
    assert (settings.max_batch_size, settings.device) == (32, "cuda")
    assert settings.to_env() == {"GROBID_LAYOUT_MAX_BATCH_SIZE": "32", "GROBID_LAYOUT_DEVICE": "cuda"}
    with pytest.raises(ValueError, match="GROBID_LAYOUT_DPI"):
        Settings.from_env({"GROBID_LAYOUT_DPI": "high"})
    with pytest.raises(ValueError, match="dpi"):
        Settings.from_env({"GROBID_LAYOUT_DPI": "0"})
