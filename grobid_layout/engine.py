"""From PDF files to layout regions, for many documents at once.

    admission -> render (pdftoppm, a range of pages at a time) -> decode and resize
              -> page queue -> inference, on batches of pages -> regions of each document

What keeps this going under load:

- The unit of work of the model is the page, not the document: an inference takes its pages
  from the queue, whichever documents they belong to. A GPU gets full batches as soon as a few
  documents are in flight.
- One ONNX Runtime session, with one copy of the weights, runs several inferences at once.
  ONNX Runtime, OpenCV and pdftoppm all work outside the Python interpreter lock.
- With several GPUs, each has its session and its inferences, and all take their pages from
  the same queue: a GPU that is free takes the next pages, whatever the others are doing.
- Every stage is bounded: documents in flight, pdftoppm processes, pages waiting for the
  model. A stage that is full holds back the one before it, up to the documents waiting for
  their turn, so the memory used does not depend on the load.
- A document waits for its turn rather than being refused: clients such as the GROBID client
  give up on a document whose layout request fails. Only when too many are waiting already, or
  the wait is too long, is it rejected (Overloaded, a 503 for the client).
"""

from __future__ import annotations

import asyncio
import collections
import logging
import math
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import grouping, hardware, metrics, model_store, render
from .config import Settings, Tuning
from .model import LayoutModel, PreparedPage

logger = logging.getLogger(__name__)

# Ranges of pages of one document being rendered, decoded or queued at the same time: a long
# document gets ahead of the model without taking every renderer from the others
DOCUMENT_PARALLELISM = 2


class Overloaded(Exception):
    """Too many documents are waiting, or this one waited too long."""

    def __init__(self, message: str, retry_after: int):
        super().__init__(message)
        self.retry_after = retry_after


class TooManyPages(Exception):
    """The document has more pages than the service takes."""


class NotReady(Exception):
    """The engine is not started."""


@dataclass
class Document:
    """The layout of a document."""

    num_pages: int
    #: detector regions {page, x, y, width, height, type, score}, in points, page by page
    regions: list[dict[str, Any]]
    #: seconds from the admission of the document to its last page
    seconds: float = 0.0
    #: seconds the document waited for its turn
    waited: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)
    #: the labels of the model, which tell how its captions are named
    labels: tuple[str, ...] | None = None
    #: what the model answered for each page, before any box is dropped: see raw_regions()
    raw_boxes: list[np.ndarray] = field(default_factory=list)
    #: pages left out because they took too long to draw: they have no region
    skipped_pages: list[int] = field(default_factory=list)

    def typed_areas(self) -> list[dict[str, Any]]:
        """The GROBID typed areas: one figure or table per caption, and the paratext."""
        return grouping.to_typed_areas(self.regions, self.labels)

    def elements(self, filter_mode: str | None = None, scores: bool = False) -> list[dict[str, Any]]:
        """The detector regions in whole points, as the Paddle pipeline wrote them; with a
        filter mode, only its labels, renamed (see grouping.FILTERS)."""
        elements = []
        for region in self.regions:
            element = {
                "page": region["page"],
                "x": int(region["x"]),
                "y": int(region["y"]),
                "width": int(region["width"]),
                "height": int(region["height"]),
                "type": region["type"],
            }
            if scores:
                element["score"] = round(region["score"], 4)
            elements.append(element)
        if filter_mode:
            elements = grouping.filter_and_aggregate(elements, grouping.FILTERS[filter_mode])
        return elements


class _PageJob:
    __slots__ = ("page", "future", "queued_at")

    def __init__(self, page: PreparedPage, future: asyncio.Future, queued_at: float):
        self.page = page
        self.future = future
        self.queued_at = queued_at


class LayoutEngine:
    def __init__(self, settings: Settings | None = None, model: Any = None):
        """model: a loaded model to use instead of the one of the settings (tests)."""
        self.settings = settings or Settings.from_env()
        self.model = model
        self.tuning: Tuning | None = None
        self.started = False
        self._cpus = (0, 0)
        self._devices: list[str] = []
        self._queue: asyncio.Queue[_PageJob] | None = None
        self._render_slots: asyncio.Semaphore | None = None
        self._infer_pool: ThreadPoolExecutor | None = None
        self._cpu_pool: ThreadPoolExecutor | None = None
        self._workers: list[asyncio.Task] = []
        self._waiters: collections.deque[asyncio.Future] = collections.deque()
        self._waiting = 0
        self._in_flight = 0
        self._idle = 0
        self._spread = True
        #: version of poppler, and seconds the service took to start, model included
        self.poppler: str | None = None
        self.start_seconds: float | None = None
        # what went through since the start, for activity()
        self._counts = {"documents": 0, "documents_failed": 0, "pages_skipped": 0}
        self._device_pages: list[int] = []
        self._count_lock = threading.Lock()

    # -- life cycle

    async def start(self) -> None:
        if self.started:
            return
        settings = self.settings
        loop = asyncio.get_running_loop()
        begin = time.perf_counter()
        poppler = self.poppler = render.check_poppler()
        cpus, cores = hardware.available_cpus(), hardware.physical_cores()
        if settings.cpu_cores:
            # told how many cores are its own: two threads a core at most for the rest
            cores = settings.cpu_cores
            cpus = max(cores, min(cpus, 2 * cores))
        self._cpus = (cpus, cores)
        if self.model is None:
            self.model, self.tuning = await loop.run_in_executor(None, self._load_model, cpus, cores)
        else:
            self.tuning = Tuning.resolve(settings, self.model.device, cpus, cores, _replicas(self.model))
        tuning = self.tuning
        replicas = _replicas(self.model)
        self._devices = list(getattr(self.model, "device_names", None) or [self.model.device])
        self._device_pages = [0] * len(self._devices)
        if tuning.inference_workers < replicas:
            logger.warning(
                "%d inference(s) at a time for %d GPUs: %s will not be used. Leave inference_workers "
                "at 0, or give it at least one per GPU",
                tuning.inference_workers,
                replicas,
                ", ".join(self._devices[tuning.inference_workers :]),
            )
        # on a CPU, pages are spread over the idle inferences rather than batched into one
        self._spread = self.model.device == hardware.CPU

        self._queue = asyncio.Queue(maxsize=tuning.page_queue_size)
        self._render_slots = asyncio.Semaphore(tuning.render_workers)
        self._infer_pool = ThreadPoolExecutor(tuning.inference_workers, thread_name_prefix="layout-infer")
        self._cpu_pool = ThreadPoolExecutor(tuning.preprocess_workers, thread_name_prefix="layout-page")
        self._workers = [
            # one after the other over the sessions: every GPU has an inference before any has two
            asyncio.create_task(self._inference_loop(i % replicas), name=f"layout-inference-{i}")
            for i in range(tuning.inference_workers)
        ]
        self.started = True
        self.start_seconds = time.perf_counter() - begin
        logger.info(
            "Layout engine ready: %s on %s, %d CPU(s) (%d core(s)), %s, %s",
            self.model.config.name,
            ", ".join(self._devices),
            cpus,
            cores,
            ", ".join(f"{k}={v:g}" for k, v in asdict(tuning).items()),
            poppler,
        )

    def _load_model(self, cpus: int, cores: int) -> tuple[LayoutModel, Tuning]:
        import onnxruntime as ort  # noqa: PLC0415

        settings = self.settings
        directory = model_store.resolve(settings)
        device, _ = hardware.select_providers(
            settings.device,
            ort.get_available_providers(),
            hardware.nvidia_gpu_visible(),
            settings.raw_providers(),
        )
        gpus = 1
        if device == hardware.CUDA:
            gpus = len(hardware.cuda_devices(settings.device, hardware.nvidia_gpu_count())[0])
        while True:
            tuning = Tuning.resolve(settings, device, cpus, cores, gpus)
            model = LayoutModel(
                directory,
                device=settings.device if device != hardware.CPU else hardware.CPU,
                raw_providers=settings.raw_providers() if device != hardware.CPU else None,
                intra_op_threads=tuning.intra_op_threads,
                threshold=settings.threshold,
                dpi=settings.dpi,
                cache_dir=str(model_store.cache_dir() / "coreml"),
            )
            if model.device == device:
                break
            # "auto" found a GPU that ONNX Runtime could not use: size the service for the CPU
            device, gpus = model.device, 1
        if model.replicas != gpus:
            # some of the GPUs counted could not be used: the sizing is for those that can
            tuning = Tuning.resolve(settings, device, cpus, cores, model.replicas)
        begin = time.perf_counter()
        sizes = sorted({1, tuning.max_batch_size} | ({tuning.max_batch_size // 2} - {0}))
        model.warm_up(sizes)
        logger.info("Model warmed up on batches of %s in %.1f s", sizes, time.perf_counter() - begin)
        return model, tuning

    async def stop(self) -> None:
        if not self.started:
            return
        self.started = False
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []
        while not self._queue.empty():
            job = self._queue.get_nowait()
            if not job.future.done():
                job.future.cancel()
        self._infer_pool.shutdown(wait=False, cancel_futures=True)
        self._cpu_pool.shutdown(wait=False, cancel_futures=True)

    def info(self) -> dict[str, Any]:
        return {
            "model": self.model.config.name if self.model else self.settings.model,
            "device": self.model.device if self.model else None,
            "devices": list(self._devices),
            "providers": list(self.model.providers) if self.model else [],
            "dpi": self.settings.dpi,
            "cpus": self._cpus[0],
            "physical_cores": self._cpus[1],
            "tuning": asdict(self.tuning) if self.tuning else {},
            "in_flight": self._in_flight,
            "waiting": self._waiting,
            "queued_pages": self._queue.qsize() if self._queue else 0,
        }

    def activity(self) -> dict[str, Any]:
        """What the service is doing now, and what it has done since it started."""
        with self._count_lock:
            pages = list(self._device_pages)
        return {
            "documents_in_flight": self._in_flight,
            "documents_waiting": self._waiting,
            "pages_queued": self._queue.qsize() if self._queue else 0,
            **self._counts,
            "pages": sum(pages),
            "pages_by_device": dict(zip(self._devices, pages)),
        }

    # -- documents

    async def process(self, pdf: Path) -> Document:
        """The layout of a PDF file.

        Raises Overloaded when the service cannot take the document now, TooManyPages,
        render.RenderError when the PDF cannot be rendered (render.RenderTimeout when that is
        for lack of time), and model.ModelError when the model fails.
        """
        if not self.started:
            raise NotReady("The layout engine is not started")
        arrived = time.perf_counter()
        try:
            await self._admit()
            admitted = time.perf_counter()
            metrics.STAGE_SECONDS.labels("admission").observe(admitted - arrived)
            metrics.IN_FLIGHT.inc()
            try:
                document = await self._process(Path(pdf))
            finally:
                self._release()
                metrics.IN_FLIGHT.dec()
        except Exception:  # not the requests that were dropped: asyncio.CancelledError
            self._counts["documents_failed"] += 1
            raise
        self._counts["documents"] += 1
        self._counts["pages_skipped"] += len(document.skipped_pages)
        document.waited = admitted - arrived
        document.seconds = time.perf_counter() - admitted
        metrics.STAGE_SECONDS.labels("document").observe(document.seconds)
        return document

    async def _admit(self) -> None:
        """Take one of the max_inflight_docs places, waiting for it in arrival order."""
        settings = self.settings
        if self._in_flight < self.tuning.max_inflight_docs and not self._waiting:
            self._in_flight += 1
            return
        if self._waiting >= settings.max_queued_docs:
            raise Overloaded(
                f"{self._waiting} documents are already waiting for the {self.tuning.max_inflight_docs} "
                "being processed",
                retry_after=self._retry_after(),
            )
        # A plain future per waiting document, rather than a semaphore: the place is handed
        # over by _release() itself, so one given at the very moment the document gives up
        # (time out, request dropped) can be seen and passed on instead of being lost.
        turn = asyncio.get_running_loop().create_future()
        self._waiters.append(turn)
        self._waiting += 1
        metrics.WAITING.inc()
        try:
            await asyncio.wait_for(turn, settings.queue_timeout_s)
        except TimeoutError:
            if turn.done() and not turn.cancelled():
                self._release()
            raise Overloaded(
                f"The document waited {settings.queue_timeout_s:g} s for its turn",
                retry_after=self._retry_after(),
            ) from None
        except asyncio.CancelledError:
            if turn.done() and not turn.cancelled():
                self._release()
            raise
        finally:
            turn.cancel()
            self._waiting -= 1
            metrics.WAITING.dec()

    def _release(self) -> None:
        """Give the place of a finished document to the next one waiting, if any."""
        while self._waiters:
            turn = self._waiters.popleft()
            if not turn.done():
                turn.set_result(None)
                return
        self._in_flight -= 1

    def _retry_after(self) -> int:
        return max(1, min(120, math.ceil(self._waiting / max(1, self.tuning.max_inflight_docs))))

    async def _process(self, pdf: Path) -> Document:
        settings = self.settings
        loop = asyncio.get_running_loop()
        pages = await render.page_count(pdf, settings.render_timeout_s)
        if settings.max_pages and pages > settings.max_pages:
            raise TooManyPages(
                f"The document has {pages} pages, the service takes {settings.max_pages} at most"
            )
        futures: list[asyncio.Future | None] = [None] * pages
        work_dir = Path(tempfile.mkdtemp(prefix="layout-", dir=settings.tmp_dir or None))
        slots = asyncio.Semaphore(DOCUMENT_PARALLELISM)
        timings = {"render": 0.0}
        skipped: list[int] = []

        def skip(page: int) -> bool:
            if len(skipped) >= settings.max_skipped_pages:
                return False
            logger.warning("Page %d not rendered within %g s: left out", page, settings.render_timeout_s)
            skipped.append(page)
            return True

        async def render_range(first: int, last: int) -> None:
            async with slots:
                directory = work_dir / str(first)
                directory.mkdir()
                async with self._render_slots:
                    begin = time.perf_counter()
                    files = await render.render_pages(
                        pdf,
                        first,
                        last,
                        settings.dpi,
                        directory,
                        settings.render_timeout_s,
                        settings.render_fallback_s,
                        skip,
                    )
                    elapsed = time.perf_counter() - begin
                timings["render"] += elapsed
                metrics.STAGE_SECONDS.labels("render").observe(elapsed)
                for number, file in files.items():
                    page = await loop.run_in_executor(self._cpu_pool, self._prepare, file)
                    future = loop.create_future()
                    futures[number - 1] = future
                    await self._queue.put(_PageJob(page, future, time.perf_counter()))
                    metrics.QUEUED_PAGES.inc()

        tasks = [
            asyncio.create_task(render_range(first, last))
            for first, last in render.chunks(pages, settings.render_chunk_pages)
        ]
        try:
            await _gather_or_cancel(tasks)
            if len(skipped) == pages:
                raise render.RenderTimeout(
                    f"pdftoppm rendered none of the {pages} page(s), "
                    f"given {settings.render_timeout_s:g} s for each"
                )
            await asyncio.gather(*(future for future in futures if future is not None))
            nothing = np.zeros((0, 6), dtype=np.float32)
            results = [(nothing, nothing) if future is None else future.result() for future in futures]
        finally:
            for task in tasks:
                task.cancel()
            for future in futures:
                if future is not None and not future.done():
                    future.cancel()
            # the cancelled tasks are done with the directory before it goes
            await asyncio.gather(*tasks, return_exceptions=True)
            await loop.run_in_executor(None, shutil.rmtree, work_dir, True)

        regions: list[dict[str, Any]] = []
        for number, (kept, _) in enumerate(results, 1):
            regions.extend(self.model.regions(kept, number))
        return Document(
            num_pages=pages,
            regions=regions,
            timings=timings,
            labels=tuple(self.model.config.labels),
            raw_boxes=[raw for _, raw in results],
            skipped_pages=sorted(skipped),
        )

    def raw_regions(self, document: Document) -> list[dict[str, Any]]:
        """Everything the model answered for a document, page by page and in its order: no
        score threshold, no removal of duplicates, nothing merged. That is 100 or 300 regions
        a page, most of them with a low score."""
        return [
            {
                "page": region["page"],
                **{key: round(region[key], 2) for key in ("x", "y", "width", "height")},
                "type": region["type"],
                "score": round(region["score"], 4),
            }
            for number, boxes in enumerate(document.raw_boxes, 1)
            for region in self.model.regions(boxes, number)
        ]

    def _prepare(self, file: Path) -> PreparedPage:
        page = self.model.prepare(render.read_page(file))
        file.unlink(missing_ok=True)
        return page

    # -- inference

    async def _inference_loop(self, replica: int = 0) -> None:
        """Take pages from the queue and run them on one session of the model, for ever."""
        loop = asyncio.get_running_loop()
        queue = self._queue
        wait = self.tuning.max_batch_wait_ms / 1000.0
        while True:
            self._idle += 1
            try:
                jobs = [await queue.get()]
            finally:
                self._idle -= 1
            limit = self._batch_limit()
            deadline = loop.time() + wait
            while True:
                while len(jobs) < limit and not queue.empty():
                    jobs.append(queue.get_nowait())
                remaining = deadline - loop.time()
                if len(jobs) >= limit or remaining <= 0:
                    break
                await asyncio.sleep(min(remaining, 0.001))
            metrics.QUEUED_PAGES.dec(len(jobs))
            # the pages of the requests that were dropped meanwhile are not worth an inference
            jobs = [job for job in jobs if not job.future.done()]
            if not jobs:
                continue
            taken = time.perf_counter()
            for job in jobs:
                metrics.STAGE_SECONDS.labels("queue").observe(taken - job.queued_at)
            try:
                results = await loop.run_in_executor(
                    self._infer_pool, self._infer, [j.page for j in jobs], replica
                )
            except asyncio.CancelledError:
                for job in jobs:
                    if not job.future.done():
                        job.future.cancel()
                raise
            except Exception as e:
                logger.exception("Inference failed on a batch of %d page(s)", len(jobs))
                for job in jobs:
                    if not job.future.done():
                        job.future.set_exception(e)
            else:
                for job, boxes in zip(jobs, results):
                    if not job.future.done():
                        job.future.set_result(boxes)

    def _batch_limit(self) -> int:
        """Pages the inference that just took one may take in all.

        On a GPU, a full batch. On a CPU an inference uses one core whatever its batch, so the
        pages waiting are shared with the inferences that have nothing to do.
        """
        limit = self.tuning.max_batch_size
        if self._spread and limit > 1:
            limit = min(limit, max(1, math.ceil((self._queue.qsize() + 1) / (self._idle + 1))))
        return limit

    def _infer(self, pages: list[PreparedPage], replica: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
        """The kept boxes of each page, and all those of the model."""
        begin = time.perf_counter()
        boxes = [
            (self.model.keep(raw, page), raw) for raw, page in zip(self.model.run(pages, replica), pages)
        ]
        metrics.STAGE_SECONDS.labels("inference").observe(time.perf_counter() - begin)
        metrics.BATCHES.inc()
        metrics.BATCH_SIZE.observe(len(pages))
        metrics.PAGES.inc(len(pages))
        metrics.DEVICE_PAGES.labels(self._devices[replica]).inc(len(pages))
        with self._count_lock:
            self._device_pages[replica] += len(pages)
        return boxes


def _replicas(model: Any) -> int:
    """Sessions of the model the inferences are shared out between."""
    return max(1, int(getattr(model, "replicas", 1)))


async def _gather_or_cancel(tasks: list[asyncio.Task]) -> None:
    """Wait for the tasks; at the first failure, cancel the others and raise it."""
    if not tasks:
        return
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    for task in pending:
        task.cancel()
    for task in done:
        task.result()
