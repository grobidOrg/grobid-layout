"""The HTTP service: a PDF in, the areas of its layout out.

POST /process answers with what GROBID takes as `typedAreas`, under "elements": it is the
"layout server" of grobid-client-python (--typed_area_server http://host:8080/process).
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import logging
import os
import platform
import tempfile
import time
from contextlib import asynccontextmanager
from enum import StrEnum
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__, hardware, metrics, model_store
from .config import Settings
from .engine import Document, LayoutEngine, NotReady, Overloaded, TooManyPages
from .hardware import DeviceError
from .model import ModelError
from .render import RenderError, RenderTimeout

logger = logging.getLogger(__name__)

#: the page of the service, where PDFs are dropped and their areas shown on the pages
WEB_DIR = Path(__file__).with_name("web")

_COPY_CHUNK = 1 << 20
# A PDF starts with "%PDF-", possibly after a few bytes of something else
_PDF_MAGIC_WINDOW = 1024


class FilterMode(StrEnum):
    """Detector labels kept when the captions are not merged."""

    display = "display"
    paratext = "paratext"
    grobid = "grobid"


class _WebFiles(StaticFiles):
    """The files of the page. A browser asks whether its copy is still the one before it uses
    it: after an upgrade of the service nobody runs the page of the version before."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response


class MaxBodySize:
    """Refuse the requests whose body is larger than the limit: at once when they announce it
    (Content-Length), otherwise as soon as they have sent that much. Without it the whole
    upload would be written to disk before anything looks at its size."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or ())
        try:
            announced = int(headers.get(b"content-length", b"0"))
        except ValueError:
            announced = 0
        if announced > self.max_bytes:
            return await self._refuse(scope, receive, send)

        received = 0

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body") or b"")
                if received > self.max_bytes:
                    # an HTTPException: FastAPI lets it through while it reads the upload
                    raise HTTPException(413, self._detail(), headers={"Connection": "close"})
            return message

        await self.app(scope, counting_receive, send)

    def _detail(self) -> str:
        return f"The request is larger than {self.max_bytes // (1 << 20)} MiB"

    async def _refuse(self, scope, receive, send):
        response = JSONResponse({"detail": self._detail()}, status_code=413, headers={"Connection": "close"})
        await response(scope, receive, send)


def create_app(
    settings: Settings | None = None, engine: LayoutEngine | None = None, wait_for_model: bool = False
) -> FastAPI:
    """The application. engine: one to use instead of that of the settings (tests, and the
    deployments that start it themselves); it is started and stopped with the application
    unless it is started already.

    wait_for_model: load the model before the application takes its first request, for the
    platforms that send requests as soon as it is up (Modal). Otherwise the model loads in the
    background: /health answers at once, /ready says when the service can be used, and a
    document sent before that waits for the model."""
    settings = settings or (engine.settings if engine else Settings.from_env())
    _configure_logging(settings.log_level)
    engine = engine or LayoutEngine(settings)
    started_at = time.time()
    gpu_watch = hardware.GpuWatch()
    versions = _versions()
    # until the engine has started and says what it sized itself for
    machine_cpus = (hardware.available_cpus(), hardware.physical_cores())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = not engine.started
        if owned:
            # the server answers /health while the model loads, and /ready says when it has
            app.state.startup = asyncio.create_task(_start(engine))
            if wait_for_model:
                await app.state.startup
        try:
            yield
        finally:
            if owned:
                app.state.startup.cancel()
                await asyncio.gather(app.state.startup, return_exceptions=True)
                await engine.stop()

    app = FastAPI(
        title="GROBID layout detection",
        description=(
            "Upload a PDF and get the areas of its layout: the figures and tables with their "
            "captions and the running headers, footers and page numbers, as the `typedAreas` "
            "GROBID takes, or the raw regions of the detector."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.settings = settings
    app.state.startup = None
    if settings.max_upload_mb:
        app.add_middleware(MaxBodySize, max_bytes=settings.max_upload_mb << 20)

    @app.get("/health", summary="Liveness, and what the service runs on", tags=["Status"])
    async def health():
        """200 as long as the server process is alive, with the state of the service:
        `status` is `ok` once the model is loaded, `loading` before, `failed` when it could not
        be, with the `error`. Then the model and those that could be run instead, the GPUs and
        the CPUs, the sizing and the limits in force, and what went through since the start.

        With several server processes, the answer is that of the process that took the request."""
        error = _startup_error(app)
        status = "ok" if engine.started else "failed" if error else "loading"
        answer: dict[str, Any] = {"status": status, "ready": engine.started}
        if error:
            answer["error"] = str(error)
        answer["version"] = __version__
        answer["uptime_seconds"] = round(time.time() - started_at, 2)
        # nvidia-smi and the model directory are read aside: the server goes on meanwhile
        gpus, models = await asyncio.gather(
            asyncio.to_thread(gpu_watch.gpus), asyncio.to_thread(model_store.available_models, settings)
        )
        answer.update(_status(engine, settings, gpus, models, versions, machine_cpus))
        return answer

    @app.get("/ready", summary="Readiness", tags=["Status"])
    async def ready():
        """200 once the model is loaded, with what the service runs on; 503 before."""
        _check_ready(app)
        return {"ready": True, "version": __version__, **engine.info()}

    @app.get("/metrics", summary="Prometheus metrics", tags=["Status"])
    async def prometheus():
        body, content_type = metrics.exposition()
        return Response(body, media_type=content_type)

    @app.post("/process", summary="Layout areas of a PDF", tags=["Layout"])
    async def process(
        request: Request,
        file: UploadFile = File(..., description="The PDF document"),
        merge_captions: bool = Query(
            True,
            description=(
                "true: GROBID typed areas, one `figure` or `table` per caption with the boxes "
                "around it, and the `paratext`. false: the regions of the detector, with its labels."
            ),
        ),
        filter: FilterMode | None = Query(
            None,
            description=(
                "With merge_captions=false, keep only the regions of a category, renamed: "
                "`display` (figure, table, equation), `paratext` (headnote, footer), `grobid` (both)."
            ),
        ),
        scores: bool = Query(False, description="With merge_captions=false, add the detection scores."),
        raw: bool = Query(
            False,
            description=(
                "Add everything the model answered, under `regions`, before any filtering or "
                "merging: 100 or 300 regions a page, with the labels of the model and the scores. "
                "`elements` does not change."
            ),
        ),
    ):
        """The answer holds the areas under `elements`: `{page, x, y, width, height, type}`,
        pages from 1, coordinates in points from the upper-left corner of the page."""
        await _wait_until_ready(app)
        outcome = await _guard(request, _process_upload(app, file, merge_captions, filter, scores, raw))
        if isinstance(outcome, HTTPException):
            raise outcome
        # thousands of regions: written as JSON aside, for the service to go on meanwhile
        return await asyncio.to_thread(JSONResponse, outcome) if raw else outcome

    @app.post("/batch", summary="Layout areas of several PDFs", tags=["Layout"])
    async def batch(
        request: Request,
        files: list[UploadFile] = File(..., description="The PDF documents"),
        merge_captions: bool = Query(True),
        filter: FilterMode | None = Query(None),
        scores: bool = Query(False),
        raw: bool = Query(False),
    ):
        """One request for several documents, processed together. `results` holds the answers
        of /process for those that went through, `errors` the others."""
        await _wait_until_ready(app)
        if len(files) > settings.max_batch_files:
            raise HTTPException(
                413, f"{len(files)} files, the service takes {settings.max_batch_files} at most"
            )
        begin = time.perf_counter()

        async def all_files():
            return await asyncio.gather(
                *(_process_upload(app, upload, merge_captions, filter, scores, raw) for upload in files)
            )

        outcomes = await _guard(request, all_files())
        results = [o for o in outcomes if not isinstance(o, HTTPException)]
        errors = [
            {"filename": upload.filename, "status": o.status_code, "error": o.detail}
            for upload, o in zip(files, outcomes)
            if isinstance(o, HTTPException)
        ]
        answer = {
            "results": results,
            "errors": errors,
            "summary": {
                "total_files": len(files),
                "successful": len(results),
                "failed": len(errors),
                "wall_time_seconds": round(time.perf_counter() - begin, 3),
            },
        }
        return await asyncio.to_thread(JSONResponse, answer) if raw else answer

    if (WEB_DIR / "index.html").is_file():

        @app.get("/", include_in_schema=False)
        async def home():
            # relative: the service may be behind a proxy that gives it a prefix
            return RedirectResponse("ui/")

        app.mount("/ui", _WebFiles(directory=WEB_DIR, html=True), name="ui")
    else:
        logger.warning("No page at /ui: %s is missing from this installation", WEB_DIR)
    return app


def _configure_logging(level: str) -> None:
    """Send the logs of the service to the standard error, unless the program that runs the
    application has set logging up already: a server process started by uvicorn has not."""
    package = logging.getLogger("grobid_layout")
    if package.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    package.addHandler(handler)
    numeric = getattr(logging, level.upper(), logging.INFO)
    package.setLevel(numeric if isinstance(numeric, int) else logging.INFO)


async def _start(engine: LayoutEngine) -> None:
    try:
        await engine.start()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("The layout engine could not start")
        raise


def _versions() -> dict[str, str | None]:
    """What the service is made of. The name of the ONNX Runtime package tells its build:
    onnxruntime for the CPU (and Core ML), onnxruntime-gpu for CUDA."""
    versions: dict[str, str | None] = {"python": platform.python_version(), "onnxruntime": None}
    for package in ("onnxruntime-gpu", "onnxruntime"):
        try:
            versions["onnxruntime"] = f"{package} {importlib.metadata.version(package)}"
            break
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        versions["pdfium"] = f"pypdfium2 {importlib.metadata.version('pypdfium2')}"
    except importlib.metadata.PackageNotFoundError:
        versions["pdfium"] = None
    return versions


def _status(
    engine: LayoutEngine,
    settings: Settings,
    gpus: list[dict[str, Any]],
    models: list[str],
    versions: dict[str, str | None],
    machine_cpus: tuple[int, int],
) -> dict[str, Any]:
    """The part of /health that describes the service: see the README."""
    info = engine.info()
    model = engine.model if engine.started else None
    loaded = info["model"] if model is not None else None
    on_cuda = info["device"] == hardware.CUDA
    return {
        "model": {
            "name": info["model"],
            "loaded": model is not None,
            "threshold": getattr(model, "threshold", None),
            "labels": len(getattr(model.config, "labels", ())) if model is not None else None,
            "directory": str(model.model_dir) if getattr(model, "model_dir", None) else None,
            "load_seconds": round(engine.start_seconds, 2) if engine.start_seconds is not None else None,
            # one model runs at a time: these are the names --model takes on this machine
            "available": sorted(set(models) | ({loaded} if loaded else set())),
        },
        "hardware": {
            "device": info["device"],
            "devices": info["devices"],
            "gpus_in_use": len(info["devices"]) if on_cuda else 0,
            "gpus_visible": max(len(gpus), hardware.nvidia_gpu_count()),
            "gpus": gpus,
            "cpus": info["cpus"] or machine_cpus[0],
            "physical_cores": info["physical_cores"] or machine_cpus[1],
        },
        "runtime": {
            **versions,
            "providers": info["providers"],
            "poppler": engine.poppler,
            "processes": settings.processes,
            "pid": os.getpid(),
        },
        "sizing": info["tuning"],
        "limits": {
            "dpi": settings.dpi,
            "max_upload_mb": settings.max_upload_mb,
            "max_pages": settings.max_pages,
            "max_batch_files": settings.max_batch_files,
            "max_queued_docs": settings.max_queued_docs,
            "queue_timeout_s": settings.queue_timeout_s,
            "render_fallback_s": settings.render_fallback_s,
            "render_timeout_s": settings.render_timeout_s,
            "max_skipped_pages": settings.max_skipped_pages,
        },
        "activity": engine.activity(),
    }


def _startup_error(app: FastAPI) -> BaseException | None:
    """What stopped the service from starting, if it could not."""
    startup = app.state.startup
    if startup is not None and startup.done() and not startup.cancelled():
        return startup.exception()
    return None


def _check_ready(app: FastAPI) -> None:
    engine: LayoutEngine = app.state.engine
    if engine.started:
        return
    error = _startup_error(app)
    if error:
        kind = "configuration" if isinstance(error, (ModelError, DeviceError, ValueError)) else "start"
        raise HTTPException(503, f"The service could not start ({kind}): {error}")
    raise HTTPException(503, "The model is not loaded yet", headers={"Retry-After": "5"})


async def _wait_until_ready(app: FastAPI) -> None:
    """For a document that arrives while the model loads: wait for the model, as a document
    waits for its turn. A 503 would be the end of it for clients such as the GROBID client,
    which do not ask a layout server twice. A service that could not start answers 503."""
    startup = app.state.startup
    if not app.state.engine.started and startup is not None and not startup.done():
        try:
            # shielded: a request that goes away does not stop the service from starting
            await asyncio.wait_for(asyncio.shield(startup), app.state.settings.queue_timeout_s)
        except Exception:  # a start that failed or is too long is told below
            pass
    _check_ready(app)


async def _guard(request: Request, work) -> Any:
    """Run the work of a request, and drop it when the client goes away: under load, clients
    that gave up would otherwise keep the service busy for nobody."""
    task = asyncio.ensure_future(work)
    watcher = asyncio.ensure_future(_disconnected(request))
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            metrics.DOCUMENTS.labels("cancelled").inc()
            raise HTTPException(499, "The client closed the request")
        return task.result()
    finally:
        watcher.cancel()
        if not task.done():
            task.cancel()


async def _disconnected(request: Request) -> None:
    # the body was read before the handler: the next message is the end of the connection
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


async def _process_upload(
    app: FastAPI,
    upload: UploadFile,
    merge_captions: bool,
    filter_mode: FilterMode | None,
    scores: bool,
    raw: bool,
) -> dict[str, Any] | HTTPException:
    """The answer for one uploaded file, or the error to answer with."""
    engine: LayoutEngine = app.state.engine
    settings: Settings = app.state.settings
    name = upload.filename or "document.pdf"
    path = None
    try:
        path = await _save(upload, settings.tmp_dir or None)
        document = await engine.process(path)
    except HTTPException as e:
        metrics.DOCUMENTS.labels("invalid").inc()
        return e
    except Overloaded as e:
        metrics.DOCUMENTS.labels("rejected").inc()
        return HTTPException(503, str(e), headers={"Retry-After": str(e.retry_after)})
    except TooManyPages as e:
        metrics.DOCUMENTS.labels("too_large").inc()
        return HTTPException(413, str(e))
    except RenderTimeout as e:
        metrics.DOCUMENTS.labels("timeout").inc()
        return HTTPException(504, f"{name}: {e}")
    except RenderError as e:
        metrics.DOCUMENTS.labels("invalid").inc()
        return HTTPException(422, f"{name}: {e}")
    except NotReady as e:
        return HTTPException(503, str(e), headers={"Retry-After": "5"})
    except asyncio.CancelledError:
        raise
    except Exception as e:
        metrics.DOCUMENTS.labels("error").inc()
        logger.exception("Layout detection failed on %s", name)
        return HTTPException(500, f"{name}: {e}")
    finally:
        if path is not None:
            _unlink(path)
    metrics.DOCUMENTS.labels("ok").inc()
    answer = _answer(name, document, engine, merge_captions, filter_mode, scores)
    if raw:
        answer["regions"] = await asyncio.to_thread(engine.raw_regions, document)
    return answer


def _answer(
    name: str,
    document: Document,
    engine: LayoutEngine,
    merge_captions: bool,
    filter_mode: FilterMode | None,
    scores: bool,
) -> dict[str, Any]:
    if merge_captions:
        elements = document.typed_areas()
    else:
        elements = document.elements(filter_mode.value if filter_mode else None, scores)
    seconds = document.seconds
    return {
        "filename": name,
        "num_pages": document.num_pages,
        "skipped_pages": document.skipped_pages,
        "num_elements": len(elements),
        "processing_time_seconds": round(seconds, 3),
        "queue_time_seconds": round(document.waited, 3),
        "throughput_pages_per_second": round(document.num_pages / seconds, 2) if seconds > 0 else None,
        "model": engine.model.config.name,
        "device": engine.model.device,
        "elements": elements,
    }


async def _save(upload: UploadFile, directory: str | None) -> Path:
    """Write the upload to a file poppler can read, checking that it looks like a PDF."""
    head = await upload.read(_PDF_MAGIC_WINDOW)
    if b"%PDF-" not in head:
        raise HTTPException(400, f"{upload.filename or 'The file'} is not a PDF")
    handle, name = tempfile.mkstemp(prefix="layout-", suffix=".pdf", dir=directory)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(head)
            while chunk := await upload.read(_COPY_CHUNK):
                await asyncio.to_thread(out.write, chunk)
    except BaseException:
        _unlink(Path(name))
        raise
    return Path(name)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass
