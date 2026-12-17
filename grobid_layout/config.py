"""Settings of the service.

Every setting is read from the environment variable GROBID_LAYOUT_<NAME>, which the command
line sets from its options: the worker processes of the server are started afresh and only
inherit the environment.

The settings that size the service are 0 by default, for "according to the machine": see
Tuning.resolve(), and the README for what was measured.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from . import hardware

ENV_PREFIX = "GROBID_LAYOUT_"

DEFAULT_MODEL = "PP-DocLayout-L"


def _setting(default: Any, help: str) -> Any:
    return field(default=default, metadata={"help": help})


@dataclass
class Settings:
    # -- model
    model: str = _setting(DEFAULT_MODEL, "PaddleX name of the layout model")
    model_dir: str = _setting(
        "",
        "directory with inference.onnx and inference.yml; when empty, the model comes from "
        "model_repo, or from the cache `grobid-layout export` writes to",
    )
    model_repo: str = _setting("", "Hugging Face repository of the exported model")
    model_revision: str = _setting("", "revision of model_repo")
    device: str = _setting(
        hardware.AUTO,
        '"auto", "cpu", "cuda" (every NVIDIA GPU), "cuda:0,2" (these GPUs only) or "coreml"',
    )
    providers: str = _setting(
        "", "ONNX Runtime providers to use instead of those of the device, separated by commas"
    )
    dpi: int = _setting(72, "resolution the pages are rendered at; 72 is what the model was evaluated with")
    threshold: float = _setting(0.0, "detection score threshold, 0 keeps the default of the model")

    # -- sizing, 0 for "according to the machine"
    cpu_cores: int = _setting(
        0,
        "physical cores the service sizes itself for, when they are not those it can see: a "
        "machine shared with other programs, a container whose limit is not its share",
    )
    inference_workers: int = _setting(
        0, "inferences running at the same time; with several GPUs, shared out between them"
    )
    intra_op_threads: int = _setting(0, "ONNX Runtime threads of each inference")
    max_batch_size: int = _setting(0, "pages per inference, taken from all the documents in flight")
    max_batch_wait_ms: float = _setting(
        -1.0,
        "how long an inference waits for more pages when it has less than a batch, in "
        'milliseconds; negative for "according to the machine"',
    )
    render_workers: int = _setting(0, "pdftoppm processes running at the same time")
    preprocess_workers: int = _setting(0, "threads decoding and resizing the page images")
    max_inflight_docs: int = _setting(0, "documents processed at the same time; the others wait")
    page_queue_size: int = _setting(0, "prepared pages waiting for an inference")

    # -- limits
    max_queued_docs: int = _setting(1000, "documents waiting for their turn before the service answers 503")
    queue_timeout_s: float = _setting(
        600.0, "longest wait of a document for its turn, in seconds, before a 503"
    )
    render_chunk_pages: int = _setting(16, "pages rendered by one pdftoppm call")
    render_fallback_s: float = _setting(
        30.0,
        "seconds poppler is given to render a page before PDFium, faster on dense drawings, does "
        "it instead; 0 for never",
    )
    render_timeout_s: float = _setting(600.0, "time given to the rendering of one page, in seconds")
    max_skipped_pages: int = _setting(
        10,
        "pages of a document that may be left out for taking longer than render_timeout_s; one "
        "more and the document is refused (504). 0 refuses it at the first one",
    )
    max_upload_mb: int = _setting(0, "largest request body, in MiB, 0 for no limit")
    max_pages: int = _setting(0, "most pages of a document, 0 for no limit")
    max_batch_files: int = _setting(64, "most files of a /batch request")

    # -- server
    host: str = _setting("0.0.0.0", "address to listen on")
    port: int = _setting(8080, "port to listen on")
    processes: int = _setting(1, "server processes, each with its own model and queues")
    log_level: str = _setting("info", "log level")
    tmp_dir: str = _setting(
        "", "where uploads and page images are written; the system temporary directory when empty"
    )

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        environ = os.environ if environ is None else environ
        values = {}
        for setting in fields(cls):
            raw = environ.get(ENV_PREFIX + setting.name.upper())
            if raw is None or raw == "":
                continue
            kind = type(setting.default)
            try:
                values[setting.name] = kind(raw)
            except ValueError as e:
                raise ValueError(
                    f"{ENV_PREFIX}{setting.name.upper()}={raw!r} is not a valid {kind.__name__}"
                ) from e
        settings = cls(**values)
        settings.validate()
        return settings

    def to_env(self) -> dict[str, str]:
        """The settings that differ from the defaults, as environment variables."""
        defaults = asdict(Settings())
        return {
            ENV_PREFIX + name.upper(): str(value)
            for name, value in asdict(self).items()
            if value != defaults[name]
        }

    def validate(self) -> None:
        for name in (
            "cpu_cores",
            "inference_workers",
            "intra_op_threads",
            "max_batch_size",
            "render_workers",
            "preprocess_workers",
            "max_inflight_docs",
            "page_queue_size",
            "max_pages",
            "max_skipped_pages",
            "max_upload_mb",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be 0 or more, got {getattr(self, name)}")
        for name in (
            "dpi",
            "render_chunk_pages",
            "max_batch_files",
            "processes",
            "port",
            "max_queued_docs",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        for name in ("queue_timeout_s", "render_timeout_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.threshold < 0 or self.threshold >= 1:
            raise ValueError(f"threshold must be in [0, 1), got {self.threshold}")

    def raw_providers(self) -> list[str] | None:
        providers = [p.strip() for p in self.providers.split(",") if p.strip()]
        return providers or None


@dataclass(frozen=True)
class Tuning:
    """The sizing in force, once the zeros of the settings are replaced."""

    inference_workers: int
    intra_op_threads: int
    max_batch_size: int
    max_batch_wait_ms: float
    render_workers: int
    preprocess_workers: int
    max_inflight_docs: int
    page_queue_size: int

    @classmethod
    def resolve(cls, settings: Settings, device: str, cpus: int, cores: int, gpus: int = 1) -> Tuning:
        """
        device: where the model runs. cpus: logical CPUs of this process. cores: its physical
        cores. Both are divided between the server processes. gpus: the GPUs the model runs
        on, each with its own session.

        On a CPU the model is the bottleneck, about a second of one core per page, and what
        it gets from more threads is far from what it gets from more inferences (8 cores: 2.9
        pages/s as one inference of 8 threads, 6.1 as 8 inferences of one): as many
        single-thread inferences as cores, one page each. Rendering and decoding take a
        twentieth of that and share the other thread of the cores.
        On a GPU the pages of all the documents in flight are batched. Measured on a T4, the
        GPU gives its 25 pages/s from a batch of 1 to a batch of 32 and with 1 to 4 inferences
        at once, so the batches are kept moderate, for the latency and the memory (4 batches of
        32 at once do not fit in 16 GB); every CPU is on rendering and decoding the pages.
        With several GPUs each gets its 2 inferences, fed from the same queue of pages.
        """
        cpus = max(1, cpus // settings.processes)
        cores = max(1, cores // settings.processes)
        on_gpu = device not in (hardware.CPU,)
        if on_gpu:
            workers, threads, batch, wait = 2 * max(1, gpus), min(2, cores), 8, 2.0
            render = preprocess = cpus
        else:
            workers, threads, batch, wait = cores, 1, 1, 0.0
            render = preprocess = max(2, cpus // 4)
        workers = settings.inference_workers or workers
        batch = settings.max_batch_size or batch
        return cls(
            inference_workers=workers,
            intra_op_threads=settings.intra_op_threads or threads,
            max_batch_size=batch,
            max_batch_wait_ms=settings.max_batch_wait_ms if settings.max_batch_wait_ms >= 0 else wait,
            render_workers=settings.render_workers or render,
            preprocess_workers=settings.preprocess_workers or preprocess,
            # enough documents in flight to keep every inference and every renderer busy
            max_inflight_docs=settings.max_inflight_docs or max(8, 2 * workers * batch, 2 * render),
            page_queue_size=settings.page_queue_size or max(32, 4 * workers * batch),
        )
