"""Prometheus metrics of the service.

With several server processes, set PROMETHEUS_MULTIPROC_DIR to an empty directory before they
start (`grobid-layout serve --processes N` does it): /metrics then adds up the processes,
whichever of them answers.
"""

from __future__ import annotations

import os

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)

_SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)

DOCUMENTS = Counter(
    "grobid_layout_documents_total",
    "Documents, by outcome: ok, rejected (overload), invalid (not a renderable PDF), too_large, "
    "timeout, cancelled, error",
    ["outcome"],
)
PAGES = Counter("grobid_layout_pages_total", "Pages run through the layout model")
DEVICE_PAGES = Counter(
    "grobid_layout_device_pages_total",
    "Pages run through the layout model, by device: cpu, or cuda:0, cuda:1 for each GPU",
    ["device"],
)
BATCHES = Counter("grobid_layout_batches_total", "Inferences run")
BATCH_SIZE = Histogram(
    "grobid_layout_batch_size", "Pages per inference", buckets=(1, 2, 4, 8, 16, 32, 64, 128)
)
STAGE_SECONDS = Histogram(
    "grobid_layout_stage_seconds",
    "Time spent by stage: admission (a document waiting for its turn), render (one pdftoppm "
    "call), queue (a page waiting for an inference), inference (one batch), document (a "
    "document, once admitted)",
    ["stage"],
    buckets=_SECONDS,
)
IN_FLIGHT = Gauge(
    "grobid_layout_documents_in_flight", "Documents being processed", multiprocess_mode="livesum"
)
WAITING = Gauge(
    "grobid_layout_documents_waiting", "Documents waiting for their turn", multiprocess_mode="livesum"
)
QUEUED_PAGES = Gauge(
    "grobid_layout_pages_queued", "Prepared pages waiting for an inference", multiprocess_mode="livesum"
)


def exposition() -> tuple[bytes, str]:
    """The metrics in Prometheus text format, and its content type."""
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
    else:
        registry = REGISTRY
    return generate_latest(registry), CONTENT_TYPE_LATEST
