"""Speed of the model alone on this machine, without PDFs or HTTP: pages per second for
several ways of sharing the cores between inferences, and for several batch sizes.

    grobid-layout bench [--device cpu|cuda|coreml] [--configs 12x1,6x2,1x12] [--batches 1,8,16]

A configuration is WORKERSxTHREADS: inferences running at the same time, and the ONNX Runtime
threads of each. The defaults of the service (config.Tuning) come from these measures; on a
machine of another kind, they tell what to give --inference-workers, --intra-op-threads and
--max-batch-size.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import hardware
from .model import LayoutModel


def _measure(model: LayoutModel, workers: int, batch: int, pages: int) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    page = model.prepare(rng.integers(0, 255, (842, 595, 3), dtype=np.uint8))
    batches = [[page] * batch for _ in range(max(2 * workers, pages // batch))]
    latencies: list[float] = []

    # with several GPUs the batches go to each in turn, as the inferences of the service do
    replicas = [i % model.replicas for i in range(len(batches))]

    def run(pages_of_batch, replica):
        begin = time.perf_counter()
        model.detect(pages_of_batch, replica)
        latencies.append(time.perf_counter() - begin)

    with ThreadPoolExecutor(workers) as pool:
        warm_up = max(workers, model.replicas)
        list(pool.map(model.detect, batches[:warm_up], replicas[:warm_up]))
        begin = time.perf_counter()
        list(pool.map(run, batches, replicas))
        wall = time.perf_counter() - begin
    return len(batches) * batch / wall, float(np.median(latencies))


def default_configs(cores: int) -> str:
    workers = sorted({cores, max(1, cores // 2), max(1, cores // 4), 1}, reverse=True)
    return ",".join(f"{w}x{max(1, cores // w)}" for w in workers)


def run(
    model_dir: str | Path,
    device: str = hardware.AUTO,
    configs: str = "",
    batches: str = "1",
    pages: int = 96,
    raw_providers: list[str] | None = None,
) -> list[dict]:
    """Measure each configuration and batch size, printing a line for each."""
    cores = hardware.physical_cores()
    print(f"{hardware.available_cpus()} CPUs, {cores} physical cores", flush=True)
    print(f"{'device':>7} {'workers':>7} {'threads':>7} {'batch':>5} {'pages/s':>8} {'s/inference':>12}")
    results = []
    for config in (configs or default_configs(cores)).split(","):
        workers, threads = (int(v) for v in config.lower().split("x"))
        model = LayoutModel(model_dir, device=device, raw_providers=raw_providers, intra_op_threads=threads)
        for batch in (int(b) for b in batches.split(",")):
            rate, latency = _measure(model, workers, batch, pages)
            results.append(
                {
                    "device": model.device,
                    "devices": model.device_names,
                    "workers": workers,
                    "threads": threads,
                    "batch": batch,
                    "pages_per_second": round(rate, 2),
                    "seconds_per_inference": round(latency, 4),
                }
            )
            print(
                f"{model.device:>7} {workers:>7} {threads:>7} {batch:>5} {rate:>8.2f} {latency:>12.3f}",
                flush=True,
            )
        del model
    return results
