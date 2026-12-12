"""Load test of a layout service: the same PDFs sent at several levels of concurrency.

    uv run python bench/loadtest.py --url http://localhost:8080 --pdfs PDF_DIR --limit 100 \\
        --concurrency 1,4,16,64 --out results.json

For each level it prints the throughput (documents and pages per second, from the first
request sent to the last answer received) and the latency of a document as the client sees it.
The PDFs are read into memory first, so the disk of the client is not measured. A level far
above what the service processes at once shows how it holds: the latencies grow with the queue,
and nothing should fail before the limits of the service (max_queued_docs, queue_timeout_s).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import httpx


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


async def run_level(
    client: httpx.AsyncClient, url: str, documents: list[tuple[str, bytes]], concurrency: int
):
    queue: asyncio.Queue = asyncio.Queue()
    for document in documents:
        queue.put_nowait(document)
    latencies: list[float] = []
    statuses: Counter = Counter()
    pages = 0
    service_seconds = 0.0
    queue_seconds = 0.0
    errors: list[str] = []

    async def worker():
        nonlocal pages, service_seconds, queue_seconds
        while True:
            try:
                name, content = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            begin = time.perf_counter()
            try:
                response = await client.post(url, files={"file": (name, content, "application/pdf")})
            except httpx.HTTPError as e:
                statuses[type(e).__name__] += 1
                errors.append(f"{name}: {type(e).__name__} {e}")
                continue
            elapsed = time.perf_counter() - begin
            statuses[response.status_code] += 1
            if response.status_code == 200:
                answer = response.json()
                pages += answer.get("num_pages", 0)
                service_seconds += answer.get("processing_time_seconds", 0.0)
                queue_seconds += answer.get("queue_time_seconds", 0.0)
                latencies.append(elapsed)
            elif len(errors) < 5:
                errors.append(f"{name}: {response.status_code} {response.text[:200]}")

    begin = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - begin
    done = len(latencies)
    return {
        "concurrency": concurrency,
        "documents": len(documents),
        "ok": done,
        "statuses": {str(k): v for k, v in statuses.items()},
        "pages": pages,
        "wall_seconds": round(wall, 2),
        "documents_per_second": round(done / wall, 3),
        "pages_per_second": round(pages / wall, 2),
        "latency_mean": round(statistics.fmean(latencies), 3) if latencies else None,
        "latency_p50": round(percentile(latencies, 0.50), 3),
        "latency_p95": round(percentile(latencies, 0.95), 3),
        "latency_p99": round(percentile(latencies, 0.99), 3),
        "latency_max": round(max(latencies), 3) if latencies else None,
        "service_seconds_per_document": round(service_seconds / done, 3) if done else None,
        "queue_seconds_per_document": round(queue_seconds / done, 3) if done else None,
        "errors": errors[:5],
    }


async def main_async(args) -> int:
    files = sorted(Path(args.pdfs).glob("*.pdf"))
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        print(f"No PDF in {args.pdfs}", file=sys.stderr)
        return 2
    documents = [(f.name, f.read_bytes()) for f in files] * args.repeat
    megabytes = sum(len(c) for _, c in documents) / 1e6
    base = args.url.rstrip("/")
    url = base + "/" + args.endpoint.lstrip("/") + (f"?{args.query}" if args.query else "")
    levels = [int(c) for c in args.concurrency.split(",")]
    limits = httpx.Limits(max_connections=max(levels) + 8, max_keepalive_connections=max(levels) + 8)
    timeout = httpx.Timeout(args.timeout, connect=60)
    results = {"url": url, "documents": len(documents), "megabytes": round(megabytes, 1), "levels": []}
    # redirects: a service on Modal answers a request longer than 150 s with a 303 to wait on
    async with httpx.AsyncClient(limits=limits, timeout=timeout, follow_redirects=True) as client:
        try:
            ready = await client.get(base + "/ready")
            results["service"] = ready.json() if ready.status_code == 200 else ready.text[:300]
            print("service:", json.dumps(results["service"]))
        except (httpx.HTTPError, ValueError) as e:
            print(f"/ready: {e}", file=sys.stderr)
        if args.warmup:
            await run_level(client, url, documents[: args.warmup], min(args.warmup, 4))
        print(f"{len(documents)} documents, {megabytes:.0f} MB, to {url}")
        print(
            f"{'conc':>5} {'ok':>5} {'pages':>6} {'wall s':>8} {'docs/s':>8} {'pages/s':>8} "
            f"{'p50 s':>7} {'p95 s':>7} {'p99 s':>7} {'max s':>7}  statuses"
        )
        for level in levels:
            result = await run_level(client, url, documents, level)
            results["levels"].append(result)
            print(
                f"{level:>5} {result['ok']:>5} {result['pages']:>6} {result['wall_seconds']:>8.1f} "
                f"{result['documents_per_second']:>8.2f} {result['pages_per_second']:>8.2f} "
                f"{result['latency_p50']:>7.2f} {result['latency_p95']:>7.2f} {result['latency_p99']:>7.2f} "
                f"{(result['latency_max'] or float('nan')):>7.2f}  {result['statuses']}",
                flush=True,
            )
            for error in result["errors"]:
                print(f"      {error}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    return 0 if all(level["ok"] == level["documents"] for level in results["levels"]) else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://localhost:8080", help="base URL of the service")
    parser.add_argument("--endpoint", default="process")
    parser.add_argument("--query", default="", help="query string, e.g. merge_captions=false")
    parser.add_argument("--pdfs", required=True, help="directory of PDF files")
    parser.add_argument("--limit", type=int, default=100, help="PDFs to take, in name order (0: all)")
    parser.add_argument("--repeat", type=int, default=1, help="times each PDF is sent per level")
    parser.add_argument("--concurrency", default="1,4,16,64", help="levels, separated by commas")
    parser.add_argument("--warmup", type=int, default=4, help="documents sent before measuring")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds given to a request")
    parser.add_argument("--out", help="JSON file for the results")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
