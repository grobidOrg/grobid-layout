"""Command line of the service: grobid-layout serve | predict | fetch-model | export | info."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, fields
from pathlib import Path

from . import __version__, hardware, model_store, render
from .config import ENV_PREFIX, Settings, Tuning

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

MODEL_SETTINGS = (
    "model",
    "model_dir",
    "model_repo",
    "model_revision",
    "device",
    "providers",
    "dpi",
    "threshold",
)
SERVER_SETTINGS = ("host", "port", "processes", "log_level")


def _add_settings(parser: argparse.ArgumentParser, names: tuple[str, ...] | None = None) -> None:
    """One option per setting, --max-batch-size for max_batch_size. Without the option, the
    environment variable of the setting applies, then its default."""
    for setting in fields(Settings):
        if names is not None and setting.name not in names:
            continue
        kind = type(setting.default)
        default = setting.default if setting.default != "" else "none"
        parser.add_argument(
            "--" + setting.name.replace("_", "-"),
            type=kind,
            default=None,
            metavar=kind.__name__.upper(),
            help=f"{setting.metadata['help']} (default {default}; {ENV_PREFIX}{setting.name.upper()})",
        )


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    for setting in fields(Settings):
        value = getattr(args, setting.name, None)
        if value is not None:
            setattr(settings, setting.name, value)
    settings.validate()
    return settings


def serve(args: argparse.Namespace) -> int:
    """Start the HTTP service."""
    settings = _settings(args)
    # what would stop every server process from starting is said here, once
    render.check_poppler()
    model_store.resolve(settings)
    _select_device(settings)

    os.environ.update(settings.to_env())
    metrics_dir = None
    if settings.processes > 1 and not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        # where the processes put their metrics for /metrics to add them up
        metrics_dir = tempfile.mkdtemp(prefix="layout-metrics-")
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = metrics_dir
    try:
        _run_server(settings)
    finally:
        if metrics_dir:
            shutil.rmtree(metrics_dir, ignore_errors=True)
    return 0


def _run_server(settings: Settings) -> None:
    import uvicorn  # noqa: PLC0415

    uvicorn.run(
        "grobid_layout.api:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        workers=settings.processes,
        log_level=settings.log_level,
        # a burst of connections waits in the kernel rather than being refused
        backlog=4096,
        timeout_keep_alive=30,
    )


def _select_device(settings: Settings) -> str:
    try:
        import onnxruntime as ort  # noqa: PLC0415
    except ImportError as e:
        raise SystemExit(
            'ONNX Runtime is not installed: pip install "grobid-layout[cpu]", or "grobid-layout[gpu]" '
            "for an NVIDIA GPU"
        ) from e
    device, _ = hardware.select_providers(
        settings.device,
        ort.get_available_providers(),
        hardware.nvidia_gpu_visible(),
        settings.raw_providers(),
    )
    return device


def predict(args: argparse.Namespace) -> int:
    """The layout of PDF files, without a server."""
    from .engine import LayoutEngine  # noqa: PLC0415

    settings = _settings(args)

    async def run() -> int:
        engine = LayoutEngine(settings)
        await engine.start()
        failed = 0
        try:
            documents = await asyncio.gather(
                *(engine.process(Path(pdf)) for pdf in args.pdf), return_exceptions=True
            )
            for pdf, document in zip(args.pdf, documents):
                if isinstance(document, BaseException):
                    print(f"{pdf}: {document}", file=sys.stderr)
                    failed += 1
                    continue
                if document.skipped_pages:
                    pages = ", ".join(map(str, document.skipped_pages))
                    print(f"{pdf}: pages left out, too slow to render: {pages}", file=sys.stderr)
                elements = document.elements(args.filter, args.scores) if args.raw else document.typed_areas()
                text = json.dumps(elements, indent=2)
                if args.output:
                    directory = Path(args.output)
                    directory.mkdir(parents=True, exist_ok=True)
                    # the name grobid-client-python reads the typed areas of a PDF from
                    target = directory / f"{Path(pdf).stem}.typed_areas.json"
                    target.write_text(text + "\n", encoding="utf-8")
                    print(f"{pdf}: {document.num_pages} pages, {len(elements)} elements -> {target}")
                else:
                    print(text)
        finally:
            await engine.stop()
        return 1 if failed else 0

    return asyncio.run(run())


def fetch_model(args: argparse.Namespace) -> int:
    """Download the model, for instance when building an image."""
    settings = _settings(args)
    print(model_store.resolve(settings))
    return 0


def export(args: argparse.Namespace) -> int:
    """Export a PaddleX layout model to ONNX (needs the packages of export-requirements.txt), or
    download it where PaddlePaddle publishes it as ONNX (PP-DocLayoutV3)."""
    from . import export as exporter  # noqa: PLC0415

    # all the models: each in the subdirectory of its name, as in the cache of the service
    default = (
        model_store.cache_dir() / "models"
        if args.model == exporter.ALL
        else model_store.local_model_dir(args.model)
    )
    output = args.output or str(default)
    return exporter.export(args.model, args.revision, output)


def bench(args: argparse.Namespace) -> int:
    """Speed of the model alone on this machine, to size the service."""
    from . import modelbench  # noqa: PLC0415

    settings = _settings(args)
    modelbench.run(
        model_store.resolve(settings),
        device=settings.device,
        configs=args.configs,
        batches=args.batches,
        pages=args.pages,
        raw_providers=settings.raw_providers(),
    )
    return 0


def info(args: argparse.Namespace) -> int:
    """What the service would run on here."""
    settings = _settings(args)
    cpus, cores = hardware.available_cpus(), hardware.physical_cores()
    report: dict = {"version": __version__, "cpus": cpus, "physical_cores": cores}
    try:
        import onnxruntime as ort  # noqa: PLC0415

        report["onnxruntime"] = ort.__version__
        report["providers"] = ort.get_available_providers()
        report["nvidia_gpu_visible"] = hardware.nvidia_gpu_visible()
        report["nvidia_gpus"] = hardware.nvidia_gpu_count()
        device = _select_device(settings)
        report["device"] = device
        gpus = 1
        if device == hardware.CUDA:
            gpus = len(hardware.cuda_devices(settings.device, report["nvidia_gpus"])[0])
            report["gpus_used"] = gpus
        report["tuning"] = asdict(Tuning.resolve(settings, device, cpus, cores, gpus))
    except ImportError:
        report["onnxruntime"] = None
    try:
        report["poppler"] = render.check_poppler()
    except render.PopplerMissing as e:
        report["poppler"] = str(e)
    try:
        report["model_dir"] = str(model_store.resolve(settings)) if args.resolve_model else None
    except Exception as e:
        report["model_dir"] = str(e)
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grobid-layout", description="Layout detection service for GROBID")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help=serve.__doc__, description=serve.__doc__)
    _add_settings(p)
    p.set_defaults(run=serve)

    p = sub.add_parser("predict", help=predict.__doc__, description=predict.__doc__)
    p.add_argument("pdf", nargs="+", help="PDF files")
    p.add_argument("-o", "--output", help="directory for <name>.typed_areas.json (default: standard output)")
    p.add_argument("--raw", action="store_true", help="the regions of the detector, captions not merged")
    p.add_argument("--filter", choices=["display", "paratext", "grobid"], help="with --raw: labels to keep")
    p.add_argument("--scores", action="store_true", help="with --raw: add the detection scores")
    _add_settings(p, tuple(f.name for f in fields(Settings) if f.name not in SERVER_SETTINGS))
    p.set_defaults(run=predict)

    p = sub.add_parser("fetch-model", help=fetch_model.__doc__, description=fetch_model.__doc__)
    _add_settings(p, ("model", "model_dir", "model_repo", "model_revision"))
    p.set_defaults(run=fetch_model)

    p = sub.add_parser("export", help=export.__doc__, description=export.__doc__)
    p.add_argument(
        "--model", default="PP-DocLayout-L", help="PaddleX model name, or all (default PP-DocLayout-L)"
    )
    p.add_argument("--revision", help="Hugging Face revision of the repository of the model")
    p.add_argument("--output", help="output directory (default: the cache of the service)")
    p.set_defaults(run=export)

    p = sub.add_parser("bench", help=bench.__doc__, description=bench.__doc__)
    p.add_argument("--configs", default="", help="WORKERSxTHREADS to measure, separated by commas")
    p.add_argument("--batches", default="1", help="batch sizes to measure, separated by commas")
    p.add_argument("--pages", type=int, default=96, help="pages per measure")
    _add_settings(p, MODEL_SETTINGS)
    p.set_defaults(run=bench)

    p = sub.add_parser("info", help=info.__doc__, description=info.__doc__)
    p.add_argument("--resolve-model", action="store_true", help="also locate (and download) the model")
    _add_settings(p)
    p.set_defaults(run=info)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    try:
        return args.run(args)
    except (ValueError, hardware.DeviceError, render.PopplerMissing) as e:
        print(f"grobid-layout: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        from .model import ModelError  # noqa: PLC0415

        if isinstance(e, ModelError):
            print(f"grobid-layout: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
