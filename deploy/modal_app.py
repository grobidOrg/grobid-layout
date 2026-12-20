"""The layout service on Modal: the application of the standalone server, in containers that
Modal starts and stops with the load.

    modal deploy deploy/modal_app.py                                  # CPU containers
    GROBID_LAYOUT_MODAL_PROFILE=gpu modal deploy deploy/modal_app.py  # NVIDIA GPU containers

The two profiles are two applications (grobid-layout-cpu, grobid-layout-gpu), so both can be
deployed. Each prints its URL; the service is at <URL>/process, as on a machine of your own:

    grobid_client --typed_area_server https://<workspace>--grobid-layout-cpu-web.modal.run/process ...

What is read from the environment when deploying (defaults in PROFILES below):

    GROBID_LAYOUT_MODAL_PROFILE     cpu | gpu
    GROBID_LAYOUT_MODAL_GPU         GPU type of the gpu profile (T4, L4, A10, L40S, ...); with a
                                    count, T4:4, a container has several and uses them all:
                                    give it the cores and the memory for them
    GROBID_LAYOUT_MODAL_CPU         physical cores of a container
    GROBID_LAYOUT_MODAL_CPU_LIMIT   most cores it may use (default: Modal's, 16 above the request)
    GROBID_LAYOUT_MODAL_MEMORY      memory of a container, in MiB
    GROBID_LAYOUT_MODAL_MAX_INPUTS  most requests a container takes at once
    GROBID_LAYOUT_MODAL_TARGET_INPUTS  requests per container the autoscaler aims at
    GROBID_LAYOUT_MODAL_MIN_CONTAINERS, _MAX_CONTAINERS, _BUFFER_CONTAINERS, _SCALEDOWN_WINDOW
    GROBID_LAYOUT_MODAL_APP         name of the application (default grobid-layout-<profile>)
    GROBID_LAYOUT_MODAL_PROXY_AUTH  true: only requests with a Modal proxy token are let in
                                    (headers Modal-Key and Modal-Secret); the URL is public otherwise

    GROBID_LAYOUT_MODEL_DIR         local directory of the model (inference.onnx, inference.yml)
                                    to put in the image, instead of downloading it from the Hub
    GROBID_LAYOUT_*                 any other setting of the service (grobid_layout/config.py),
                                    e.g. GROBID_LAYOUT_MAX_BATCH_SIZE: it becomes that of the containers

A request that takes more than 150 seconds is answered by Modal with a redirect (303) to a URL
where the answer will be: clients must follow redirects, which requests and httpx can do
(requests by default, also for a POST).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
MODEL_DIR_IN_IMAGE = "/model"
PREFIX = "GROBID_LAYOUT_"
MODAL_PREFIX = PREFIX + "MODAL_"

# Sized from load tests of the two profiles: see "Modal" in the README.
PROFILES = {
    "cpu": {
        "gpu": None,
        "cpu": 8.0,
        "memory": 8192,
        # a container processes 16 documents at once and is busy from 2: Modal adds containers
        # past 4 requests each, which keeps the wait of a document short when the load grows
        "max_inputs": 16,
        "target_inputs": 4,
        "min_containers": 0,
        "max_containers": 10,
        "buffer_containers": 0,
        "scaledown_window": 300,
    },
    "gpu": {
        "gpu": "T4",
        # the GPU does the inference: the cores render and decode the pages it is fed with
        "cpu": 4.0,
        "memory": 8192,
        "max_inputs": 32,
        "target_inputs": 8,
        "min_containers": 0,
        "max_containers": 4,
        "buffer_containers": 0,
        "scaledown_window": 300,
    },
}


def _option(name: str, default):
    raw = os.environ.get(MODAL_PREFIX + name.upper())
    if raw is None or raw == "":
        return default
    return raw if default is None or isinstance(default, str) else type(default)(raw)


PROFILE = os.environ.get(MODAL_PREFIX + "PROFILE", "cpu").lower()
if PROFILE not in PROFILES:
    raise SystemExit(f"{MODAL_PREFIX}PROFILE={PROFILE!r}: expected one of {', '.join(PROFILES)}")
OPTIONS = {name: _option(name, default) for name, default in PROFILES[PROFILE].items()}
APP_NAME = _option("app", f"grobid-layout-{PROFILE}")
CPU_LIMIT = _option("cpu_limit", 0.0)
CPU = (OPTIONS["cpu"], CPU_LIMIT) if CPU_LIMIT else OPTIONS["cpu"]
PROXY_AUTH = str(_option("proxy_auth", "false")).lower() in ("1", "true", "yes")


def _image() -> modal.Image:
    image = (
        modal.Image.debian_slim(python_version="3.12")
        # poppler renders the pages; the fonts are those the model was evaluated with: a page
        # that does not embed its fonts is drawn with them, and other fonts move some boxes
        .apt_install("poppler-utils", "fonts-urw-base35", "poppler-data")
        # the versions of uv.lock, with ONNX Runtime for the CPU or for CUDA
        .uv_sync(str(REPO), extras=["gpu" if PROFILE == "gpu" else "cpu"], extra_options="--no-dev")
    )
    if not modal.is_local():
        # in the container the image is built already: what follows is for the deployment
        return image

    from grobid_layout import model_store  # noqa: PLC0415
    from grobid_layout.config import Settings  # noqa: PLC0415

    settings = Settings.from_env()
    directory = model_store.local_directory(settings)
    if directory is not None:
        # a model on this machine: its two files go into the image
        for name in model_store.MODEL_FILES:
            image = image.add_local_file(directory / name, f"{MODEL_DIR_IN_IMAGE}/{name}", copy=True)
    else:
        repo, revision = model_store.repository(settings)
        image = image.run_commands(
            'python -c "from huggingface_hub import snapshot_download; snapshot_download('
            f"repo_id='{repo}', revision={revision!r}, local_dir='{MODEL_DIR_IN_IMAGE}', "
            "allow_patterns=['inference.onnx', 'inference.yml'])\""
        )

    # the settings of the service given when deploying become those of the containers
    env = {
        name: value
        for name, value in os.environ.items()
        if name.startswith(PREFIX) and not name.startswith(MODAL_PREFIX) and value
    }
    env[PREFIX + "MODEL_DIR"] = MODEL_DIR_IN_IMAGE
    env[PREFIX + "DEVICE"] = env.get(PREFIX + "DEVICE") or ("cuda" if PROFILE == "gpu" else "cpu")
    env[MODAL_PREFIX + "PROFILE"] = PROFILE
    # a container sees the cores of its host, and may use more than it asked for at a price:
    # the service is sized for what was asked
    env.setdefault(PREFIX + "CPU_CORES", str(max(1, int(OPTIONS["cpu"]))))
    return (
        image.env(env)
        .add_local_python_source("grobid_layout")
        # the page of the service: add_local_python_source takes the Python files only
        .add_local_dir(REPO / "grobid_layout" / "web", "/root/grobid_layout/web")
    )


app = modal.App(APP_NAME)
IMAGE = _image()


@app.function(
    image=IMAGE,
    gpu=OPTIONS["gpu"],
    cpu=CPU,
    memory=OPTIONS["memory"],
    min_containers=OPTIONS["min_containers"],
    max_containers=OPTIONS["max_containers"],
    buffer_containers=OPTIONS["buffer_containers"],
    scaledown_window=OPTIONS["scaledown_window"],
    # of a request, queue included: the service gives up on a document before that
    timeout=1800,
)
# Several documents at once in each container: their pages share the inferences, which is what
# fills the batches of a GPU. Above max_inputs Modal queues the requests and adds containers.
@modal.concurrent(max_inputs=OPTIONS["max_inputs"], target_inputs=OPTIONS["target_inputs"])
@modal.asgi_app(requires_proxy_auth=PROXY_AUTH)
def web():
    from grobid_layout.api import create_app  # noqa: PLC0415

    # Modal sends requests as soon as the application is up: the model is loaded first
    return create_app(wait_for_model=True)


@app.function(image=IMAGE, gpu=OPTIONS["gpu"], cpu=CPU, memory=OPTIONS["memory"], timeout=3600)
def bench(configs: str = "", batches: str = "1", pages: int = 96) -> list[dict]:
    """Speed of the model alone in a container of the profile, to size the service for another
    kind of container: modal run deploy/modal_app.py::bench --configs 8x1,4x2 --batches 1,8"""
    from grobid_layout import modelbench  # noqa: PLC0415
    from grobid_layout.config import Settings  # noqa: PLC0415

    settings = Settings.from_env()
    return modelbench.run(settings.model_dir, settings.device, configs, batches, pages)
