# grobid-layout

Layout detection service for [GROBID](https://github.com/kermitt2/grobid): a PDF in, the areas
of its figures, tables and paratext out, as the *typed areas* GROBID takes.

It runs [PP-DocLayout-L](https://huggingface.co/PaddlePaddle/PP-DocLayout-L), or another of
the PP-DocLayout models, with ONNX Runtime, on a CPU, one or several NVIDIA GPUs or a Mac, as a
standalone server, as a Docker image or on [Modal](https://modal.com), and
is built to stay up under more load than it can process: pages of all the documents in flight
share the inferences, everything that queues is bounded, and a document waits for its turn
rather than being refused.

```
upload -> admission (bounded FIFO) -> pdftoppm, 16 pages at a time -> decode + resize
       -> page queue (bounded) -> inferences shared by all documents -> box filter
       -> per-document assembly -> caption grouping -> JSON
```

## Quick start

With Docker, models included (see *Docker* for the GPU image):

```bash
docker run --rm -p 8080:8080 lfoppiano/grobid-layout
curl -F file=@paper.pdf http://localhost:8080/process
```

Or open http://localhost:8080 in a browser and drop PDF files on [the page](#the-page).

From the sources, the requirements are Python 3.11 or later and
[poppler](https://poppler.freedesktop.org/) (`pdftoppm`, `pdfinfo`):
`apt install poppler-utils fonts-urw-base35 poppler-data` or `brew install poppler`. The fonts
matter: a page that does not embed its fonts is drawn with
those of the machine, and other fonts move some boxes.

```bash
uv sync --extra cpu            # CPU (Linux, macOS, Windows), and CoreML on a Mac
uv sync --extra gpu            # NVIDIA GPU: ONNX Runtime for CUDA, with the CUDA and cuDNN wheels
uv sync --extra gpu-cuda12     # the same for a V100 or a driver before 580 (see Devices)
                               # (one or the other, not both)

uv run grobid-layout serve     # http://localhost:8080
curl -F file=@paper.pdf http://localhost:8080/process
```

`pip install ".[cpu]"` or `".[gpu]"` works the same without uv.

### The models

The service reads two files per model, `inference.onnx` and `inference.yml`. PaddlePaddle
publishes no ONNX export of PP-DocLayout-S, -M, -L and PP-DocLayout_plus-L, so they are made
once from the Paddle models, with the pinned recipe GROBID uses (Paddle2ONNX, opset 7; an export
is refused if its graph is not the checked one). Only this step needs Paddle, in an environment
of its own:

```bash
uv run --no-project --managed-python --python 3.12 --with-requirements export-requirements.txt \
    python grobid_layout/export.py --model all --output ~/.cache/grobid-layout/models
```

This writes the five models, each in the subdirectory of its name, where the service looks by
default; `--model PP-DocLayout-L` (the default) exports one. PP-DocLayoutV3 is the other way
round: Paddle2ONNX does not convert it, and PaddlePaddle publishes its ONNX model, which the
same command downloads at a pinned revision and checks (SHA-256). On its own that needs no
Paddle: `grobid-layout export --model PP-DocLayoutV3`.

The service takes the model `--model` names:

| `--model` | Input | Speed, L = 1 | Same boxes as Paddle | |
|---|---|---|---|---|
| `PP-DocLayout-L` (default) | 640x640 | 1 | 6,845 of 6,848 | the model GROBID was evaluated with |
| `PP-DocLayout-M` | 640x640 | 4.4 | 1,989 of 1,989 | |
| `PP-DocLayout-S` | 480x480 | 21 | 1,803 of 1,803 | |
| `PP-DocLayoutV3` | 800x800 | 0.5 | 2,811 of 2,813 | 25 labels, boxes in reading order, see below |
| `PP-DocLayout_plus-L` | 800x800 | 0.7 | 3,161 of 3,163 | 20 labels, see below |

Speed is that of the model alone on a CPU, 12 single-thread inferences (64, 13.3, 3.0, 1.3 and
2.0 pages/s on a busy 12-core Xeon). S and M take one page per inference, which the service
handles; on a GPU their batches are run page by page.

The boxes of every model are those of PaddleX (see *Measurements*). What they are worth for
GROBID is another matter: the typed areas were evaluated with L, and compared with M and S
(grobid-alignment, `docs/detector-size.md`: both keep less than half of L's gain on body text).

PP-DocLayoutV3 and PP-DocLayout_plus-L have one label, `figure_title`, for the captions of
figures, tables and charts, so the service gives each caption to the tables or to the figures
by what lies nearest to it: a rule written for these two models, not evaluated with GROBID.

PP-DocLayoutV3 is a better detector than L (DocLayNet, grobid-alignment
`docs/layout-detection`), but its typed areas are not yet what L's are. Its boxes go through
PaddleX's own post-processing for this model (whole pixels, reading order, overlapping boxes
and the block of the references removed), without the polygons PaddleX draws from the masks
(see *Measurements*). And it cuts captions differently: the first line of a caption and its
text often come as two `figure_title` boxes, and the titles of the panels of a figure too, so
the grouping written for L splits figures and leaves caption text out.

As an indication only, on 20 articles (187 pages), of the 126 figure and table areas L gives,
PP-DocLayout_plus-L gives 117 of the same type at the same place (IoU of 0.8 or more),
PP-DocLayoutV3 102, PP-DocLayout-M 84 and PP-DocLayout-S 76.

As detectors, on the validation pages of DocLayNet (6,489 pages, PaddleX running the Paddle
models, the benchmark of grobid-alignment `docs/layout-detection`; PP-DocLayout_plus-L measured
here with the same scripts, after they gave back L's figures):

| | AP@0.50 | AP@0.75 | AP@0.50:0.95 | Caption | Picture | Table |
|---|---|---|---|---|---|---|
| `PP-DocLayoutV3` | 0.591 | 0.327 | 0.375 | 0.758 | 0.718 | 0.704 |
| `PP-DocLayout_plus-L` | 0.494 | 0.229 | 0.264 | 0.792 | 0.661 | 0.671 |
| `PP-DocLayout-L` | 0.455 | 0.202 | 0.236 | 0.591 | 0.583 | 0.617 |
| `PP-DocLayout-M` | 0.334 | 0.157 | 0.180 | 0.388 | 0.551 | 0.496 |
| `PP-DocLayout-S` | 0.280 | 0.142 | 0.155 | 0.306 | 0.520 | 0.354 |

Other places for the models: `--model-dir DIR`, a directory with the two files or with one
subdirectory per model, or `--model-repo ORG/NAME [--model-revision REV]`, a Hugging Face
repository laid out in the same way.

## API

| | |
|---|---|
| `GET /` | [The page](#the-page): drop PDF files, see the areas on their pages. |
| `POST /process` | One PDF, as the multipart part `file`. |
| `POST /batch` | Several PDFs, as parts named `files` (64 at most): `results`, `errors`, `summary`. |
| `GET /health` | 200 as long as the process is alive, with the state of the service: the model, the GPUs, the sizing, what went through. See [below](#health). |
| `GET /ready` | 200 once the model is loaded, with the devices in use (`"devices": ["cuda:0", "cuda:1"]`) and the sizing in force; 503 before. |
| `GET /metrics` | Prometheus: documents by outcome, pages (in all and per device), batch sizes, time per stage, queue depths. |
| `GET /docs` | OpenAPI. |

`/process` answers:

```json
{
  "filename": "paper.pdf", "num_pages": 10, "skipped_pages": [], "num_elements": 22,
  "processing_time_seconds": 1.482, "queue_time_seconds": 0.0, "throughput_pages_per_second": 6.75,
  "model": "PP-DocLayout-L", "device": "cpu",
  "elements": [{"page": 1, "x": 51, "y": 32, "width": 192, "height": 17, "type": "paratext"}]
}
```

Coordinates are in points, from the upper-left corner of the page; pages are numbered from 1.
`skipped_pages` lists the pages that could not be drawn within `render_timeout_s` (a map or a
plot of millions of lines): they have no element, and the rest of the document is as usual.

Query parameters:

- `merge_captions` (default `true`): `elements` are GROBID typed areas, one `figure` or `table`
  per caption with the boxes around it, and the `paratext` (running headers, footers, page
  numbers). `false`: the regions of the detector with its 23 labels.
- `filter=display|paratext|grobid`, with `merge_captions=false`: keep the regions of a category.
- `scores=true`, with `merge_captions=false`: add the detection scores.
- `raw=true`: adds `regions`, everything the model answered, before the service filters and
  merges anything; `elements` does not change. A region is
  `{"page": 1, "x": 51.27, "y": 32.4, "width": 192.13, "height": 17.02, "type": "header", "score": 0.8731}`.
  The models always give the same number of them, 300 a page (100 for PP-DocLayout-S and -M),
  most with a low score: to use them, apply a threshold of your own. It works with `/batch`
  too, and with the GROBID client
  (`--typed_area_server 'http://localhost:8080/process?raw=true'`), which reads `elements` and
  saves the whole answer.

The three stages of the detection, and how to get each:

| Stage | Request | Under |
|---|---|---|
| 1. What the model answers | `raw=true` | `regions` |
| 2. After the score threshold, the removal of duplicates and the clipping to the page | `merge_captions=false&scores=true` | `elements` |
| 3. Merged into the typed areas of GROBID | no parameter | `elements` |

Errors: 400 not a PDF, 413 beyond `max_upload_mb` or `max_pages`, 422 a PDF poppler cannot render, 503 with
`Retry-After` when too many documents are waiting, 504 when more than `max_skipped_pages` pages
took too long to render, or all of them.

### The page

`GET /` is a page to try the service on documents and look at what it finds:

![The page: the documents on the left, the pages with the areas in the middle, the types on the right](docs/page.png)

- **Drop** PDF files, or a folder of them, on the frame at the top, or click it to choose them.
  Each file is sent to `/process`, three at a time, and listed on the left with its pages,
  its areas and the time it took, or the error of the service.
- **The document** that is selected is shown in the middle, with the areas drawn on its pages.
  The browser draws the pages itself, from the file it has, with
  [PDF.js](https://mozilla.github.io/pdf.js/): nothing but `/process` is asked of the service,
  and nothing is kept on it. *boxes ▸* goes to the next page with a box that is shown.
- **On the right**, tick the types to show: figure, table, paratext.

PDF.js comes with the package ([`grobid_layout/web/vendor`](grobid_layout/web/vendor/README.md)):
the page needs no other site, and works on a machine without access to the internet.

### Health

`GET /health` always answers 200 while the process is alive, in a few milliseconds, and says
what the service is and does (shortened here):

```json
{
  "status": "ok", "ready": true, "version": "0.1.0", "uptime_seconds": 512.4,
  "model": {
    "name": "PP-DocLayout-L", "loaded": true, "threshold": 0.5, "labels": 23,
    "directory": "/model/PP-DocLayout-L", "load_seconds": 9.8,
    "available": ["PP-DocLayout-L", "PP-DocLayout-M", "PP-DocLayout-S", "PP-DocLayoutV3", "PP-DocLayout_plus-L"]
  },
  "hardware": {
    "device": "cuda", "devices": ["cuda:0", "cuda:1"], "gpus_in_use": 2, "gpus_visible": 2,
    "gpus": [
      {"index": 0, "name": "Tesla T4", "memory_total_mb": 15360, "memory_used_mb": 1210,
       "utilization_percent": 64, "temperature_celsius": 52},
      {"index": 1, "name": "Tesla T4", "memory_total_mb": 15360, "memory_used_mb": 1198,
       "utilization_percent": 61, "temperature_celsius": 54}
    ],
    "cpus": 16, "physical_cores": 8
  },
  "runtime": {"python": "3.12.3", "onnxruntime": "onnxruntime-gpu 1.27.0", "pdfium": "pypdfium2 5.15.2",
              "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
              "poppler": "pdftoppm version 24.02.0", "processes": 1, "pid": 7},
  "sizing": {"inference_workers": 4, "max_batch_size": 8, "render_workers": 16, "max_inflight_docs": 64},
  "limits": {"dpi": 72, "max_upload_mb": 0, "max_pages": 0, "render_timeout_s": 600.0, "max_skipped_pages": 10},
  "activity": {
    "documents_in_flight": 3, "documents_waiting": 0, "pages_queued": 12,
    "documents": 1840, "documents_failed": 2, "pages_skipped": 1,
    "pages": 41210, "pages_by_device": {"cuda:0": 20711, "cuda:1": 20499}
  }
}
```

- `status` is `loading` while the model loads, `ok` once it has, and `failed`, with the
  `error`, when the service could not start. The HTTP status is 200 in the three cases: to
  know whether documents can be sent, a load balancer asks `/ready`.
- `model.available` are the models found on the machine, the five of the Docker image for
  instance. The service runs one of them, `model.name`: to run another, start it with
  `--model`.
- `hardware.devices` is what the model runs on, and `gpus_in_use` how many GPUs that makes.
  `gpus` is what `nvidia-smi` shows of each GPU of the machine or of the container, read again
  every 5 seconds at most; it is empty without `nvidia-smi`. Its numbering is that of
  `nvidia-smi`, which is not always that of `cuda:N`.
- `activity` counts from the start of the process: `documents` went through,
  `documents_failed` were refused or failed. `pages_by_device` shows whether every GPU gets
  its share. With `--processes N`, the answer is that of the process that took the request;
  `/metrics` adds them up.

### With GROBID

`elements` is what GROBID takes as the `typedAreas` form field of `processFulltextDocument`
(see *Typed areas* in the GROBID documentation), and `/process` is the layout server of
grobid-client-python:

```bash
grobid_client --typed_area_server http://localhost:8080/process --input pdfs/ processFulltextDocument
```

The client does not ask a layout server twice: a document whose layout request is answered
with anything but 200 is not sent to GROBID, and is left for the next run (marker `_424.txt`).
This is why the service queues rather than sheds (see *Under load*), and why a document sent
while the model is still loading waits for it instead of getting a 503. The client gives the
layout server the `timeout` of its configuration (180 seconds by default) to answer, queue
included: with more documents at once (`--n`) than the service processes in that time, raise
it. The answers are saved as `<name>.typed_areas.json`, which later runs can use without the
server (`--typed_areas_dir`).

Without a server, `grobid-layout predict paper.pdf -o out/` writes `out/paper.typed_areas.json`.

## Devices

| `--device` | Runs on | Status |
|---|---|---|
| `auto` (default) | the NVIDIA GPUs if ONNX Runtime can use one, else the CPU | |
| `cpu` | CPU, x86-64 or arm64 | tested: Linux x86-64 here and on Modal |
| `cuda` | every NVIDIA GPU of the machine | tested: T4 on Modal, 1 and 4 GPUs |
| `cuda:0,2` | these GPUs only, as CUDA numbers them | tested: T4 on Modal |
| `coreml` | Apple GPU / Neural Engine, through CoreML | written, **never run**: no Mac at hand |
| `--providers A,B` | any ONNX Runtime provider of your build (TensorRT, OpenVINO, DirectML) | passed through, untested |

A device asked for by name that cannot be used is an error, not a silent fall back to the CPU.

- **NVIDIA**: the `gpu` extra installs ONNX Runtime for CUDA together with the CUDA and cuDNN
  libraries as wheels, so the machine only needs the driver. There are two builds, and the
  Docker images follow them:

  | Extra | Docker tag | GPUs | Driver | Holds |
  |---|---|---|---|---|
  | `gpu` | `latest-gpu` | Turing and later: T4, A10, A100, L4, H100, RTX 20 and up | 580 or later | CUDA 13, current ONNX Runtime and cuDNN |
  | `gpu-cuda12` | `latest-gpu-cuda12` | the same up to Hopper, and those before Turing: **V100** (Volta), GTX 10 and P100 (Pascal) | 525 or later | CUDA 12.9, ONNX Runtime 1.26, cuDNN 9.10 |

  CUDA 13 and cuDNN 9.11 dropped the GPUs before Turing, and ONNX Runtime 1.26 is the last on
  PyPI for CUDA 12: `gpu-cuda12` stays at these versions. It was tested on a T4, and on a GTX
  1080 Ti it loads the model and warms up on the GPU; on a V100 it has **not been run yet**
  (its libraries do hold the code for it).

  On a GPU its build does not take, the CUDA 13 one on a GTX 1080 Ti for instance, the
  service says so in its log, in `/ready` and in `/health`: *the GPU is too old for the CUDA of
  this ONNX Runtime*. With the device `cuda` it does not start; with `auto` it runs on the CPU.
- **Several GPUs**: one process uses them all. Each GPU gets its own session, with its copy of
  the model and its 2 inferences, and all of them take pages from the same queue, so a GPU
  that is free takes the next pages. The GPUs are counted from the device nodes
  (`/dev/nvidiaN`) and `CUDA_VISIBLE_DEVICES`. One that was counted but cannot be used is left
  out with a warning; one named in `cuda:0,2` that cannot be used is an error. `/ready` lists
  the devices in use, and `grobid_layout_device_pages_total` counts the pages of each. The
  cores render and decode the pages for all the GPUs: 4 cores per T4 were enough in the tests
  (see *Measurements*); fewer was not tried.
- **Mac**: `--device cpu` is the same code as Linux arm64 and is expected to work as is.
  `--device coreml` is opt-in until someone measures it: `grobid-layout bench --device coreml`
  against `--device cpu` tells in a minute whether it is worth it on your machine.

`grobid-layout info` shows what the service would use on a machine, and `grobid-layout bench`
measures the model alone for several ways of sharing the cores, which is where the defaults
below come from.

## Under load

- **One model, shared.** A single ONNX Runtime session serves every request, or one session
  per GPU when there are several. Pages, not documents, are what is scheduled: the pages of all
  the documents in flight go through the same inferences, in batches on a GPU, and wait in one
  queue whatever the number of GPUs.
- **Sized from the machine.** CPU count is read from the affinity mask and the container quota.
  On a CPU, the model costs about a second of one core per page and gains little from more
  threads (8 cores: 2.9 pages/s as one inference of 8 threads, 6.1 as 8 inferences of 1), so the
  service runs one single-thread inference per physical core. On a GPU: 2 inferences at once
  per GPU, batches of up to 8 pages, every CPU on rendering.
- **Any size.** Uploads are streamed to disk, whatever their size, and documents are
  rendered 16 pages at a time, so a 500-page thesis is never in memory at once; the page queue
  holds resized images (1.2 MB each). Measured: 1.4 GB of memory at most with 12 inferences on a
  CPU, flat over a run.
- **Slow pages.** Poppler draws the pages, as it does for GROBID and did for the evaluation of
  the models. A page that takes it more than `render_fallback_s` is drawn by PDFium instead. On
  779 pages with tables marked by hand, the model finds them as well on the pages of either (F1
  0.977 and 0.973 at IoU 0.5), but small boxes such as page numbers move a little; on 126 theses
  PDFium took half the time (16 ms a page against 33).
- **Queue first.** Beyond `max_inflight_docs`, documents wait in arrival order, up to
  `max_queued_docs` of them and `queue_timeout_s` each; only then does the service answer 503,
  with `Retry-After`. Measured with 48 clients sending 60 documents to a service limited to 4
  documents in flight, 12 waiting and 40 seconds of wait: 15 were answered, 45 got a 503, and
  nothing was left in flight or on disk.
- **Clients that give up** have their document dropped and its pages skipped.

Settings are options of `grobid-layout serve` and `GROBID_LAYOUT_*` environment variables
(`--max-batch-size 16` is `GROBID_LAYOUT_MAX_BATCH_SIZE=16`); `grobid-layout serve --help` lists
them all. Zero means "according to the machine".

| Setting | Default | |
|---|---|---|
| `device` | `auto` | |
| `cpu_cores` | detected | cores the service sizes itself for, on a machine it shares |
| `inference_workers` | CPU: cores; GPU: 2 per GPU | inferences at the same time |
| `intra_op_threads` | CPU: 1; GPU: 2 | threads of each |
| `max_batch_size` | CPU: 1; GPU: 8 | pages per inference |
| `max_batch_wait_ms` | CPU: 0; GPU: 2 | how long a batch waits for more pages |
| `max_inflight_docs` | from the above | documents processed at once |
| `max_queued_docs` | 1000 | documents waiting before a 503 |
| `queue_timeout_s` | 600 | longest wait of a document before a 503 |
| `max_upload_mb`, `max_pages` | 0, 0: no limit | largest request and longest document, for a service open to others (413 beyond). An upload takes up to twice its size in temporary files |
| `render_fallback_s` | 30 | seconds poppler has to draw a page before PDFium does it instead; 0 for never |
| `render_timeout_s` | 600 | longest time to render a page |
| `max_skipped_pages` | 10 | pages over that time a document may have, left out of the answer; 0 refuses the document (504) |
| `processes` | 1 | server processes, each with its own model (on every GPU); the machine is divided between them |
| `dpi`, `threshold` | 72, model's (0.5) | what the model was evaluated with: changing them changes the boxes |

## Modal

```bash
uv sync --extra cpu --extra modal
modal deploy deploy/modal_app.py                                   # CPU containers
GROBID_LAYOUT_MODAL_PROFILE=gpu modal deploy deploy/modal_app.py   # T4 containers

# containers with 4 GPUs each, and the cores and the memory to feed them
GROBID_LAYOUT_MODAL_PROFILE=gpu GROBID_LAYOUT_MODAL_GPU=T4:4 GROBID_LAYOUT_MODAL_CPU=16 \
    GROBID_LAYOUT_MODAL_MEMORY=32768 GROBID_LAYOUT_MODAL_MAX_INPUTS=128 \
    GROBID_LAYOUT_MODAL_TARGET_INPUTS=64 modal deploy deploy/modal_app.py
```

The two profiles are two applications, `grobid-layout-cpu` and `grobid-layout-gpu`; each prints
its URL, and the service is the same as above (`<URL>/process`). The image is built from
`uv.lock`; the model is taken from this machine (`--model-dir`, or the cache) or from the Hub.
`deploy/modal_app.py` lists what can be set when deploying: GPU type, cores, memory, autoscaling,
and any `GROBID_LAYOUT_*` setting of the service.

| Profile | Container | Requests per container | Containers |
|---|---|---|---|
| `cpu` | 8 cores, 8 GiB | 4 aimed at, 16 at most | 0 to 10 |
| `gpu` | T4, 4 cores, 8 GiB | 8 aimed at, 32 at most | 0 to 4 |

Things to know:

- **The URL is public** unless deployed with `GROBID_LAYOUT_MODAL_PROXY_AUTH=true`, which
  requires Modal proxy-token headers that grobid-client-python does not send.
- A request longer than 150 seconds is answered with a 303 redirect to wait on: clients must
  follow redirects (`requests` and `curl -L` do).
- A container may use more cores than it asked for, and is billed for them: the service is
  sized for what was asked (`GROBID_LAYOUT_CPU_CORES`).
- `modal run deploy/modal_app.py::bench --configs 8x1,4x2 --batches 1,8` measures the model in a
  container of the profile, to size another kind of container.
- **More GPUs, or more containers?** The `gpu` profile gives each container one T4 and lets
  Modal add containers with the load, which is the simplest way to more GPUs there. A
  container with several GPUs (`GROBID_LAYOUT_MODAL_GPU=T4:4`) uses them all; give it about 4
  cores per GPU and more requests at once (`MAX_INPUTS`), as in the command above.

## Docker

```bash
docker run --rm -p 8080:8080 lfoppiano/grobid-layout                          # CPU
docker run --rm -p 8080:8080 --gpus all lfoppiano/grobid-layout:latest-gpu    # NVIDIA GPUs
docker run --rm -p 8080:8080 --gpus all lfoppiano/grobid-layout:latest-gpu-cuda12    # V100
```

| Image | For | Platforms |
|---|---|---|
| `lfoppiano/grobid-layout:latest` | CPU | amd64, arm64 (Apple Silicon included) |
| `lfoppiano/grobid-layout:latest-gpu` | NVIDIA GPUs from Turing (T4) on, driver 580 or later; the CPU when there is none | amd64 |
| `lfoppiano/grobid-layout:latest-gpu-cuda12` | GPUs before Turing (V100, GTX 10), and drivers before 580 (525 or later); the CPU when there is none | amd64 |

The images are on [Docker Hub](https://hub.docker.com/r/lfoppiano/grobid-layout). `latest`
follows `main`; a release `v1.2.3` gives `1.2.3`, `1.2.3-gpu` and `1.2.3-gpu-cuda12`. The service is at
`http://localhost:8080/process`, and its settings are `GROBID_LAYOUT_*` variables
(`-e GROBID_LAYOUT_MAX_BATCH_SIZE=16`), as on a machine of your own.

- **The models are in the image**: the five of *The models*, exported from the Paddle models
  when the image is built, the same way as `grobid-layout export --model all`. A container runs
  PP-DocLayout-L unless told otherwise: `-e GROBID_LAYOUT_MODEL=PP-DocLayoutV3`. One container
  runs one model; for two models, run two containers. A directory of models mounted at `/model`
  replaces those of the image.
- **GPUs**: the GPU images carry the CUDA and cuDNN libraries, so the machine needs only the
  NVIDIA driver and the NVIDIA Container Toolkit. They use every GPU the container is given:
  `--gpus all`, or `--gpus '"device=0,1"'` for some of them.
- **Compose**: `deploy/docker/compose.yaml` has both services.

To build the images from this repository:

```bash
docker build -f deploy/docker/Dockerfile -t grobid-layout .
docker build -f deploy/docker/Dockerfile -t grobid-layout:gpu --build-arg EXTRA=gpu .
docker build -f deploy/docker/Dockerfile -t grobid-layout:gpu-cuda12 --build-arg EXTRA=gpu-cuda12 .
```

`--build-arg MODELS="PP-DocLayout-L PP-DocLayoutV3"` puts only these two models in the image
(PP-DocLayout-L, PP-DocLayoutV3 and PP-DocLayout_plus-L are about 130 MB each, PP-DocLayout-M
23 MB and PP-DocLayout-S 5 MB), and `--build-arg MODELS=""` none, for an image that only runs
with a directory mounted at `/model`.

The images are built by `.github/workflows/docker.yml`, which before publishing them on Docker
Hub starts each of them with each of its models and sends it a PDF: the CPU image on an amd64 and on an arm64
machine, the GPU images on the CPU, the machines of the continuous integration having no GPU.
The same check for an image of yours: `deploy/docker/test_image.sh grobid-layout`.

## Measurements

100 PDFs of PubMed Central articles, 999 pages, sent to `/process` by
`bench/loadtest.py` from a machine in Europe to Modal (us-east), December 2026.

| Deployment | Clients | Pages/s | Documents/s | Latency p50 | p95 |
|---|---|---|---|---|---|
| Modal, 1 container, T4 + 4 cores | 4 | 24.3 | 2.4 | 1.6 s | 2.6 s |
| | 16 | 29.0 | 2.9 | 5.4 s | 7.4 s |
| | 48 | 28.8 | 2.9 | 14.7 s | 22.0 s |
| Modal, 1 container, 4 T4 + 16 cores | 16 | 95.4 | 9.6 | 1.6 s | 2.6 s |
| | 48 | 108.5 | 10.9 | 4.1 s | 5.4 s |
| | 96 | 107.0 | 10.7 | 7.8 s | 13.6 s |
| Modal, 1 container, 8 cores | 32 | 5.6 to 12.3 | 0.6 to 1.2 | | |
| Modal, `cpu` profile as deployed, 10 containers warm | 48 | 53.8 | 5.4 | 6.9 s | 13.6 s |
| same, while scaling from 1 container to 10 | 48 | 28.9 | 2.9 | 8.7 s | 45.3 s |

No request failed in any of these runs. A container answers its first request about 10 seconds
after a cold start.

- **CPU hosts differ**: Modal gave hosts on which a page costs 0.64 s of a core and others on
  which it costs 1.4 s, hence the range. Throughput is the number of cores divided by that.
- **On a T4 the GPU is the limit**: 25 pages/s for the model alone, whatever the batch size
  (1 to 32) and the number of inferences at once (1 to 4). Larger GPUs were not measured.
- **GPUs add up**: in a container with 4 T4, the model alone gave 25.9 pages/s on one GPU, 52.8
  on two and 111.9 on the four. The service on the four did 108 pages/s (the 100 PDFs sent 3
  times per level), each GPU taking a quarter of the pages (2,217 to 2,299 of 9,024).
- **Cost**, from Modal's list prices and these throughputs, for containers kept busy: about
  $0.008 per 1,000 pages on a T4 container, $0.010 to $0.022 on CPU containers.

On the development machine (Xeon E5-2650 v4, 12 cores) the service did 3.1 pages/s at 4, 16 and
64 clients without a failure, but the machine was running other jobs on about 22 of its 24
threads at the time, so this is a floor, not a measure; the Paddle pipeline it replaces did 0.7
pages/s there in the same conditions, one document at a time.

### Same boxes as the Paddle pipeline

`bench/parity.py` compares the service with the Paddle pipeline of lm-inference
(`PaddleDocumentProcessor`, PP-DocLayout-L, 72 dpi):

- raw regions, 50 PDFs (30 life science, 20 chemistry and physics), 584 pages: 6,848 boxes on
  each side, same labels, **6,845 identical** at the whole-point precision of the pipeline; the
  3 others differ by one point in one coordinate, from values that sit on a whole number
  (largest difference before truncation: 0.009 px).
- the other models, 20 PDFs, 187 pages each, same comparison: PP-DocLayout-S 1,803 of 1,803
  boxes identical, PP-DocLayout-M 1,989 of 1,989, PP-DocLayout_plus-L 3,161 of 3,163 (the two
  others, again, one point apart in one coordinate).
- PP-DocLayoutV3, the same 20 PDFs, against PaddleX running the Paddle model: 2,813 boxes in
  the reference, **2,811 identical**. One differs by one pixel (this model's boxes are rounded
  to whole pixels, and the ONNX and Paddle values fall on either side of a half). One is
  missing: PaddleX keeps two overlapping boxes when the polygons it draws from the masks overlap
  less than the boxes do, and the service compares the boxes alone. That happened on 1 page of
  the 187 (a `vision_footnote`, which no typed area uses). The post-processing itself is tested
  against PaddleX's on 60 pages of random boxes (`tests/fixtures/ordered_boxes.json`).
- typed areas, 100 PDFs, 999 pages, against the area files of the pipeline GROBID was
  evaluated with: 97 documents have the same figure and table areas (528 of 533), and all the
  paratext of the pipeline is covered. The 3 others differ by the one rule GROBID's grouper
  adds to the pipeline on purpose (a caption lying inside a figure box is the title of a panel,
  not a caption to split the figure on): with that rule switched off, all 100 are identical.

## Development

```bash
uv sync --extra cpu
uv run pytest            # the model test runs when a model is on the machine
uv run ruff check . && uv run ruff format --check .
```

`grobid_layout/postprocess.py` and `grouping.py` are ports of GROBID's `LayoutBoxFilter` and
`LayoutRegionGrouper` (branch `feature/paddle-layout-jep`), with their tests and fixtures.

| | |
|---|---|
| `grobid_layout/engine.py` | admission, rendering, page queue, inferences |
| `grobid_layout/model.py` | the ONNX model: pre-processing, run, outputs |
| `grobid_layout/api.py`, `cli.py` | HTTP service, command line |
| `grobid_layout/config.py` | settings, and the sizing for each kind of machine |
| `deploy/` | Modal application, Docker image |
| `bench/` | `loadtest.py` (HTTP load), `parity.py` (against Paddle) |

## License

Apache-2.0. PP-DocLayout-L is a PaddlePaddle model, also under Apache-2.0.
