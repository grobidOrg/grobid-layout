# syntax=docker/dockerfile:1
# The layout service, for a CPU (amd64, arm64) or an NVIDIA GPU (amd64):
#
#   docker build -f deploy/docker/Dockerfile -t grobid-layout .
#   docker build -f deploy/docker/Dockerfile -t grobid-layout:gpu --build-arg EXTRA=gpu .
#   docker build -f deploy/docker/Dockerfile -t grobid-layout:gpu-cuda12 --build-arg EXTRA=gpu-cuda12 .
#
#   docker run --rm -p 8080:8080 grobid-layout
#   docker run --rm -p 8080:8080 --gpus all grobid-layout:gpu
#
# The image holds the five models (see "The models" in the README): the build gets them as
# `grobid-layout export --model all` does, exporting the Paddle models to ONNX. A container
# runs PP-DocLayout-L, or the one GROBID_LAYOUT_MODEL names:
#
#   docker run --rm -p 8080:8080 -e GROBID_LAYOUT_MODEL=PP-DocLayoutV3 grobid-layout
#
# For a smaller image, with fewer models (PP-DocLayout-L, PP-DocLayoutV3 and
# PP-DocLayout_plus-L are about 130 MB each, PP-DocLayout-M 23 MB and PP-DocLayout-S 5 MB):
#
#   --build-arg MODELS="PP-DocLayout-L PP-DocLayoutV3"  these ones
#   --build-arg MODELS=""                               none: the models are a directory
#                                                       mounted at /model
#
# A directory mounted at /model, with the two files of a model or one subdirectory per model,
# replaces the models of the image.
#
# The GPU images carry the CUDA and cuDNN libraries as Python wheels: the host only needs the
# NVIDIA driver and the NVIDIA Container Toolkit. EXTRA=gpu is CUDA 13, for GPUs from Turing (T4)
# on with driver 580 or later; EXTRA=gpu-cuda12 is CUDA 12, for the V100 and older drivers (see
# "Devices" in the README).

# -- the models: exported on the machine that builds, whatever the platform of the image (an
# ONNX file is the same for all), with packages that do not go into the image
FROM --platform=$BUILDPLATFORM python:3.12-slim-bookworm AS models

ARG MODELS="all"
WORKDIR /export
COPY export-requirements.txt grobid_layout/export.py ./
RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir -p /models \
    && if [ -n "${MODELS}" ]; then \
         apt-get update \
         && apt-get install -y --no-install-recommends libgomp1 \
         && rm -rf /var/lib/apt/lists/* \
         && pip install --root-user-action=ignore -r export-requirements.txt \
         && for model in $(echo "${MODELS}" | tr ',' ' '); do \
              if [ "${model}" = all ]; then \
                python export.py --model all --output /models || exit 1; \
              else \
                python export.py --model "${model}" --output "/models/${model}" || exit 1; \
              fi; \
            done \
         && find /models -type f -exec chmod 644 {} + ; \
       fi

# -- the service
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

# poppler renders the pages; the fonts are those the model was evaluated with: a page that does
# not embed its fonts is drawn with them, and other fonts move some boxes
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils fonts-urw-base35 poppler-data \
    && rm -rf /var/lib/apt/lists/*

# cpu, gpu or gpu-cuda12: ONNX Runtime for the CPU, for CUDA 13 or for CUDA 12
ARG EXTRA=cpu
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/grobid-layout/hf \
    GROBID_LAYOUT_CACHE=/opt/grobid-layout/cache

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra ${EXTRA}
COPY grobid_layout grobid_layout
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra ${EXTRA}

# one subdirectory per model of the build; a directory mounted here replaces them
COPY --from=models /models /model

RUN mkdir -p /opt/grobid-layout/cache /opt/grobid-layout/hf \
    && useradd --create-home --uid 10001 layout \
    && chown -R layout /opt/grobid-layout
USER layout

ENV GROBID_LAYOUT_MODEL_DIR=/model \
    GROBID_LAYOUT_HOST=0.0.0.0 \
    GROBID_LAYOUT_PORT=8080
EXPOSE 8080

# /health answers as soon as the server is up, /ready once the model is loaded
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=4 \
    CMD python -c "import urllib.request as r; r.urlopen('http://127.0.0.1:8080/ready', timeout=4)"

ENTRYPOINT ["grobid-layout"]
CMD ["serve"]
