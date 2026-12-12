# syntax=docker/dockerfile:1
# The layout service, for a CPU (amd64, arm64) or an NVIDIA GPU (amd64, arm64):
#
#   docker build -f deploy/docker/Dockerfile -t grobid-layout .
#   docker build -f deploy/docker/Dockerfile -t grobid-layout:gpu --build-arg EXTRA=gpu .
#
#   docker run --rm -p 8080:8080 -v /path/to/model:/model:ro grobid-layout
#   docker run --rm -p 8080:8080 -v /path/to/model:/model:ro --gpus all grobid-layout:gpu
#
# The GPU image carries the CUDA and cuDNN libraries as Python wheels: the host only needs the
# NVIDIA driver and the NVIDIA Container Toolkit. ONNX Runtime 1.27 and later is built for
# CUDA 13, which needs a recent driver (see the README).
#
# The models (see "The models" in the README) are a directory mounted at /model: the two files
# of a model, or one subdirectory per model. To have it in the image instead, build with the Hugging Face repository
# of an export: --build-arg MODEL_REPO=ORG/NAME [--build-arg MODEL_REVISION=REV].
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

# poppler renders the pages; the fonts are those the model was evaluated with: a page that does
# not embed its fonts is drawn with them, and other fonts move some boxes
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils fonts-urw-base35 poppler-data \
    && rm -rf /var/lib/apt/lists/*

# cpu or gpu: ONNX Runtime for the CPU, or for CUDA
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

# the model, when a repository is given: otherwise /model is where one is mounted
ARG MODEL_REPO=""
ARG MODEL_REVISION=""
RUN mkdir -p /model /opt/grobid-layout/cache \
    && if [ -n "${MODEL_REPO}" ]; then \
         GROBID_LAYOUT_MODEL_REPO="${MODEL_REPO}" GROBID_LAYOUT_MODEL_REVISION="${MODEL_REVISION}" \
           grobid-layout fetch-model > /opt/grobid-layout/model-dir \
         && cp -L "$(cat /opt/grobid-layout/model-dir)"/inference.onnx "$(cat /opt/grobid-layout/model-dir)"/inference.yml /model/ \
         && rm -rf /opt/grobid-layout/hf /opt/grobid-layout/model-dir; \
       fi

RUN useradd --create-home --uid 10001 layout && chown -R layout /opt/grobid-layout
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
