"""Get PaddleX layout models (PP-DocLayout) as ONNX: exported from the Paddle model, or
downloaded when PaddlePaddle publishes the ONNX model itself.

For each model the output directory receives the two files the service reads: inference.yml
(labels, pre-processing, default threshold) and inference.onnx. With --model all, the five
models (PP-DocLayout-S, -M, -L, PP-DocLayoutV3 and PP-DocLayout_plus-L) go each to a
subdirectory of its name: one directory, or one Hugging Face repository, that the service takes
any of them from (--model-dir DIR --model PP-DocLayout-S).

PP-DocLayoutV3 is downloaded: Paddle2ONNX does not convert it (unsupported operators, at any
opset), and PaddlePaddle publishes its ONNX model (PaddlePaddle/PP-DocLayoutV3_onnx). That
needs no more than the service has:

    grobid-layout export --model PP-DocLayoutV3 --output DIR

The others are exported, which needs Paddle; the service does not. The packages are pinned in
export-requirements.txt, at the versions whose export was checked against PaddleX. With uv, in
an environment of its own (Python 3.12, one that uv manages: the packages of a conda or system
Python would otherwise be mixed with the pinned ones):

    uv run --no-project --managed-python --python 3.12 --with-requirements export-requirements.txt \\
        python grobid_layout/export.py --model all --output DIR

or, with those packages installed next to the service: grobid-layout export [--model all]

The conversion is the one PaddleX runs for its ONNX Runtime backend (Paddle2ONNX, opset 7): the
ONNX model gives the same boxes as the Paddle one. Same recipe as GROBID's
grobid-home/scripts/export_layout_model.py.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile

# Hugging Face revisions of the PaddlePaddle/<model> repositories the service was checked with,
# and the structure of their export (see structure())
REVISIONS = {
    "PP-DocLayout-S": "8ac289e66575bb9bba6e15c53719d8b15cc9b3b2",
    "PP-DocLayout-M": "7dbfcce3154a55776dc71ca026a4a2a8388dad8d",
    "PP-DocLayout-L": "ca760c3336d922ee63cdbff85003181222e3911c",
    "PP-DocLayout_plus-L": "aa52b8528c84f9b1a34ac3a88fe0e576edb9d11d",
}
# The models PaddlePaddle publishes as ONNX: repository, revision and SHA-256 of inference.onnx
PUBLISHED = {
    "PP-DocLayoutV3": (
        "PaddlePaddle/PP-DocLayoutV3_onnx",
        "46bbdf188bb0a772c08aed74882ce7e51a8f1ea6",
        "45bf71750b00739a41fc209f132eb104a4d6b5bb29483c9078164d8b87cf28ba",
    ),
}
# What --model all gives: the models GROBID was evaluated with, then PP-DocLayout_plus-L
MODELS = ["PP-DocLayout-S", "PP-DocLayout-M", "PP-DocLayout-L", "PP-DocLayoutV3", "PP-DocLayout_plus-L"]
STRUCTURES = {
    ("PP-DocLayout-S", REVISIONS["PP-DocLayout-S"]): (
        "7080e1a326cdb725fca3e92475fe6092e39a946aaf4edb0d774fe54aef0cb2b5"
    ),
    ("PP-DocLayout-M", REVISIONS["PP-DocLayout-M"]): (
        "689a6eb639cc6b4e4ae98806173efc3dfc295d5058664e25eb3db7b8e8262e06"
    ),
    ("PP-DocLayout-L", REVISIONS["PP-DocLayout-L"]): (
        "cca0172a97a7fe19c5dde0849cc63d6163a3ca8f18102776c2fb05b38ba34e28"
    ),
    ("PP-DocLayout_plus-L", REVISIONS["PP-DocLayout_plus-L"]): (
        "212594ac581ce6f6f8066e4e7f95bd02892093bc1e5647b3aa0eba5eb9b55e7c"
    ),
}
ALL = "all"

FILES = ["inference.json", "inference.pdiparams", "inference.yml"]
ONNX_FILES = ["inference.onnx", "inference.yml"]


def structure(onnx_file: str) -> str:
    """Digest of the graph of an ONNX model: its nodes, in order, with their inputs and outputs,
    and the names, types and shapes of its weights, not their values.

    Paddle2ONNX folds the constants of the graph with Polygraphy and, when that fails, only logs
    a warning and writes the model unfolded: the digest tells the two apart. Weight values are
    left out because folding may round differently from one CPU architecture to another.
    """
    import onnx  # noqa: PLC0415

    model = onnx.load(onnx_file)
    digest = hashlib.sha256()
    for node in model.graph.node:
        digest.update(f"{node.op_type}|{','.join(node.input)}|{','.join(node.output)}\n".encode())
    for weight in sorted(model.graph.initializer, key=lambda w: w.name):
        digest.update(f"{weight.name}|{weight.data_type}|{','.join(map(str, weight.dims))}\n".encode())
    return digest.hexdigest()


def export(model: str, revision: str | None, output: str) -> int:
    """Export a model to the output directory, or with "all" every model to a subdirectory."""
    if model == ALL:
        if revision:
            print("--revision is that of one model: not with --model all", file=sys.stderr)
            return 2
        codes = [export(name, None, os.path.join(output, name)) for name in MODELS]
        return max(codes)
    if model in PUBLISHED:
        return fetch_published(model, revision, output)
    revision = revision or REVISIONS.get(model)
    if revision is None:
        print(f"No checked revision for {model}: give one with --revision", file=sys.stderr)
        return 2
    output = os.path.abspath(output)
    try:
        import paddle2onnx  # noqa: PLC0415
        from huggingface_hub import snapshot_download  # noqa: PLC0415
    except ImportError as e:
        print(
            f"The export needs the packages of export-requirements.txt ({e}): see the top of "
            "grobid_layout/export.py",
            file=sys.stderr,
        )
        return 2

    with tempfile.TemporaryDirectory() as download:
        snapshot_download(
            repo_id=f"PaddlePaddle/{model}", revision=revision, allow_patterns=FILES, local_dir=download
        )
        missing = [f for f in FILES if not os.path.isfile(os.path.join(download, f))]
        if missing:
            print(f"PaddlePaddle/{model}@{revision} has no {', '.join(missing)}", file=sys.stderr)
            return 1

        os.makedirs(output, exist_ok=True)
        target = os.path.join(output, "inference.onnx")
        partial = target + ".partial"
        # written aside then renamed, so that an interrupted export never leaves a truncated model
        paddle2onnx.export(
            os.path.join(download, "inference.json"),
            os.path.join(download, "inference.pdiparams"),
            partial,
            opset_version=7,
        )
        expected = STRUCTURES.get((model, revision))
        found = structure(partial)
        if expected is not None and found != expected:
            os.remove(partial)
            print(
                f"The export of {model}@{revision} is not the checked one (graph {found}, expected "
                f"{expected}): see the warnings of Paddle2ONNX above, and install the packages of "
                "export-requirements.txt",
                file=sys.stderr,
            )
            return 1
        os.replace(partial, target)
        shutil.copyfile(os.path.join(download, "inference.yml"), os.path.join(output, "inference.yml"))

    checked = "the checked graph" if expected is not None else f"graph {found}, not checked"
    print(f"{model}@{revision} exported to {output} ({checked})")
    return 0


def fetch_published(model: str, revision: str | None, output: str) -> int:
    """Download a model PaddlePaddle publishes as ONNX to the output directory."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    repository, checked_revision, checked_digest = PUBLISHED[model]
    revision = revision or checked_revision
    output = os.path.abspath(output)
    with tempfile.TemporaryDirectory() as directory:
        snapshot_download(
            repo_id=repository, revision=revision, allow_patterns=ONNX_FILES, local_dir=directory
        )
        missing = [f for f in ONNX_FILES if not os.path.isfile(os.path.join(directory, f))]
        if missing:
            print(f"{repository}@{revision} has no {', '.join(missing)}", file=sys.stderr)
            return 1
        digest = hashlib.sha256()
        with open(os.path.join(directory, "inference.onnx"), "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        found = digest.hexdigest()
        if revision == checked_revision and found != checked_digest:
            print(
                f"inference.onnx of {repository}@{revision} is not the checked one (SHA-256 {found}, "
                f"expected {checked_digest})",
                file=sys.stderr,
            )
            return 1
        os.makedirs(output, exist_ok=True)
        for name in ONNX_FILES:
            partial = os.path.join(output, name + ".partial")
            shutil.copyfile(os.path.join(directory, name), partial)
            os.replace(partial, os.path.join(output, name))

    checked = "the checked file" if revision == checked_revision else f"SHA-256 {found}, not checked"
    print(f"{model} downloaded from {repository}@{revision} to {output} ({checked})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        default="PP-DocLayout-L",
        help=f"PaddleX model name (default PP-DocLayout-L), or {ALL} for {', '.join(MODELS)}",
    )
    parser.add_argument(
        "--revision",
        help="Hugging Face revision of the repository of the model (default: the checked one)",
    )
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    return export(args.model, args.revision, args.output)


if __name__ == "__main__":
    sys.exit(main())
