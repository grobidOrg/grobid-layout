"""Where the files of the layout model come from: a directory, the Hugging Face Hub, or the
cache `grobid-layout export` writes to."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .config import Settings
from .model import CONFIG_FILE, MODEL_FILE, ModelError

logger = logging.getLogger(__name__)

MODEL_FILES = (MODEL_FILE, CONFIG_FILE)

# Hugging Face repository and revision of the ONNX export of each model, for the settings that
# name neither a directory nor a repository
DEFAULT_REPOS: dict[str, tuple[str, str]] = {}


def cache_dir() -> Path:
    """Directory of the files the service keeps: GROBID_LAYOUT_CACHE, or ~/.cache/grobid-layout."""
    configured = os.environ.get("GROBID_LAYOUT_CACHE")
    if configured:
        return Path(configured)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "grobid-layout"


def local_model_dir(model: str) -> Path:
    """Where `grobid-layout export` puts a model and where the service looks for it."""
    return cache_dir() / "models" / model


def has_model(directory: Path) -> bool:
    return all((directory / name).is_file() for name in MODEL_FILES)


def local_directory(settings: Settings) -> Path | None:
    """The directory of the model when it is on this machine: the one of the settings, or the
    cache when the settings name no repository. None when the model comes from the Hub."""
    if settings.model_dir:
        directory = Path(settings.model_dir).expanduser()
        found = _in_directory(directory, settings.model)
        if found is None:
            raise ModelError(
                f"The model directory {directory} needs {' and '.join(MODEL_FILES)}, in itself or "
                f"in its subdirectory {settings.model}"
            )
        return found
    if not settings.model_repo and has_model(local_model_dir(settings.model)):
        return local_model_dir(settings.model)
    return None


def available_models(settings: Settings) -> list[str]:
    """The models found on this machine, where the service looks for them: the subdirectories
    of the model directory of the settings, or of the cache. To run another one of them, the
    service is started with its name (--model)."""
    root = Path(settings.model_dir).expanduser() if settings.model_dir else cache_dir() / "models"
    try:
        return sorted(entry.name for entry in root.iterdir() if has_model(entry))
    except OSError:
        return []


def repository(settings: Settings) -> tuple[str, str | None]:
    """Hugging Face repository and revision the model is downloaded from."""
    if settings.model_repo:
        return settings.model_repo, settings.model_revision or None
    if settings.model not in DEFAULT_REPOS:
        raise ModelError(
            f"No ONNX export of {settings.model} to use: give its directory (--model-dir), its "
            f"Hugging Face repository (--model-repo), or make one with `grobid-layout export "
            f"--model {settings.model}`, which writes it to {local_model_dir(settings.model)}"
        )
    repo, revision = DEFAULT_REPOS[settings.model]
    return repo, settings.model_revision or revision


def _in_directory(directory: Path, model: str) -> Path | None:
    """The directory of a model in one that holds either its files or, for several models,
    a subdirectory for each."""
    if has_model(directory / model):
        return directory / model
    return directory if has_model(directory) else None


def resolve(settings: Settings) -> Path:
    """The directory holding inference.onnx and inference.yml, downloading them if needed."""
    directory = local_directory(settings)
    if directory is not None:
        return directory
    return download(*repository(settings), model=settings.model)


def download(repo: str, revision: str | None = None, model: str = "") -> Path:
    """The files of the model from the Hugging Face Hub, kept in its cache. The repository
    holds them at its root or, when it has several models, in a subdirectory named after each:
    only those of the model are downloaded."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    patterns = list(MODEL_FILES) + ([f"{model}/{name}" for name in MODEL_FILES] if model else [])
    try:
        root = Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=patterns))
    except Exception as e:
        raise ModelError(f"Could not download the layout model {repo}@{revision or 'main'}: {e}") from e
    directory = _in_directory(root, model)
    if directory is None:
        raise ModelError(
            f"{repo}@{revision or 'main'} has no {' and '.join(MODEL_FILES)}, at its root or in {model}/"
        )
    logger.info("Layout model %s@%s in %s", repo, revision or "main", directory)
    return directory
