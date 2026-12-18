"""Where the model is looked for: a directory of one model, or of several."""

import pytest

from grobid_layout import model_store
from grobid_layout.config import Settings
from grobid_layout.model import ModelError


def put_model(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name in model_store.MODEL_FILES:
        (directory / name).write_bytes(b"")
    return directory


def test_a_directory_with_the_files_of_one_model(tmp_path):
    put_model(tmp_path)
    assert model_store.resolve(Settings(model_dir=str(tmp_path))) == tmp_path


def test_a_directory_with_several_models(tmp_path):
    small = put_model(tmp_path / "PP-DocLayout-S")
    large = put_model(tmp_path / "PP-DocLayout-L")
    assert model_store.resolve(Settings(model_dir=str(tmp_path))) == large
    assert model_store.resolve(Settings(model_dir=str(tmp_path), model="PP-DocLayout-S")) == small
    with pytest.raises(ModelError, match="PP-DocLayout-M"):
        model_store.resolve(Settings(model_dir=str(tmp_path), model="PP-DocLayout-M"))


def test_the_cache_is_used_when_nothing_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv("GROBID_LAYOUT_CACHE", str(tmp_path))
    with pytest.raises(ModelError, match="grobid-layout export"):
        model_store.resolve(Settings())
    cached = put_model(tmp_path / "models" / "PP-DocLayout-L")
    assert model_store.resolve(Settings()) == cached
    # a repository named in the settings wins over the cache
    assert model_store.local_directory(Settings(model_repo="org/name")) is None
    assert model_store.repository(Settings(model_repo="org/name", model_revision="abc")) == (
        "org/name",
        "abc",
    )


def test_available_models(tmp_path, monkeypatch):
    for name in ("PP-DocLayoutV3", "PP-DocLayout-L"):
        (tmp_path / name).mkdir()
        for file in model_store.MODEL_FILES:
            (tmp_path / name / file).write_bytes(b"")
    (tmp_path / "half").mkdir()
    (tmp_path / "half" / model_store.MODEL_FILES[0]).write_bytes(b"")
    assert model_store.available_models(Settings(model_dir=str(tmp_path))) == [
        "PP-DocLayout-L",
        "PP-DocLayoutV3",
    ]
    # without a model directory: those of the cache
    monkeypatch.setenv("GROBID_LAYOUT_CACHE", str(tmp_path / "cache"))
    assert model_store.available_models(Settings()) == []
    (tmp_path / "cache" / "models").mkdir(parents=True)
    (tmp_path / "PP-DocLayout-L").rename(tmp_path / "cache" / "models" / "PP-DocLayout-L")
    assert model_store.available_models(Settings()) == ["PP-DocLayout-L"]
