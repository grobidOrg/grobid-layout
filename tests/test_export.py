"""The models PaddlePaddle publishes as ONNX are downloaded, and checked."""

import hashlib

import huggingface_hub
import pytest

from grobid_layout import export

MODEL = "PP-DocLayoutV3"
CONTENT = b"an ONNX model"


@pytest.fixture
def hub(monkeypatch):
    """A Hugging Face Hub that serves CONTENT as inference.onnx, and records what is asked."""
    asked = {}

    def snapshot_download(repo_id, revision, allow_patterns, local_dir):
        asked.update(repo_id=repo_id, revision=revision, files=list(allow_patterns))
        for name in allow_patterns:
            with open(f"{local_dir}/{name}", "wb") as f:
                f.write(CONTENT if name == "inference.onnx" else b"label_list: [text]\n")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return asked


def test_every_model_has_a_source():
    assert set(export.MODELS) == set(export.REVISIONS) | set(export.PUBLISHED)
    assert not set(export.REVISIONS) & set(export.PUBLISHED)


def test_published_model_is_downloaded_at_the_checked_revision(hub, tmp_path, monkeypatch):
    repository, revision, _ = export.PUBLISHED[MODEL]
    monkeypatch.setitem(export.PUBLISHED, MODEL, (repository, revision, hashlib.sha256(CONTENT).hexdigest()))
    assert export.export(MODEL, None, str(tmp_path / "out")) == 0
    assert hub == {"repo_id": repository, "revision": revision, "files": ["inference.onnx", "inference.yml"]}
    assert (tmp_path / "out" / "inference.onnx").read_bytes() == CONTENT
    assert (tmp_path / "out" / "inference.yml").is_file()


def test_published_model_refused_when_it_is_not_the_checked_file(hub, tmp_path, capsys):
    assert export.export(MODEL, None, str(tmp_path / "out")) == 1
    assert "not the checked one" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_another_revision_of_a_published_model_is_taken_unchecked(hub, tmp_path, capsys):
    assert export.export(MODEL, "main", str(tmp_path / "out")) == 0
    assert hub["revision"] == "main"
    assert "not checked" in capsys.readouterr().out
    assert (tmp_path / "out" / "inference.onnx").read_bytes() == CONTENT


def test_all_models_have_no_single_revision(tmp_path, capsys):
    assert export.export(export.ALL, "main", str(tmp_path)) == 2
    assert "--revision" in capsys.readouterr().err
