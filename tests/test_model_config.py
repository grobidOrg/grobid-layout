"""The model configuration checks, after GROBID's OnnxLayoutDetectorTest.java."""

import copy

import cv2
import pytest
import yaml

from grobid_layout import model

# the Preprocess section of PP-DocLayout-L's inference.yml (PaddleX 3.4)
PP_DOCLAYOUT_L = yaml.safe_load(
    """
- interp: 2
  keep_ratio: false
  target_size: [640, 640]
  type: Resize
- mean: [0.0, 0.0, 0.0]
  norm_type: none
  std: [1.0, 1.0, 1.0]
  type: NormalizeImage
- type: Permute
"""
)


def steps(**changes):
    result = copy.deepcopy(PP_DOCLAYOUT_L)
    for key, value in changes.items():
        for step in result:
            if key in step:
                step[key] = value
    return result


def test_pp_doclayout_l_preprocessing_accepted():
    height, width, interpolation, alpha, beta = model.check_preprocessing(PP_DOCLAYOUT_L)
    assert (height, width) == (640, 640)
    assert interpolation == cv2.INTER_CUBIC
    assert alpha == (1 / 255, 1 / 255, 1 / 255)
    assert all(b == 0 for b in beta)


def test_target_size_is_height_then_width():
    height, width, *_ = model.check_preprocessing(steps(target_size=[480, 640]))
    assert (height, width) == (480, 640)


def test_kept_aspect_ratio_refused():
    with pytest.raises(model.ModelError):
        model.check_preprocessing(steps(keep_ratio=True))


def test_mean_std_normalisation_follows_paddlex():
    # PP-DocLayout-S and -M: ImageNet mean and std, after the scaling to [0, 1]
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    normalise = {"type": "NormalizeImage", "is_scale": True, "mean": mean, "std": std}
    *_, alpha, beta = model.check_preprocessing([PP_DOCLAYOUT_L[0], normalise, PP_DOCLAYOUT_L[2]])
    assert alpha == tuple(1 / 255 / s for s in std)
    assert beta == tuple(-m / s for m, s in zip(mean, std))


def test_unknown_step_refused():
    with pytest.raises(model.ModelError):
        model.check_preprocessing([*PP_DOCLAYOUT_L, {"type": "Pad"}])


def test_missing_step_refused():
    with pytest.raises(model.ModelError):
        model.check_preprocessing(PP_DOCLAYOUT_L[:2])


def test_config_read_from_inference_yml(tmp_path):
    (tmp_path / "inference.yml").write_text(
        yaml.safe_dump(
            {
                "draw_threshold": 0.4,
                "Global": {"model_name": "PP-DocLayout-L"},
                "Preprocess": PP_DOCLAYOUT_L,
                "label_list": ["paragraph_title", "image", "text"],
            }
        )
    )
    config = model.load_config(tmp_path / "inference.yml")
    assert config.name == "PP-DocLayout-L"
    assert config.labels == ("paragraph_title", "image", "text")
    assert config.image_class == 1
    assert config.default_threshold == 0.4
    assert (config.input_height, config.input_width) == (640, 640)


def test_config_without_labels_refused(tmp_path):
    (tmp_path / "inference.yml").write_text(yaml.safe_dump({"Preprocess": PP_DOCLAYOUT_L}))
    with pytest.raises(model.ModelError, match="label_list"):
        model.load_config(tmp_path / "inference.yml")


def test_missing_onnx_model_explains_how_to_get_it(tmp_path):
    (tmp_path / "inference.yml").write_text("label_list: [text]\n")
    with pytest.raises(model.ModelError, match="fetch-model"):
        model.LayoutModel(tmp_path, device="cpu")
