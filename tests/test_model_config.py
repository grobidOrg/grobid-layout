"""The model configuration checks, after GROBID's OnnxLayoutDetectorTest.java."""

import copy

import cv2
import pytest
import yaml

from grobid_layout import hardware, model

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


class FakeSession:
    def __init__(self, providers):
        self.providers = providers

    def get_providers(self):
        return self.providers


@pytest.fixture
def old_gpu(monkeypatch):
    """A machine whose GPU the CUDA of ONNX Runtime does not take: a session on it fails as
    one did on a GTX 1080 Ti with CUDA 13. Gives the providers of the sessions asked for."""
    ort = pytest.importorskip("onnxruntime")
    asked = []

    def session(path, sess_options=None, providers=None):
        names = hardware.provider_names(providers)
        asked.append(names)
        if names[0] == hardware.CUDA_PROVIDER:
            raise RuntimeError(
                "[ONNXRuntimeError] : 1 : FAIL : onnxruntime::CudaCall(...) CUBLAS failure 8: the function "
                "requires an architectural feature absent from the device ; GPU=0 ; expr=cublasCreate();"
            )
        return FakeSession(names)

    monkeypatch.setattr(ort, "InferenceSession", session)
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: [hardware.CUDA_PROVIDER, hardware.CPU_PROVIDER]
    )
    monkeypatch.setattr(hardware, "nvidia_gpu_visible", lambda *a, **k: True)
    return asked


def test_cuda_on_a_gpu_too_old_is_an_error_that_says_so(old_gpu):
    with pytest.raises(hardware.DeviceError, match="GPU 0: the GPU is too old.*latest-gpu-cuda12") as error:
        model.LayoutModel._create_session("inference.onnx", "cuda", None, 1, None)
    assert "CudaCall" not in str(error.value)


def test_auto_on_a_gpu_too_old_takes_the_cpu(old_gpu, caplog):
    with caplog.at_level("WARNING"):
        session, device = model.LayoutModel._create_session("inference.onnx", "auto", None, 1, None)
    assert device == hardware.CPU
    assert session.get_providers() == [hardware.CPU_PROVIDER]
    assert old_gpu == [[hardware.CUDA_PROVIDER, hardware.CPU_PROVIDER], [hardware.CPU_PROVIDER]]
    assert "too old" in caplog.text and "runs on the CPU" in caplog.text


def test_auto_does_not_fall_back_for_the_other_gpus(old_gpu):
    """The sessions of the GPUs after the first: one that cannot be used is left out, not
    replaced by a second session on the CPU."""
    with pytest.raises(hardware.DeviceError, match="too old"):
        model.LayoutModel._create_session("inference.onnx", "auto", None, 1, None, gpu=1, fall_back=False)
