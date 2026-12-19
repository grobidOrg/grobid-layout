"""A PP-DocLayout model exported to ONNX, run with ONNX Runtime.

It reproduces what PaddleX does around the model: page images resized to the model input with
OpenCV (bicubic for PP-DocLayout), scaled and normalised as inference.yml says, then PaddleX's
post-processing of the boxes (see postprocess.py). The same steps as GROBID's
OnnxLayoutDetector.java. PP-DocLayoutV3 also gives a reading order, which its post-processing
uses, and a mask per box, which is not used.

The model directory holds the PaddleX export: inference.yml (labels, pre-processing, default
threshold) and inference.onnx. One ONNX Runtime session serves every request: its run() can be
called from several threads at once, all sharing one copy of the weights. With several NVIDIA
GPUs there is one session per GPU, each with its copy.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from . import hardware
from .postprocess import filter_boxes, filter_ordered_boxes

logger = logging.getLogger(__name__)

MODEL_FILE = "inference.onnx"
CONFIG_FILE = "inference.yml"
INPUT_IMAGE = "image"
INPUT_SHAPE = "im_shape"
INPUT_SCALE = "scale_factor"

# The models whose boxes were compared with PaddleX's on the same pages
VERIFIED_MODELS = frozenset(
    {"PP-DocLayout-S", "PP-DocLayout-M", "PP-DocLayout-L", "PP-DocLayout_plus-L", "PP-DocLayoutV3"}
)
# Columns of a box: class, score, x1, y1, x2, y2, then for PP-DocLayoutV3 its reading order
BOX_COLUMNS = 6
ORDERED_BOX_COLUMNS = 7

# PaddleX's `interp` of the Resize step, to OpenCV
_INTERPOLATIONS = {
    0: cv2.INTER_NEAREST,
    1: cv2.INTER_LINEAR,
    2: cv2.INTER_CUBIC,
    3: cv2.INTER_AREA,
    4: cv2.INTER_LANCZOS4,
}


class ModelError(RuntimeError):
    """The model cannot be loaded or run."""


@dataclass(frozen=True)
class ModelConfig:
    """What PaddleX's inference.yml says about the model."""

    name: str
    labels: tuple[str, ...]
    default_threshold: float
    input_height: int
    input_width: int
    interpolation: int
    # pixel * alpha + beta, per channel (PaddleX's Normalize)
    alpha: tuple[float, float, float]
    beta: tuple[float, float, float]

    @property
    def image_class(self) -> int:
        return self.labels.index("image") if "image" in self.labels else -1


@dataclass(frozen=True)
class PreparedPage:
    """A page ready for the model: resized to its input, still 8-bit RGB, with its own size."""

    image: np.ndarray
    width: int
    height: int


def load_config(path: Path) -> ModelConfig:
    try:
        with open(path, encoding="utf-8") as f:
            yml = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ModelError(f"Unreadable layout model configuration {path}: {e}") from e
    labels = tuple(str(label) for label in yml.get("label_list") or ())
    if not labels:
        raise ModelError(f"No label_list in {path}")
    height, width, interpolation, alpha, beta = check_preprocessing(yml.get("Preprocess") or [], path)
    return ModelConfig(
        name=str((yml.get("Global") or {}).get("model_name") or path.parent.name),
        labels=labels,
        default_threshold=float(yml.get("draw_threshold", 0.5)),
        input_height=height,
        input_width=width,
        interpolation=interpolation,
        alpha=alpha,
        beta=beta,
    )


def check_preprocessing(steps: list[dict[str, Any]], source: Any = "inference.yml"):
    """The pre-processing this module implements: Resize to a fixed size, aspect ratio not
    kept; NormalizeImage; Permute to channels first. Anything else in the model configuration
    is refused rather than run differently.

    Returns the input height and width, the OpenCV interpolation, and the per-channel alpha and
    beta of the normalisation.
    """
    types = [step.get("type") for step in steps]
    if types != ["Resize", "NormalizeImage", "Permute"]:
        raise ModelError(
            f"Unsupported pre-processing {types} in {source}: expected Resize, NormalizeImage, Permute"
        )
    resize, normalize, _ = steps

    target = resize.get("target_size")
    interp = resize.get("interp", 2)
    if (
        not isinstance(target, (list, tuple))
        or len(target) != 2
        or resize.get("keep_ratio", False)
        or interp not in _INTERPOLATIONS
    ):
        raise ModelError(f"Unsupported pre-processing step {resize} in {source}")
    # PaddleX's target_size is [height, width]
    height, width = int(target[0]), int(target[1])

    # as PaddleX builds its Normalize: no norm_type, or "none", is a mean/std normalisation
    scale = 1.0 / 255.0 if normalize.get("is_scale", True) else 1.0
    mean = normalize.get("mean", [0.485, 0.456, 0.406])
    std = normalize.get("std", [0.229, 0.224, 0.225])
    if normalize.get("norm_type") not in (None, "none", "mean_std"):
        mean, std = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    if len(mean) != 3 or len(std) != 3 or any(float(s) == 0 for s in std):
        raise ModelError(f"Unsupported pre-processing step {normalize} in {source}")
    alpha = tuple(scale / float(s) for s in std)
    beta = tuple(-float(m) / float(s) for m, s in zip(mean, std))
    return height, width, _INTERPOLATIONS[interp], alpha, beta


class LayoutModel:
    """The ONNX Runtime sessions of a layout model, one per GPU and one otherwise, and the
    processing around them."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = hardware.AUTO,
        raw_providers: list[str] | None = None,
        intra_op_threads: int = 0,
        threshold: float = 0.0,
        dpi: int = 72,
        cache_dir: str | None = None,
    ):
        """
        device: "auto", "cpu", "cuda", "cuda:0,2" or "coreml", see hardware.select_providers.
        intra_op_threads: threads of each inference, 0 for ONNX Runtime's default (one per
        physical core). threshold: detection score threshold, 0 keeps the default of the model.
        dpi: resolution the pages are rendered at, to bring the boxes back to points.
        """
        model_dir = Path(model_dir)
        onnx_file = model_dir / MODEL_FILE
        config_file = model_dir / CONFIG_FILE
        if not onnx_file.is_file() or not config_file.is_file():
            raise ModelError(
                f"The layout model directory {model_dir} needs {MODEL_FILE} and {CONFIG_FILE}: "
                "see `grobid-layout fetch-model` and `grobid-layout export`"
            )
        self.config = load_config(config_file)
        self.model_dir = model_dir
        self.threshold = threshold if threshold > 0 else self.config.default_threshold
        self.dpi = dpi
        self._scale = 72.0 / dpi
        self._alpha = np.asarray(self.config.alpha, dtype=np.float32)
        self._beta = np.asarray(self.config.beta, dtype=np.float32)
        self._normalise_offset = bool(np.any(self._beta != 0))

        begin = time.perf_counter()
        gpus, named = hardware.cuda_devices(device, hardware.nvidia_gpu_count())
        self.session, self.device = self._create_session(
            onnx_file, device, raw_providers, intra_op_threads, cache_dir, gpus[0]
        )
        #: one session per GPU, a single one on any other device
        self.sessions = [self.session]
        #: the GPUs of the sessions, as CUDA numbers them; empty on any other device
        self.gpus: list[int] = []
        if self.device == hardware.CUDA:
            self.gpus = [gpus[0]]
            for gpu in gpus[1:]:
                try:
                    session, _ = self._create_session(
                        onnx_file, device, raw_providers, intra_op_threads, cache_dir, gpu, fall_back=False
                    )
                except (ModelError, hardware.DeviceError) as e:
                    if named:
                        raise
                    # counted from the device nodes, which CUDA may not all take
                    logger.warning("GPU %d cannot be used and is left out: %s", gpu, e)
                    continue
                self.sessions.append(session)
                self.gpus.append(gpu)
        self.providers = self.session.get_providers()
        self._inputs = [i.name for i in self.session.get_inputs()]
        # the batch size of the graph when it is fixed (PP-DocLayout-S and -M: 1), else 0
        batch = next(i.shape[0] for i in self.session.get_inputs() if i.name == INPUT_IMAGE)
        self.fixed_batch = batch if isinstance(batch, int) and batch > 0 else 0
        outputs = self.session.get_outputs()
        columns = outputs[0].shape[-1] if outputs and outputs[0].shape else None
        if (
            INPUT_IMAGE not in self._inputs
            or len(outputs) not in (2, 3)
            or columns not in (BOX_COLUMNS, ORDERED_BOX_COLUMNS)
        ):
            raise ModelError(
                f"Unexpected layout model {onnx_file}: inputs {self._inputs}, {len(outputs)} outputs, "
                f"boxes of {columns} values; expected an input {INPUT_IMAGE} and the outputs boxes "
                f"(of {BOX_COLUMNS} values, or {ORDERED_BOX_COLUMNS} with a reading order), boxes "
                "per image and, optionally, masks"
            )
        # the masks of PP-DocLayoutV3, its third output, are not asked for
        self._outputs = [output.name for output in outputs[:2]]
        self.ordered = columns == ORDERED_BOX_COLUMNS
        if self.config.name not in VERIFIED_MODELS:
            logger.warning(
                "The boxes of %s were not compared with PaddleX's: only %s were",
                self.config.name,
                ", ".join(sorted(VERIFIED_MODELS)),
            )
        logger.info(
            "Layout model %s loaded from %s on %s (%s) in %.1f s, %s thread(s) per inference",
            self.config.name,
            model_dir,
            ", ".join(self.device_names),
            ", ".join(self.providers),
            time.perf_counter() - begin,
            intra_op_threads if intra_op_threads > 0 else "default",
        )

    @property
    def replicas(self) -> int:
        """Sessions the inferences are shared out between: run() and detect() take one."""
        return len(self.sessions)

    @property
    def device_names(self) -> list[str]:
        """What each session runs on: "cuda:0", "cuda:1"; elsewhere the device alone."""
        return [f"{self.device}:{gpu}" for gpu in self.gpus] or [self.device]

    @staticmethod
    def _create_session(onnx_file, device, raw_providers, intra_op_threads, cache_dir, gpu=0, fall_back=True):
        """A session on the device, on the given GPU when that is CUDA. fall_back: with the
        device "auto", take the CPU when ONNX Runtime cannot use the GPU; else that is an
        error, as it is for a device asked for by name."""
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ModelError(
                'ONNX Runtime is not installed: pip install "grobid-layout[cpu]", or '
                '"grobid-layout[gpu]" for an NVIDIA GPU'
            ) from e

        resolved, providers = hardware.select_providers(
            device,
            ort.get_available_providers(),
            hardware.nvidia_gpu_visible(),
            raw_providers,
            cache_dir,
            gpu,
        )
        if hardware.CUDA_PROVIDER in hardware.provider_names(providers) and hasattr(ort, "preload_dlls"):
            # the CUDA and cuDNN libraries installed by pip (nvidia-* wheels), when there are
            try:
                ort.preload_dlls()
            except Exception as e:  # a missing library shows when the session is created
                logger.debug("onnxruntime.preload_dlls() failed: %s", e)

        options = ort.SessionOptions()
        if intra_op_threads > 0:
            options.intra_op_num_threads = intra_op_threads
        options.inter_op_num_threads = 1
        # Several inferences run at once: a thread spinning while it waits for work takes a
        # core from another inference
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        wanted = hardware.provider_names(providers)[0]
        automatic = hardware.split_device(device)[0] == hardware.AUTO and not raw_providers
        try:
            session = ort.InferenceSession(str(onnx_file), sess_options=options, providers=providers)
        except Exception as e:
            if wanted != hardware.CUDA_PROVIDER:
                raise ModelError(f"Could not load the layout model {onnx_file} in ONNX Runtime: {e}") from e
            # CUDA does not start: a GPU its libraries do not take, a driver too old for them
            reason = f"ONNX Runtime could not use the GPU {gpu}: {hardware.cuda_failure(e)}"
            if not (automatic and fall_back):
                raise hardware.DeviceError(reason) from e
            logger.warning("%s. Layout detection runs on the CPU", reason)
            try:
                session = ort.InferenceSession(
                    str(onnx_file), sess_options=options, providers=[hardware.CPU_PROVIDER]
                )
            except Exception as e:
                raise ModelError(f"Could not load the layout model {onnx_file} in ONNX Runtime: {e}") from e
            return session, hardware.CPU

        actual = session.get_providers()
        if wanted not in actual:
            # ONNX Runtime falls back to the CPU with a warning when a provider cannot start
            message = (
                f"ONNX Runtime could not use {wanted} and fell back to {', '.join(actual)}. "
                "For CUDA it needs the CUDA and cuDNN libraries of its build "
                '(pip install "onnxruntime-gpu[cuda,cudnn]") and a GPU driver recent enough for them; '
                "a V100, or a driver before 580, needs the CUDA 12 build "
                '(pip install "grobid-layout[gpu-cuda12]", or the Docker image latest-gpu-cuda12)'
            )
            if automatic and fall_back:
                logger.warning("%s. Layout detection runs on the CPU", message)
                resolved = hardware.CPU
            else:
                raise hardware.DeviceError(message)
        return session, resolved

    # -- pre-processing

    def prepare(self, bgr: np.ndarray) -> PreparedPage:
        """Resize a page image (OpenCV's BGR) to the model input, as 8-bit RGB.

        The conversion to float is left to detect(): a prepared page is 4 times smaller than
        its tensor, which matters for the pages waiting in a queue.
        """
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ModelError("A page image must be a 3-channel 8-bit image")
        height, width = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.config.input_width, self.config.input_height), interpolation=self.config.interpolation
        )
        return PreparedPage(resized, width, height)

    # -- inference

    def run(self, pages: Sequence[PreparedPage], replica: int = 0) -> list[np.ndarray]:
        """Raw boxes [class, score, x1, y1, x2, y2] of every page of the batch, in pixels of
        the page images; for PP-DocLayoutV3 with a 7th value, the rank in the reading order.
        replica: the session to run on, below replicas."""
        n = len(pages)
        if n == 0:
            return []
        if self.fixed_batch and n != self.fixed_batch:
            if n % self.fixed_batch:
                raise ModelError(f"{self.config.name} takes batches of {self.fixed_batch}, not {n}")
            step = self.fixed_batch
            return [boxes for i in range(0, n, step) for boxes in self.run(pages[i : i + step], replica)]
        h, w = self.config.input_height, self.config.input_width
        image = np.stack([page.image for page in pages]).astype(np.float32)
        image *= self._alpha
        if self._normalise_offset:
            image += self._beta
        feeds = {INPUT_IMAGE: np.ascontiguousarray(image.transpose(0, 3, 1, 2))}
        if INPUT_SHAPE in self._inputs:
            feeds[INPUT_SHAPE] = np.tile(np.asarray([h, w], dtype=np.float32), (n, 1))
        if INPUT_SCALE in self._inputs:
            feeds[INPUT_SCALE] = np.asarray(
                [[h / page.height, w / page.width] for page in pages], dtype=np.float32
            )
        try:
            boxes, counts = self.sessions[replica].run(self._outputs, feeds)
        except Exception as e:
            raise ModelError(f"Layout detection failed: {e}") from e
        counts = np.asarray(counts).reshape(-1)
        if len(counts) != n or int(counts.sum()) != len(boxes):
            raise ModelError(
                f"The layout model returned {len(boxes)} boxes and counts {counts.tolist()} for {n} pages"
            )
        return np.split(np.asarray(boxes, dtype=np.float32), np.cumsum(counts)[:-1])

    def keep(self, boxes: np.ndarray, page: PreparedPage) -> np.ndarray:
        """The boxes of a page that are kept, out of those of run(): see postprocess."""
        if self.ordered:
            return filter_ordered_boxes(boxes, page.width, page.height, self.threshold, self.config.labels)
        return filter_boxes(boxes, page.width, page.height, self.threshold, self.config.image_class)

    def detect(self, pages: Sequence[PreparedPage], replica: int = 0) -> list[np.ndarray]:
        """The kept boxes of every page of the batch, in pixels of the page images."""
        return [self.keep(boxes, page) for boxes, page in zip(self.run(pages, replica), pages)]

    def regions(self, boxes: np.ndarray, page_number: int) -> list[dict[str, Any]]:
        """The boxes of a page, kept or of run(), as regions in points:
        {page, x, y, width, height, type, score}."""
        regions = []
        for class_id, score, x1, y1, x2, y2, *_ in boxes.tolist():
            if class_id < 0:  # a row that only fills the output of the model up
                continue
            x1, y1, x2, y2 = x1 * self._scale, y1 * self._scale, x2 * self._scale, y2 * self._scale
            regions.append(
                {
                    "page": page_number,
                    "x": x1,
                    "y": y1,
                    "width": x2 - x1,
                    "height": y2 - y1,
                    "type": self.config.labels[int(class_id)],
                    "score": score,
                }
            )
        return regions

    def warm_up(self, batch_sizes: Sequence[int]) -> None:
        """Run every session once per batch size, so that the first requests do not pay for
        what ONNX Runtime and the GPU libraries set up the first time they see a shape."""
        blank = PreparedPage(
            np.full((self.config.input_height, self.config.input_width, 3), 255, dtype=np.uint8), 612, 792
        )

        def warm(replica: int) -> None:
            for size in batch_sizes:
                self.run([blank] * size, replica)

        with ThreadPoolExecutor(self.replicas) as pool:
            list(pool.map(warm, range(self.replicas)))
