"""What the service runs on: usable CPUs, and the ONNX Runtime providers of a device."""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

AUTO = "auto"
CPU = "cpu"
CUDA = "cuda"
COREML = "coreml"
CUSTOM = "custom"
DEVICES = (AUTO, CPU, CUDA, COREML)

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
COREML_PROVIDER = "CoreMLExecutionProvider"

_NVIDIA_DEVICE = re.compile(r"nvidia\d+")
_CUDA_DEVICES = re.compile(r"cuda:(\d+(?:,\d+)*)")


class DeviceError(RuntimeError):
    """The requested device cannot be used."""


def available_cpus() -> int:
    """Logical CPUs this process may use: its affinity, capped by the cgroup CPU quota.

    os.cpu_count() gives the CPUs of the host, which in a container (Docker --cpus, Kubernetes
    limits, Modal) is far more than what the process gets, and sizing thread pools on it makes
    them fight over a few cores.
    """
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        count = os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    if quota is not None:
        count = min(count, max(1, math.ceil(quota)))
    return max(1, count)


def _cgroup_cpu_quota(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """The CPU limit of the cgroup, in cores, or None when there is none."""
    try:
        # cgroup v2: "max 100000" or "<quota> <period>"
        quota, period = (root / "cpu.max").read_text().split()
        if quota != "max" and float(period) > 0:
            return float(quota) / float(period)
        return None
    except (OSError, ValueError):
        pass
    try:
        # cgroup v1
        quota = float((root / "cpu" / "cpu.cfs_quota_us").read_text())
        period = float((root / "cpu" / "cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def physical_cores() -> int:
    """Physical cores this process may use (performance cores on Apple Silicon), at most
    available_cpus(). Inference scales with these: a hyper-thread adds little to it."""
    logical = available_cpus()
    cores = None
    if sys.platform.startswith("linux"):
        cores = _linux_physical_cores()
    elif sys.platform == "darwin":
        cores = _sysctl_int("hw.perflevel0.physicalcpu") or _sysctl_int("hw.physicalcpu")
    if not cores:
        return logical
    return max(1, min(cores, logical))


def _linux_physical_cores(root: Path = Path("/sys/devices/system/cpu")) -> int | None:
    """Distinct cores among the CPUs of the affinity: one per set of sibling threads."""
    try:
        cpus = os.sched_getaffinity(0)
    except AttributeError:
        return None
    siblings = set()
    for cpu in cpus:
        try:
            siblings.add((root / f"cpu{cpu}" / "topology" / "thread_siblings_list").read_text().strip())
        except OSError:
            return None
    return len(siblings) or None


def _sysctl_int(name: str) -> int | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip()) if out.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def nvidia_gpu_count(devices: Path = Path("/dev"), cuda_visible_devices: str | None = None) -> int:
    """NVIDIA GPUs given to this process: the device nodes /dev/nvidiaN (the NVIDIA Container
    Toolkit creates them in a container only for the GPUs passed to it), and no more than
    CUDA_VISIBLE_DEVICES lists; none when it is empty or starts with -1."""
    if cuda_visible_devices is None:
        cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    listed = None
    if cuda_visible_devices is not None:
        listed = 0
        for entry in cuda_visible_devices.split(","):
            # CUDA takes the GPUs listed up to the first entry it cannot use
            if entry.strip() in ("", "-1"):
                break
            listed += 1
        if not listed:
            return 0
    try:
        nodes = sum(1 for entry in os.listdir(devices) if _NVIDIA_DEVICE.fullmatch(entry))
    except OSError:
        return 0
    return nodes if listed is None else min(nodes, listed)


def nvidia_gpu_visible(devices: Path = Path("/dev"), cuda_visible_devices: str | None = None) -> bool:
    """Whether an NVIDIA GPU is given to this process, see nvidia_gpu_count."""
    return nvidia_gpu_count(devices, cuda_visible_devices) > 0


def split_device(device: str | None) -> tuple[str, list[int]]:
    """The device without its GPUs, and the GPUs it names: "cuda:0,2" is ("cuda", [0, 2]),
    and any other device comes back in lower case with no GPU."""
    wanted = (device or AUTO).strip().lower() or AUTO
    named = _CUDA_DEVICES.fullmatch(wanted)
    if not named:
        return wanted, []
    return CUDA, list(dict.fromkeys(int(gpu) for gpu in named.group(1).split(",")))


def cuda_devices(device: str | None, gpu_count: int) -> tuple[list[int], bool]:
    """The GPUs of a device that runs on CUDA, as CUDA numbers them (from 0, among those of
    CUDA_VISIBLE_DEVICES), and whether the device names them.

    "cuda:0,2" names its GPUs, and each of them has to work. "cuda" and "auto" take every GPU
    there is: gpu_count of them, see nvidia_gpu_count.
    """
    _, named = split_device(device)
    if named:
        return named, True
    return list(range(max(1, gpu_count))), False


def select_providers(
    device: str | None,
    available: list[str],
    gpu_visible: bool,
    raw_providers: list[str] | None = None,
    cache_dir: str | None = None,
    gpu: int = 0,
) -> tuple[str, list]:
    """The device to run on and the ONNX Runtime providers for it, most wanted first.

    - "auto" (or empty): the NVIDIA GPUs when one is visible and this ONNX Runtime has CUDA,
      the CPU otherwise
    - "cpu": the CPU
    - "cuda": the NVIDIA GPUs, and an error when there is none or ONNX Runtime has no CUDA;
      "cuda:0,2" for some of them only, see cuda_devices
    - "coreml": Core ML (Apple GPU and Neural Engine), and an error when ONNX Runtime has not
    raw_providers, when given, is used as it is: for the providers this service does not know
    (TensorRT, OpenVINO, DirectML). gpu: the GPU of the CUDA provider, one session runs on one.
    """
    if raw_providers:
        missing = [p for p in raw_providers if p not in available]
        if missing:
            raise DeviceError(
                f"ONNX Runtime has no provider {', '.join(missing)}: it has {', '.join(available)}"
            )
        providers: list = list(raw_providers)
        if CPU_PROVIDER not in providers:
            providers.append(CPU_PROVIDER)
        return CUSTOM, providers

    wanted, _ = split_device(device)
    if wanted == AUTO:
        wanted = CUDA if CUDA_PROVIDER in available and gpu_visible else CPU
    elif wanted == CUDA:
        if CUDA_PROVIDER not in available:
            raise DeviceError(
                'The device is "cuda" but this ONNX Runtime has no CUDA support: install the GPU build '
                '(pip install "grobid-layout[gpu]", not together with the [cpu] extra), or use the '
                'device "auto"'
            )
        if not gpu_visible:
            raise DeviceError(
                'The device is "cuda" but no NVIDIA GPU is visible (no /dev/nvidiaN, or '
                "CUDA_VISIBLE_DEVICES hides them; in Docker, run with --gpus)"
            )
    elif wanted == COREML:
        if COREML_PROVIDER not in available:
            raise DeviceError(
                'The device is "coreml" but this ONNX Runtime has no Core ML support: it comes with '
                "the macOS build of onnxruntime"
            )
    elif wanted != CPU:
        raise DeviceError(
            f'Unknown device "{device}": use one of {", ".join(DEVICES)}, or "cuda:0,2" for some GPUs'
        )

    if wanted == CUDA:
        options = {
            "device_id": str(gpu),
            # the batch size changes from one run to the next: the exhaustive search of the
            # convolution algorithms would be run again for each new one, and on a T4 it gave
            # nothing measurable (25 pages/s against 24)
            "cudnn_conv_algo_search": "HEURISTIC",
        }
        return CUDA, [(CUDA_PROVIDER, options), CPU_PROVIDER]
    if wanted == COREML:
        options = {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}
        if cache_dir:
            options["ModelCacheDirectory"] = cache_dir
        return COREML, [(COREML_PROVIDER, options), CPU_PROVIDER]
    return CPU, [CPU_PROVIDER]


def provider_names(providers: list) -> list[str]:
    return [p if isinstance(p, str) else p[0] for p in providers]
