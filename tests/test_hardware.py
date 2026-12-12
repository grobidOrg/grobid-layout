"""Device selection, after GROBID's OnnxRuntimeDeviceTest.java, and the CPU count."""

import pytest

from grobid_layout import hardware
from grobid_layout.hardware import COREML_PROVIDER, CPU_PROVIDER, CUDA_PROVIDER

CPU_ONLY = [CPU_PROVIDER]
WITH_CUDA = [CUDA_PROVIDER, CPU_PROVIDER]
WITH_COREML = [COREML_PROVIDER, CPU_PROVIDER]


def test_auto_takes_the_gpu_only_when_visible_and_supported():
    assert hardware.select_providers("auto", WITH_CUDA, True)[0] == "cuda"
    assert hardware.select_providers("auto", WITH_CUDA, False)[0] == "cpu"
    assert hardware.select_providers("auto", CPU_ONLY, True)[0] == "cpu"
    assert hardware.select_providers(None, CPU_ONLY, False) == ("cpu", [CPU_PROVIDER])
    assert hardware.select_providers("  ", CPU_ONLY, False)[0] == "cpu"


def test_auto_does_not_take_core_ml():
    assert hardware.select_providers("auto", WITH_COREML, False)[0] == "cpu"


def test_cpu_even_with_a_gpu():
    assert hardware.select_providers("CPU", WITH_CUDA, True) == ("cpu", [CPU_PROVIDER])


def test_cuda_keeps_the_cpu_as_fallback_provider():
    device, providers = hardware.select_providers("cuda", WITH_CUDA, True)
    assert device == "cuda"
    assert hardware.provider_names(providers) == [CUDA_PROVIDER, CPU_PROVIDER]


def test_cuda_fails_without_the_provider():
    with pytest.raises(hardware.DeviceError, match="no CUDA support"):
        hardware.select_providers("cuda", CPU_ONLY, True)


def test_cuda_fails_without_a_gpu():
    with pytest.raises(hardware.DeviceError, match="no NVIDIA GPU"):
        hardware.select_providers("cuda", WITH_CUDA, False)


def test_coreml():
    device, providers = hardware.select_providers("coreml", WITH_COREML, False, cache_dir="/cache")
    assert device == "coreml"
    assert providers[0] == (
        COREML_PROVIDER,
        {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL", "ModelCacheDirectory": "/cache"},
    )
    with pytest.raises(hardware.DeviceError, match="Core ML"):
        hardware.select_providers("coreml", CPU_ONLY, False)


def test_unknown_device():
    with pytest.raises(hardware.DeviceError, match="Unknown device"):
        hardware.select_providers("tpu", CPU_ONLY, False)


def test_raw_providers_are_used_as_they_are():
    available = ["TensorrtExecutionProvider", CUDA_PROVIDER, CPU_PROVIDER]
    device, providers = hardware.select_providers("cpu", available, True, ["TensorrtExecutionProvider"])
    assert device == "custom"
    assert providers == ["TensorrtExecutionProvider", CPU_PROVIDER]
    with pytest.raises(hardware.DeviceError, match="OpenVINOExecutionProvider"):
        hardware.select_providers("auto", available, True, ["OpenVINOExecutionProvider"])


def test_nvidia_gpu_visible(tmp_path):
    assert not hardware.nvidia_gpu_visible(tmp_path, None)
    (tmp_path / "nvidiactl").touch()
    (tmp_path / "nvidia-uvm").touch()
    assert not hardware.nvidia_gpu_visible(tmp_path, None)
    (tmp_path / "nvidia0").touch()
    assert hardware.nvidia_gpu_visible(tmp_path, None)
    assert hardware.nvidia_gpu_visible(tmp_path, "0")
    assert not hardware.nvidia_gpu_visible(tmp_path, "")
    assert not hardware.nvidia_gpu_visible(tmp_path, "-1")
    assert not hardware.nvidia_gpu_visible(tmp_path / "missing", None)


def test_cgroup_quota(tmp_path):
    assert hardware._cgroup_cpu_quota(tmp_path) is None
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert hardware._cgroup_cpu_quota(tmp_path) is None
    (tmp_path / "cpu.max").write_text("250000 100000\n")
    assert hardware._cgroup_cpu_quota(tmp_path) == 2.5


def test_cgroup_v1_quota(tmp_path):
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert hardware._cgroup_cpu_quota(tmp_path) is None
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("400000\n")
    assert hardware._cgroup_cpu_quota(tmp_path) == 4.0


def test_cpu_counts_are_consistent():
    assert 1 <= hardware.physical_cores() <= hardware.available_cpus()
