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


def test_nvidia_gpu_count(tmp_path):
    assert hardware.nvidia_gpu_count(tmp_path, None) == 0
    for name in ("nvidiactl", "nvidia-uvm", "nvidia0", "nvidia1", "nvidia2", "nvidia3"):
        (tmp_path / name).touch()
    assert hardware.nvidia_gpu_count(tmp_path, None) == 4
    # CUDA_VISIBLE_DEVICES leaves some out, by number or by name
    assert hardware.nvidia_gpu_count(tmp_path, "2,3") == 2
    assert hardware.nvidia_gpu_count(tmp_path, "GPU-8932f937, GPU-0d2b2ae7 ,GPU-7c1a5e0d") == 3
    # CUDA takes the GPUs listed before the first entry it cannot use
    assert hardware.nvidia_gpu_count(tmp_path, "1,-1,0") == 1
    assert hardware.nvidia_gpu_count(tmp_path, "-1,0") == 0
    assert hardware.nvidia_gpu_count(tmp_path, "") == 0
    # no more than the GPUs there are
    assert hardware.nvidia_gpu_count(tmp_path, "0,1,2,3,4,5") == 4


def test_the_gpus_of_a_device():
    assert hardware.split_device("CUDA:0,2") == ("cuda", [0, 2])
    assert hardware.split_device("cuda:1,1,0") == ("cuda", [1, 0])
    assert hardware.split_device("cuda") == ("cuda", [])
    assert hardware.split_device(None) == ("auto", [])
    # named GPUs are taken as they are; "cuda" and "auto" take every GPU
    assert hardware.cuda_devices("cuda:3,1", 4) == ([3, 1], True)
    assert hardware.cuda_devices("cuda", 4) == ([0, 1, 2, 3], False)
    assert hardware.cuda_devices("auto", 2) == ([0, 1], False)
    assert hardware.cuda_devices("cuda", 0) == ([0], False)


def test_one_gpu_per_session():
    device, providers = hardware.select_providers("cuda:0,2", WITH_CUDA, True, gpu=2)
    assert device == "cuda"
    assert providers[0][0] == CUDA_PROVIDER and providers[0][1]["device_id"] == "2"
    assert hardware.select_providers("cuda", WITH_CUDA, True)[1][0][1]["device_id"] == "0"
    for wrong in ("cuda:", "cuda:a", "cuda:0;1", "cuda0", "cpu:0"):
        with pytest.raises(hardware.DeviceError, match="Unknown device"):
            hardware.select_providers(wrong, WITH_CUDA, True)


def fake_nvidia_smi(directory, body: str):
    """An executable that answers as nvidia-smi does, or fails."""
    tool = directory / "nvidia-smi"
    tool.write_text("#!/bin/sh\n" + body)
    tool.chmod(0o755)
    return str(tool)


def test_the_gpus_nvidia_smi_shows(tmp_path):
    tool = fake_nvidia_smi(
        tmp_path,
        "cat <<'END'\n"
        "0, Tesla V100-SXM2-16GB, 16384, 1021, 37, 52\n"
        "1, NVIDIA RTX A6000, 49140, 3, [N/A], [Not Supported]\n"
        "END\n",
    )
    assert hardware.nvidia_gpus(tool) == [
        {
            "index": 0,
            "name": "Tesla V100-SXM2-16GB",
            "memory_total_mb": 16384,
            "memory_used_mb": 1021,
            "utilization_percent": 37,
            "temperature_celsius": 52,
        },
        {
            "index": 1,
            "name": "NVIDIA RTX A6000",
            "memory_total_mb": 49140,
            "memory_used_mb": 3,
            "utilization_percent": None,
            "temperature_celsius": None,
        },
    ]


def test_no_gpus_without_nvidia_smi_or_when_it_fails(tmp_path):
    assert hardware.nvidia_gpus(str(tmp_path / "nvidia-smi")) == []
    failing = fake_nvidia_smi(tmp_path, "echo 'NVIDIA-SMI has failed' >&2\nexit 9\n")
    assert hardware.nvidia_gpus(failing) == []
    slow = fake_nvidia_smi(tmp_path, "sleep 5\n")
    assert hardware.nvidia_gpus(slow, timeout=0.2) == []


def test_the_gpus_are_not_read_at_every_call():
    calls = []

    def read():
        calls.append(1)
        return [{"index": 0, "name": "T4"}]

    watch = hardware.GpuWatch(max_age=60, read=read)
    first = watch.gpus()
    first[0]["name"] = "changed by the caller"
    assert watch.gpus() == [{"index": 0, "name": "T4"}]
    assert len(calls) == 1
    watch.max_age = 0
    watch.gpus()
    assert len(calls) == 2


# what ONNX Runtime 1.27 (CUDA 13) answered on a GTX 1080 Ti, shortened in its middle
TOO_OLD = (
    "[ONNXRuntimeError] : 1 : FAIL : Exception during initialization: "
    "/onnxruntime_src/onnxruntime/core/providers/cuda/cuda_call.cc:154 std::conditional_t<THRW, void, "
    "onnxruntime::common::Status> onnxruntime::CudaCall(ERRTYPE, const char*, const char*, SUCCTYPE, "
    "const char*, const char*, int) [with ERRTYPE = cublasStatus_t; bool THRW = true] "
    "CUBLAS failure 8: the function requires an architectural feature absent from the device ; GPU=0 ; "
    "hostname=a012bb3b120a ; file=/onnxruntime_src/onnxruntime/core/providers/cuda/"
    "cuda_execution_provider.cc ; line=266 ; expr=cublasCreate(&cublas_handle_); \n\n"
)


def test_a_gpu_too_old_for_cuda_is_told_in_plain_words():
    reason = hardware.cuda_failure(RuntimeError(TOO_OLD))
    assert reason.startswith("the GPU is too old")
    assert "latest-gpu-cuda12" in reason and "gpu-cuda12]" in reason
    assert "conditional_t" not in reason
    assert "too old" in hardware.cuda_failure("CUDA error: no kernel image is available for execution")


def test_another_cuda_failure_keeps_its_end():
    other = "x" * 2000 + " CUDA failure 2: out of memory ; GPU=1 ; expr=cudaMalloc();"
    reason = hardware.cuda_failure(other)
    assert reason.endswith("CUDA failure 2: out of memory ; GPU=1 ; expr=cudaMalloc();")
    assert len(reason) <= 403
    assert hardware.cuda_failure("short") == "short"
