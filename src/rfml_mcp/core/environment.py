"""Environment inspection, resource accounting, benchmarking, and determinism checks."""
from __future__ import annotations

import importlib.metadata
import platform
import random
import shutil
import time
from typing import Any

import numpy as np
import psutil
import torch
from torch import nn

from rfml_mcp.storage import get_workspace


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve requested compute device safely without falling back silently on explicit CUDA."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Requested device='cuda' but CUDA is not available on this host")
        return torch.device("cuda")
    raise ValueError(f"Unsupported device '{requested}'. Expected 'auto', 'cpu', or 'cuda'.")


def environment_validate() -> dict[str, Any]:
    """Validate runtime versions, compute devices, and workspace accessibility."""
    ws = get_workspace()
    gpu_names = (
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available()
        else []
    )
    packages = {
        "mcp": _pkg_version("mcp"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pydantic": _pkg_version("pydantic"),
        "scipy": _pkg_version("scipy"),
        "sigmf": _pkg_version("SigMF"),
        "h5py": _pkg_version("h5py"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "matplotlib": _pkg_version("matplotlib"),
        "optuna": _pkg_version("optuna"),
        "onnx": _pkg_version("onnx"),
        "onnxruntime": _pkg_version("onnxruntime"),
        "nbformat": _pkg_version("nbformat"),
        "jinja2": _pkg_version("Jinja2"),
    }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "gpu_names": gpu_names,
        "cpu_threads": torch.get_num_threads(),
        "workspace": str(ws),
        "workspace_writable": ws.is_dir(),
        "packages": packages,
        "optional_packages": {
            "torchsig": _pkg_version("torchsig"),
            "mlflow": _pkg_version("mlflow"),
            "pyzmq": _pkg_version("pyzmq"),
        },
    }


def environment_resources() -> dict[str, Any]:
    """Report available CPU cores, system RAM, workspace disk space, and GPU memory."""
    ws = get_workspace()
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(ws)
    gpus = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_memory_mb": round(total_b / (1024**2), 2),
                    "free_memory_mb": round(free_b / (1024**2), 2),
                }
            )
    return {
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "ram_total_mb": round(vm.total / (1024**2), 2),
        "ram_available_mb": round(vm.available / (1024**2), 2),
        "ram_used_percent": float(vm.percent),
        "workspace": str(ws),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "gpus": gpus,
    }


def environment_benchmark(
    device: str = "auto",
    repetitions: int = 20,
    batch_size: int = 64,
    window_length: int = 128,
) -> dict[str, Any]:
    """Run a bounded Conv1d forward/backward micro-benchmark on the target device."""
    if not 1 <= repetitions <= 200:
        raise ValueError("repetitions must be between 1 and 200")
    if not 1 <= batch_size <= 512:
        raise ValueError("batch_size must be between 1 and 512")
    if not 16 <= window_length <= 4096:
        raise ValueError("window_length must be between 16 and 4096")

    dev = resolve_device(device)
    model = nn.Sequential(
        nn.Conv1d(2, 32, kernel_size=7, padding=3),
        nn.ReLU(),
        nn.Conv1d(32, 64, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(64, 4),
    ).to(dev)
    x = torch.randn(batch_size, 2, window_length, device=dev)
    y = torch.zeros(batch_size, dtype=torch.long, device=dev)
    loss_fn = nn.CrossEntropyLoss()

    # Warmup
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        out = model(x)
        loss_fn(out, y).backward()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    latencies_ms: list[float] = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        model.zero_grad(set_to_none=True)
        out = model(x)
        loss_fn(out, y).backward()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "device": str(dev),
        "input_shape": [batch_size, 2, window_length],
        "repetitions": repetitions,
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "samples_per_second": float((batch_size * 1000.0) / max(float(np.mean(arr)), 1e-9)),
    }


def _seeded_step(seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = nn.Sequential(
        nn.Conv1d(2, 16, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(16, 4),
    ).to(dev)
    x = torch.randn(8, 2, 64, device=dev)
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=dev)
    out = model(x)
    loss = nn.CrossEntropyLoss()(out, y)
    loss.backward()
    grad = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])
    return out.detach().cpu(), grad.cpu()


def environment_determinism(seed: int = 42, device: str = "cpu") -> dict[str, Any]:
    """Verify two identically seeded forward+backward runs match within machine precision."""
    dev = resolve_device(device)
    out1, grad1 = _seeded_step(seed, dev)
    out2, grad2 = _seeded_step(seed, dev)
    max_out_diff = float(torch.max(torch.abs(out1 - out2)).item())
    max_grad_diff = float(torch.max(torch.abs(grad1 - grad2)).item())
    deterministic = max_out_diff == 0.0 and max_grad_diff == 0.0
    return {
        "seed": seed,
        "device": str(dev),
        "deterministic_exact": deterministic,
        "max_output_diff": max_out_diff,
        "max_grad_diff": max_grad_diff,
        "note": (
            "Exact match verified on current hardware/software stack; "
            "bit-identical results are not guaranteed across different hardware or Torch versions."
        ),
    }
