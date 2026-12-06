import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _command(args):
    try:
        process = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=20)
        return {"exit_code": process.returncode, "stdout": process.stdout.strip(), "stderr": process.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def describe_environment():
    project = Path(__file__).resolve().parents[2]
    packages = {}
    for name in ("torch", "mamba-ssm", "causal-conv1d", "triton", "numpy", "xlrd", "openpyxl", "scikit-learn", "xgboost"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    upstream = {}
    for name in ("mamba", "PINNs"):
        path = project.parent / name
        upstream[name] = {"path": str(path), "exists": path.is_dir()}
        if (path / ".git").exists():
            upstream[name]["commit"] = _command(["git", "-C", str(path), "rev-parse", "HEAD"])
            upstream[name]["status"] = _command(["git", "-C", str(path), "status", "--short"])
    info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "RECORDED_NOT_VALIDATED", "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "project_root": str(project), "packages": packages,
        "upstream": upstream,
    }
    if shutil.which("nvidia-smi"):
        info["gpu"] = _command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if shutil.which("nvcc"):
        info["nvcc"] = _command(["nvcc", "--version"])
    if packages["torch"]:
        try:
            import torch
            info["torch"] = {"cuda_available": torch.cuda.is_available(), "cuda_build": torch.version.cuda}
        except Exception as exc:
            info["torch_import_error"] = f"{type(exc).__name__}: {exc}"
    return info


def mamba_witness():
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "status": "FAIL",
        "purpose": "implementation_check_only", "data": "synthetic seeded random input",
        "benchmark_result": False, "seed": 17, "input_shape": [2, 32, 32],
        "config": {"d_model": 32, "d_state": 16, "d_conv": 4, "expand": 2},
    }
    try:
        import torch
        import mamba_ssm
        from mamba_ssm import Mamba
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA-enabled PyTorch and an accessible GPU are required for this Mamba-1 witness")
        torch.manual_seed(17)
        model = Mamba(**result["config"]).to(device="cuda", dtype=torch.float32)
        model.train()
        x = torch.randn(*result["input_shape"], device="cuda", requires_grad=True)
        y = model(x)
        if tuple(y.shape) != tuple(x.shape) or not torch.isfinite(y).all().item():
            raise RuntimeError("Invalid Mamba output shape or nonfinite output")
        loss = y.square().mean()
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        if x.grad is None or not torch.isfinite(x.grad).all().item():
            raise RuntimeError("Missing or nonfinite input gradient")
        if not gradients or any(gradient is None or not torch.isfinite(gradient).all().item() for gradient in gradients):
            raise RuntimeError("Missing or nonfinite parameter gradient")
        if not any(gradient.abs().max().item() > 0 for gradient in gradients):
            raise RuntimeError("All parameter gradients are zero")
        torch.cuda.synchronize()
        result.update({
            "status": "PASS", "output_shape": list(y.shape), "loss": loss.item(),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "torch_version": torch.__version__, "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "mamba_version": getattr(mamba_ssm, "__version__", "unknown"),
            "mamba_import_path": mamba_ssm.__file__, "gradients_finite_nonzero": True,
        })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result
