"""Reproducibility observations; package versions matter, node names do not define runs."""
import hashlib
import importlib.metadata
import platform
import re
import sys
import tomllib
from pathlib import Path

import torch


def environment_metadata():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    packages = {re.match(r"[A-Za-z0-9_.-]+", dependency).group().lower().replace("_", "-")
                for dependency in project["dependencies"]} | {"huggingface-hub"}
    versions = {"python": platform.python_version()}
    for package in sorted(packages):
        versions[package] = importlib.metadata.version(package)
    return {
        "version": 1,
        "required_on_resume": {"packages": versions,
                               "dependency_lock_sha256": hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()},
        "observations": {"python_implementation": platform.python_implementation(), "platform": platform.platform(),
                         "executable": sys.executable, "hostname": platform.node(),
                         "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                         "cudnn": torch.backends.cudnn.version()},
    }


def binding(metadata):
    return metadata["required_on_resume"]
