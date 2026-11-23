"""Reproducibility observations; package versions matter, node names do not define runs."""
import hashlib
import importlib.metadata
import platform
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import torch


def code_identity(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    revision = None
    try:
        git = subprocess.run(["git", "rev-parse", "--show-toplevel", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=True).stdout.splitlines()
        if Path(git[0]).resolve() == root.resolve():
            revision = git[1]
    except (OSError, subprocess.CalledProcessError):
        pass
    # Include the actual executable/configuration bytes, including local untracked modules.
    paths = [root / name for name in ("pyproject.toml", "setup.sh")]
    for directory in ("src", "scripts", "configs", "jobs"):
        paths.extend(path for path in (root / directory).rglob("*")
                     if path.suffix in (".py", ".yaml", ".sh", ".pbs") and path.is_file())
    source_hash = hashlib.sha256()
    for path in sorted(paths):
        source_hash.update(path.relative_to(root).as_posix().encode() + b"\0")
        source_hash.update(hashlib.sha256(path.read_bytes()).digest())
    return {"git_revision": revision, "source_sha256": source_hash.hexdigest()}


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
                               "code": code_identity(root),
                               "dependency_lock_sha256": hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()},
        "observations": {"python_implementation": platform.python_implementation(), "platform": platform.platform(),
                         "executable": sys.executable, "hostname": platform.node(),
                         "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                         "cudnn": torch.backends.cudnn.version()},
    }


def binding(metadata):
    return metadata["required_on_resume"]
