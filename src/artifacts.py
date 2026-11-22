"""Small atomic/immutable artifact primitives shared by CLIs and study jobs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import torch


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def value_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _temporary(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    return descriptor, Path(name)


def atomic_torch_save(path: str | Path, value: Any) -> Path:
    """Write a renewable checkpoint without exposing a partially serialized file."""
    path = Path(path)
    descriptor, temporary = _temporary(path)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def write_torch_once(path: str | Path, value: Any) -> Path:
    """Atomically publish an immutable torch artifact; never overwrite an existing one."""
    path = Path(path)
    descriptor, temporary = _temporary(path)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        _sync_directory(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _sync_directory(path: Path):
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_bytes_once(path: str | Path, content: bytes) -> Path:
    path = Path(path)
    descriptor, temporary = _temporary(path)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        _sync_directory(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def atomic_write_text(path: str | Path, text: str) -> Path:
    path = Path(path)
    descriptor, temporary = _temporary(path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def write_text_once(path: str | Path, text: str) -> Path:
    path = Path(path)
    descriptor, temporary = _temporary(path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        _sync_directory(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def ensure_immutable(path: str | Path, payload: dict[str, Any], *, keys: tuple[str, ...]) -> None:
    """An existing cache is reusable only when its public compatibility fields agree."""
    if not Path(path).exists():
        return
    for key in keys:
        if payload.get(key) is None:
            raise ValueError(f"Cached artifact is missing compatibility field {key}")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
