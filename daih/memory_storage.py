"""Bounded, sharded storage for online observation and transition memories.

Each shard is a standalone torch file. Appends rewrite only the active shard;
oldest records/shards are removed when the configured global limits are reached.
Readers iterate one shard at a time so the serialized archive is never loaded
as one large object.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Any
import io
import os
import tempfile
import torch


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _serialize(payload: Any) -> bytes:
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _atomic_write(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def shard_directory(memory_path: str | Path) -> Path:
    path = Path(memory_path)
    return path.parent / path.stem


def _shard_paths(memory_path: str | Path) -> list[Path]:
    folder = shard_directory(memory_path)
    if not folder.exists():
        return []
    return sorted(folder.glob("*.pt"), key=lambda p: p.name)


def _items_from_payload(payload: Any, key: str) -> list:
    if isinstance(payload, dict):
        items = payload.get(key, payload.get("frames", []))
    elif isinstance(payload, list):
        items = payload
    else:
        items = []
    return items if isinstance(items, list) else []


def iter_memory_items(memory_path: str | Path, key: str) -> Iterator[dict]:
    """Yield legacy records first, then one bounded shard at a time."""
    base = Path(memory_path)
    if base.exists():
        try:
            payload = _torch_load(base)
            for item in _items_from_payload(payload, key):
                if isinstance(item, dict):
                    yield item
        except Exception:
            # A damaged legacy file must not prevent intact shards being read.
            pass
    for shard in _shard_paths(base):
        try:
            payload = _torch_load(shard)
            for item in _items_from_payload(payload, key):
                if isinstance(item, dict):
                    yield item
        except Exception:
            # Skip only the damaged shard; continue with later shards.
            continue


def _save_shard(items: list, key: str, path: Path, max_bytes: int) -> None:
    data = _serialize({"version": 1, key: items})
    if len(data) > max_bytes:
        raise ValueError(
            f"Memory shard exceeds the configured limit ({len(data)} > {max_bytes} bytes): {path}"
        )
    _atomic_write(data, path)


def _next_shard_path(memory_path: str | Path) -> Path:
    folder = shard_directory(memory_path)
    folder.mkdir(parents=True, exist_ok=True)
    existing = _shard_paths(memory_path)
    numbers = []
    for path in existing:
        try:
            numbers.append(int(path.stem.rsplit("_", 1)[-1]))
        except ValueError:
            continue
    number = max(numbers, default=0) + 1
    prefix = "observations" if "observation" in Path(memory_path).stem else "transitions"
    return folder / f"{prefix}_{number:06d}.pt"


def _trim_oldest(memory_path: str | Path, key: str, remove_count: int, max_bytes: int) -> None:
    """Remove exactly remove_count oldest records, rewriting at most one shard."""
    remaining = max(0, int(remove_count))
    while remaining:
        paths = _shard_paths(memory_path)
        if not paths:
            return
        first = paths[0]
        try:
            payload = _torch_load(first)
            items = _items_from_payload(payload, key)
        except Exception:
            first.unlink(missing_ok=True)
            continue
        if not items:
            first.unlink(missing_ok=True)
            continue
        take = min(remaining, len(items))
        del items[:take]
        remaining -= take
        if items:
            _save_shard(items, key, first, max_bytes)
        else:
            first.unlink(missing_ok=True)


def append_memory_item(
    memory_path: str | Path,
    key: str,
    item: dict,
    *,
    capacity: int,
    max_file_size_bytes: int,
    max_files: int,
) -> dict:
    """Append one item while enforcing per-file, file-count and item-count caps."""
    base = Path(memory_path)
    capacity = max(1, int(capacity))
    max_files = max(1, int(max_files))
    max_bytes = max(1024, int(max_file_size_bytes))
    folder = shard_directory(base)
    paths = _shard_paths(base)

    # One-time compatibility migration: copy records from the former monolithic
    # .pt file into shards, then retain only its independent metadata (F stats).
    if base.exists():
        try:
            legacy_payload = _torch_load(base)
        except Exception:
            legacy_payload = {}
        legacy_items = _items_from_payload(legacy_payload, key)
        if legacy_items:
            if not paths:
                for legacy_item in legacy_items:
                    _append_shard_only(base, key, legacy_item, max_bytes, max_files)
            # If shards already exist, assume a previous migration completed
            # partially; avoid replaying the complete legacy list twice.
            if isinstance(legacy_payload, dict):
                legacy_payload.pop(key, None)
                legacy_payload.pop("frames", None)
                legacy_payload.pop("_legacy_items", None)
                _atomic_write(_serialize(legacy_payload), base)
            elif isinstance(legacy_payload, list):
                _atomic_write(_serialize({}), base)
            paths = _shard_paths(base)

    _append_shard_only(base, key, item, max_bytes, max_files)

    # Enforce total item capacity. Count incrementally; only one shard is held
    # in memory at a time. This also handles variable-sized records.
    total = 0
    for shard in _shard_paths(base):
        try:
            total += len(_items_from_payload(_torch_load(shard), key))
        except Exception:
            continue
    if total > capacity:
        _trim_oldest(base, key, total - capacity, max_bytes)

    return {
        "shards": len(_shard_paths(base)),
        "items": min(total, capacity),
        "max_files": max_files,
        "max_file_size_bytes": max_bytes,
    }


def _append_shard_only(memory_path, key, item, max_bytes, max_files):
    paths = _shard_paths(memory_path)
    if paths:
        last = paths[-1]
        try:
            payload = _torch_load(last)
            items = _items_from_payload(payload, key)
        except Exception:
            items = []
        candidate = items + [item]
        if len(_serialize({"version": 1, key: candidate})) <= max_bytes:
            _save_shard(candidate, key, last, max_bytes)
            return

    single_size = len(_serialize({"version": 1, key: [item]}))
    if single_size > max_bytes:
        raise ValueError(
            f"A single memory record requires {single_size} bytes, exceeding the "
            f"configured shard limit of {max_bytes} bytes. Increase the shard size "
            "or reduce the stored observation/transition payload."
        )
    paths = _shard_paths(memory_path)
    while len(paths) >= max_files:
        oldest = paths.pop(0)
        oldest.unlink(missing_ok=True)
    path = _next_shard_path(memory_path)
    _save_shard([item], key, path, max_bytes)
