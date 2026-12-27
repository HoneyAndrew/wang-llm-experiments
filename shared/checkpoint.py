"""Atomic checkpointing, append-only JSONL metric logging, and Google Drive sync."""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None:
        raise ImportError(
            "PyTorch is required for save_checkpoint / load_checkpoint."
        )


def _to_jsonable(value: Any) -> Any:
    """Convert common PyTorch / NumPy / Path values into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    # Handle 0-d torch.Tensor or numpy scalars cleanly
    if hasattr(value, "item") and callable(value.item):
        try:
            return _to_jsonable(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return _to_jsonable(value.tolist())
        except Exception:
            pass
    return str(value)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        shutil.copy2(src, tmp)
        try:
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
        except OSError:
            # Google Drive FUSE mounts may not support fsync on all paths
            pass
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class DriveSyncManager:
    """Manages atomic local checkpoints, JSONL logs, and safe periodic Google Drive sync."""

    def __init__(
        self,
        local_dir: Union[str, os.PathLike],
        drive_dir: Optional[Union[str, os.PathLike]] = None,
        sync_interval_sec: float = 600.0,
    ) -> None:
        if sync_interval_sec < 0:
            raise ValueError(f"sync_interval_sec must be >= 0, got {sync_interval_sec}")

        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)

        self.drive_dir: Optional[Path] = Path(drive_dir) if drive_dir is not None else None
        if self.drive_dir is not None:
            self.drive_dir.mkdir(parents=True, exist_ok=True)

        self.sync_interval_sec = float(sync_interval_sec)
        self.metrics_path = self.local_dir / "metrics.jsonl"
        self._last_sync_time: float = time.monotonic()
        self._synced_fingerprints: Dict[str, Tuple[int, int]] = {}

    def save_checkpoint(self, state_dict: Dict[str, Any], name: str = "latest.pt") -> Path:
        """Atomically serialize ``state_dict`` to ``local_dir / name``."""
        _require_torch()

        dst = self.local_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            with open(tmp, "wb") as f:
                torch.save(state_dict, f)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp, dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return dst

    def load_checkpoint(
        self,
        name: str = "latest.pt",
        map_location: Union[str, "torch.device"] = "cpu",
    ) -> Optional[Dict[str, Any]]:
        """Load checkpoint from local SSD, auto-restoring from Drive if local is missing.

        Returns ``None`` if the checkpoint does not exist locally or on Drive.
        """
        _require_torch()

        local_path = self.local_dir / name
        if not local_path.is_file():
            if self.drive_dir is not None:
                drive_path = self.drive_dir / name
                if drive_path.is_file():
                    _atomic_copy_file(drive_path, local_path)
                    # Also restore metrics.jsonl if present on Drive and absent locally
                    drive_metrics = self.drive_dir / "metrics.jsonl"
                    if not self.metrics_path.is_file() and drive_metrics.is_file():
                        _atomic_copy_file(drive_metrics, self.metrics_path)
            if not local_path.is_file():
                return None

        try:
            return torch.load(local_path, map_location=map_location, weights_only=False)
        except TypeError:
            # Older PyTorch versions without weights_only argument
            return torch.load(local_path, map_location=map_location)

    def log_metric(self, record: Dict[str, Any]) -> None:
        """Append one JSON record to ``local_dir / metrics.jsonl``."""
        if not isinstance(record, dict):
            raise TypeError(f"record must be a dict, got {type(record).__name__}")

        clean = _to_jsonable(record)
        if "timestamp" not in clean:
            clean["timestamp"] = datetime.now(timezone.utc).isoformat()

        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(clean, ensure_ascii=False) + "\n"
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    def read_metrics(self) -> List[Dict[str, Any]]:
        """Read all logged JSONL metric records from ``metrics.jsonl``."""
        if not self.metrics_path.is_file():
            return []
        records: List[Dict[str, Any]] = []
        with open(self.metrics_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        return records

    def sync_to_drive(self, force: bool = False) -> bool:
        """Atomically sync changed files from ``local_dir`` to ``drive_dir``.

        No-op returning ``False`` when ``drive_dir is None`` or when ``force=False``
        and ``sync_interval_sec`` has not elapsed since the last sync.
        """
        if self.drive_dir is None:
            return False

        now = time.monotonic()
        if not force and (now - self._last_sync_time) < self.sync_interval_sec:
            return False

        self.drive_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(self.local_dir.rglob("*")):
            if not src.is_file():
                continue
            if src.name.startswith(".") and ".tmp." in src.name:
                continue

            rel = src.relative_to(self.local_dir).as_posix()
            st = src.stat()
            fingerprint = (st.st_mtime_ns, st.st_size)
            dst = self.drive_dir / rel

            if dst.is_file() and self._synced_fingerprints.get(rel) == fingerprint:
                continue

            _atomic_copy_file(src, dst)
            self._synced_fingerprints[rel] = fingerprint

        self._last_sync_time = time.monotonic()
        return True
