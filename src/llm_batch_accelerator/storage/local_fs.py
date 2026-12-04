"""Atomic local filesystem artifact store with path-traversal protection."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


class LocalArtifactStore:
    """Stores raw input/output/error JSONL artifacts safely under a root directory."""

    def __init__(self, root_dir: str | Path = ".lba/artifacts") -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve_key(self, key: str) -> Path:
        cleaned = key.strip().lstrip("/")
        if not cleaned:
            raise ValueError("Artifact key cannot be empty.")
        candidate = (self.root / cleaned).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Unsafe artifact key escapes root directory: {key!r}") from exc
        return candidate

    def put_bytes(self, key: str, content: bytes) -> str:
        """Atomically write bytes using temp-file + os.replace."""
        target = self._resolve_key(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target.as_uri()

    def put_text(self, key: str, content: str) -> str:
        """Atomically write UTF-8 text using temp-file + os.replace."""
        return self.put_bytes(key, content.encode("utf-8"))

    def get_text(self, key: str) -> str | None:
        """Read UTF-8 text for key, returning None if it does not exist."""
        target = self._resolve_key(key)
        if not target.exists():
            return None
        return target.read_text(encoding="utf-8")
