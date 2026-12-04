"""Canonical local checkpoint paths, including already-mounted OSS objects."""
from __future__ import annotations

import os
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

OSS_MOUNT_ROOT: Path | None = None
_BUCKET = re.compile(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]")


def resolve_model_path(value: str, *, strict: bool = False) -> Path:
    """Canonicalize local paths and mounted OSS URIs without downloading."""
    if not isinstance(value, str) or not value or any(c in value for c in "\x00\r\n"):
        raise ValueError("invalid model path")
    if value.lower().startswith("oss://"):
        uri = urlsplit(value)
        if not _BUCKET.fullmatch(uri.netloc) or uri.query or uri.fragment:
            raise ValueError("invalid OSS model URI")
        key = unquote(uri.path[1:], errors="strict")
        relative = Path(key)
        if (not key or relative.is_absolute() or ".." in relative.parts
                or any(c in key for c in "\x00\r\n\\")):
            raise ValueError("invalid OSS model key")
        mount = os.environ.get("DAGGER_OSS_MOUNT_ROOT")
        root = Path(mount) if mount else OSS_MOUNT_ROOT
        if root is None or not root.is_absolute():
            raise ValueError("OSS requires an absolute DAGGER_OSS_MOUNT_ROOT")
        root = root.resolve()
        bucket_root = (root / uri.netloc).resolve()
        bucket_root.relative_to(root)
        if bucket_root == root:
            raise ValueError("invalid bucket mount")
        result = (bucket_root / relative).resolve(strict=strict)
        result.relative_to(bucket_root)  # Reject symlink escapes across the bucket.
        if result == bucket_root:
            raise ValueError("missing OSS model key")
        return result
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("model path must be absolute or an OSS URI")
    return path.resolve(strict=strict)
