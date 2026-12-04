"""Storage backend implementations (local filesystem default; extensible to GCS/S3)."""

from __future__ import annotations

from pathlib import Path

from goodminton.core.interfaces import StorageBackend


class LocalStorageBackend:
    """Local filesystem storage rooted at a base directory."""

    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root).expanduser().resolve()

    def local_path(self, key: str) -> Path:
        p = Path(key)
        if p.is_absolute():
            return p
        return self.root / p

    def read_bytes(self, key: str) -> bytes:
        return self.local_path(key).read_bytes()

    def write_bytes(self, key: str, data: bytes) -> str:
        path = self.local_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)

    def exists(self, key: str) -> bool:
        return self.local_path(key).exists()


def get_storage(uri: str | Path = ".") -> StorageBackend:
    """Resolve a storage URI into a StorageBackend instance."""
    uri_str = str(uri)
    if uri_str.startswith("gs://"):
        raise NotImplementedError(
            "GCS storage backend is not enabled in local mode; install google-cloud-storage and register GCSStorageBackend."
        )
    if uri_str.startswith("s3://"):
        raise NotImplementedError(
            "S3 storage backend is not enabled in local mode; install boto3 and register S3StorageBackend."
        )
    return LocalStorageBackend(uri_str)
