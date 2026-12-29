"""Save and load files in a local folder or S3.

Both classes work the same way: a key is a name such as "models/current.json",
and every write is all-or-nothing, so a reader never sees half a file.
"""

import os
import tempfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from amusequeue.config import Settings

TEMP_PREFIX = ".tmp-"


class LocalStorage:
    """Keys are file paths inside one folder."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key

    def put_bytes(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write a temporary file first, then swap it into place in one move.
        handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=TEMP_PREFIX)
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(data)
            # Temporary files start out private. Let other users read this one:
            # in Docker the collector and the app run as different users.
            os.chmod(temp_name, 0o644)
            os.replace(temp_name, path)
        finally:
            # Only still there if something above failed.
            Path(temp_name).unlink(missing_ok=True)

    def get_bytes(self, key: str) -> bytes:
        """Return the file's contents. Raise KeyError if there is no such key."""
        if not self.exists(key):
            raise KeyError(key)
        return self._path(key).read_bytes()

    def list_keys(self, prefix: str) -> list[str]:
        """Return every key that starts with prefix, in sorted order."""
        keys = (
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file() and not path.name.startswith(TEMP_PREFIX)
        )
        return sorted(key for key in keys if key.startswith(prefix))

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()


class S3Storage:
    """Keys are object keys inside one bucket. S3 writes are already all-or-nothing."""

    def __init__(self, bucket: str, endpoint_url: str | None = None):
        self.bucket = bucket
        self.client = boto3.client("s3", endpoint_url=endpoint_url)

    def put_bytes(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get_bytes(self, key: str) -> bytes:
        """Return the object's contents. Raise KeyError if there is no such key."""
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except self.client.exceptions.NoSuchKey:
            raise KeyError(key) from None
        return response["Body"].read()

    def list_keys(self, prefix: str) -> list[str]:
        """Return every key that starts with prefix, in sorted order."""
        # S3 sends at most 1,000 keys per call, so read every page.
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        )
        return sorted(item["Key"] for page in pages for item in page.get("Contents", []))

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] == "404":
                return False
            raise  # For example, permission denied. Don't hide it.
        return True


def make_storage(settings: Settings) -> LocalStorage | S3Storage:
    """Pick the storage that STORAGE_BACKEND asks for."""
    if settings.storage_backend == "s3":
        return S3Storage(settings.s3_bucket, settings.s3_endpoint_url)
    return LocalStorage(settings.data_dir)
