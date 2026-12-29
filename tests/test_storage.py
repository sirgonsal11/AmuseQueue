import os

import boto3
import pytest
from moto import mock_aws

from amusequeue.config import load_settings
from amusequeue.storage import LocalStorage, S3Storage, make_storage

BUCKET = "test-bucket"


@pytest.fixture(params=["local", "s3"])
def storage(request, tmp_path, monkeypatch):
    """Every test that asks for this runs twice: once per backend."""
    if request.param == "local":
        yield LocalStorage(tmp_path)
        return

    # Fake credentials, so a test can never touch a real AWS account.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        boto3.client("s3").create_bucket(Bucket=BUCKET)
        yield S3Storage(BUCKET)


def test_put_then_get(storage):
    storage.put_bytes("raw/live/date=2026-12-28/000000.json", b'{"a": 1}')

    assert storage.get_bytes("raw/live/date=2026-12-28/000000.json") == b'{"a": 1}'


def test_put_replaces_old_value(storage):
    storage.put_bytes("models/current.json", b"old")
    storage.put_bytes("models/current.json", b"new")

    assert storage.get_bytes("models/current.json") == b"new"


def test_missing_key(storage):
    assert not storage.exists("models/current.json")
    with pytest.raises(KeyError):
        storage.get_bytes("models/current.json")


def test_exists(storage):
    storage.put_bytes("models/current.json", b"x")

    assert storage.exists("models/current.json")
    assert not storage.exists("models")  # a folder is not a key


def test_list_keys_matches_prefix(storage):
    for key in ["history/b", "history/a", "historical", "models/a"]:
        storage.put_bytes(key, b"x")

    assert storage.list_keys("history/") == ["history/a", "history/b"]
    assert storage.list_keys("histor") == ["historical", "history/a", "history/b"]
    assert storage.list_keys("nothing/") == []


def test_list_keys_returns_more_than_1000(storage):
    for number in range(1005):
        storage.put_bytes(f"raw/{number:04}", b"x")

    assert len(storage.list_keys("raw/")) == 1005


def test_failed_local_write_keeps_old_file(tmp_path, monkeypatch):
    storage = LocalStorage(tmp_path)
    storage.put_bytes("models/current.json", b"old")

    def crash(source, destination):
        raise OSError("simulated crash")

    monkeypatch.setattr("os.replace", crash)
    with pytest.raises(OSError, match="simulated crash"):
        storage.put_bytes("models/current.json", b"new")

    assert storage.get_bytes("models/current.json") == b"old"
    assert storage.list_keys("") == ["models/current.json"]  # no leftovers


def test_make_storage(tmp_path, monkeypatch):
    env = {"PARK_ID": "p", "PARK_TIMEZONE": "America/Los_Angeles", "THEMEPARKS_API_KEY": "k"}

    local = make_storage(load_settings(env | {"DATA_DIR": str(tmp_path)}))
    assert isinstance(local, LocalStorage)
    assert local.root == tmp_path

    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    s3 = make_storage(
        load_settings(env | {"STORAGE_BACKEND": "s3", "S3_ENDPOINT_URL": "http://s3:5000"})
    )
    assert isinstance(s3, S3Storage)
    assert s3.client.meta.endpoint_url == "http://s3:5000"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix file permissions")
def test_other_users_can_read_local_files(tmp_path):
    LocalStorage(tmp_path).put_bytes("raw/a.json", b"x")

    assert (tmp_path / "raw" / "a.json").stat().st_mode & 0o777 == 0o644
