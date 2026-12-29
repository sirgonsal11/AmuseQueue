import pytest

from amusequeue.config import ConfigError, load_settings

# Made-up values: just enough for the settings to load.
REQUIRED_ONLY = {
    "PARK_ID": "test-park",
    "PARK_TIMEZONE": "America/New_York",
    "THEMEPARKS_API_KEY": "test-key",
}


def test_defaults():
    settings = load_settings(REQUIRED_ONLY)

    assert settings.storage_backend == "local"
    assert settings.data_dir == "/data"
    assert settings.s3_bucket == "amusequeue-local"
    assert settings.s3_endpoint_url is None
    assert settings.horizons == (15, 30, 45, 60)
    assert settings.lags == (15, 30, 45, 60)
    assert (settings.train_days, settings.val_days, settings.test_days) == (30, 3, 5)
    assert settings.max_stale_minutes == 10
    assert settings.model_check_seconds == 300


def test_overrides():
    env = REQUIRED_ONLY | {
        "STORAGE_BACKEND": "s3",
        "DATA_DIR": "data",
        "S3_BUCKET": "other-bucket",
        "S3_ENDPOINT_URL": "http://s3:5000",
        "HORIZONS": "15, 30",
        "TRAIN_DAYS": "20",
    }

    settings = load_settings(env)

    assert settings.storage_backend == "s3"
    assert settings.data_dir == "data"
    assert settings.s3_bucket == "other-bucket"
    assert settings.s3_endpoint_url == "http://s3:5000"
    assert settings.horizons == (15, 30)
    assert settings.train_days == 20


@pytest.mark.parametrize("name", REQUIRED_ONLY)
def test_missing_value(name):
    env = REQUIRED_ONLY | {name: ""}

    with pytest.raises(ConfigError, match=name):
        load_settings(env)


@pytest.mark.parametrize(
    "name, value",
    [
        ("STORAGE_BACKEND", "ftp"),
        ("PARK_TIMEZONE", "Mars/Base"),
        ("HORIZONS", "15,soon"),
        ("MAX_STALE_MINUTES", "0"),
        ("TRAIN_DAYS", "8"),
    ],
)
def test_bad_value(name, value):
    with pytest.raises(ConfigError, match=name):
        load_settings(REQUIRED_ONLY | {name: value})


def test_reads_the_real_environment(monkeypatch):
    for name, value in REQUIRED_ONLY.items():
        monkeypatch.setenv(name, value)

    assert load_settings().park_id == "test-park"


def test_key_is_not_printed():
    assert "test-key" not in repr(load_settings(REQUIRED_ONLY))
