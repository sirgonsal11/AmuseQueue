"""Settings read from environment variables."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo


class ConfigError(Exception):
    """A setting is missing or has a bad value."""


@dataclass(frozen=True)
class Settings:
    storage_backend: str
    data_dir: str
    s3_bucket: str
    s3_endpoint_url: str | None
    park_id: str
    park_timezone: str
    themeparks_api_key: str = field(repr=False)  # keeps the key out of logs
    horizons: tuple[int, ...]
    lags: tuple[int, ...]
    train_days: int
    val_days: int
    test_days: int
    max_stale_minutes: int
    model_check_seconds: int


REQUIRED = ("PARK_ID", "PARK_TIMEZONE", "THEMEPARKS_API_KEY")


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from env, which is the real environment unless given."""
    env = os.environ if env is None else env

    def get(name: str, default: str = "") -> str:
        # A blank value counts as not set.
        return env.get(name, "").strip() or default

    missing = [name for name in REQUIRED if not get(name)]
    if missing:
        raise ConfigError(f"Missing required settings: {', '.join(missing)}")

    def positive_int(name: str, text: str) -> int:
        try:
            number = int(text)
        except ValueError:
            raise ConfigError(f"{name} must be a whole number, got {text!r}") from None
        if number <= 0:
            raise ConfigError(f"{name} must be above 0, got {number}")
        return number

    def int_list(name: str, default: str) -> tuple[int, ...]:
        return tuple(positive_int(name, part) for part in get(name, default).split(","))

    storage_backend = get("STORAGE_BACKEND", "local")
    if storage_backend not in ("local", "s3"):
        raise ConfigError(f"STORAGE_BACKEND must be local or s3, got {storage_backend!r}")

    park_timezone = get("PARK_TIMEZONE")
    try:
        ZoneInfo(park_timezone)
    except (KeyError, ValueError):
        raise ConfigError(f"PARK_TIMEZONE is not a known time zone: {park_timezone!r}") from None

    settings = Settings(
        storage_backend=storage_backend,
        data_dir=get("DATA_DIR", "/data"),
        s3_bucket=get("S3_BUCKET", "amusequeue-local"),
        s3_endpoint_url=get("S3_ENDPOINT_URL") or None,
        park_id=get("PARK_ID"),
        park_timezone=park_timezone,
        themeparks_api_key=get("THEMEPARKS_API_KEY"),
        horizons=int_list("HORIZONS", "15,30,45,60"),
        lags=int_list("LAGS", "15,30,45,60"),
        train_days=positive_int("TRAIN_DAYS", get("TRAIN_DAYS", "30")),
        val_days=positive_int("VAL_DAYS", get("VAL_DAYS", "3")),
        test_days=positive_int("TEST_DAYS", get("TEST_DAYS", "5")),
        max_stale_minutes=positive_int("MAX_STALE_MINUTES", get("MAX_STALE_MINUTES", "10")),
        model_check_seconds=positive_int("MODEL_CHECK_SECONDS", get("MODEL_CHECK_SECONDS", "300")),
    )

    # TRAIN_DAYS is the whole window, so some days must be left to train on.
    if settings.train_days <= settings.val_days + settings.test_days:
        raise ConfigError("TRAIN_DAYS must be larger than VAL_DAYS + TEST_DAYS")

    return settings
