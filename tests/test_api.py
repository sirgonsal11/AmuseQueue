from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from test_predictor import (SETTINGS, START, save_current_model, save_snapshot,
                            storage)  # noqa: F401  (storage is a fixture)

from amusequeue.api import create_app
from amusequeue.predictor import Predictor

LAST = START + timedelta(minutes=5 * 47)  # the newest snapshot


def client(storage, now=LAST + timedelta(minutes=1)):
    return TestClient(create_app(Predictor(storage, SETTINGS), clock=lambda: now))


def test_health(storage):
    _, version = save_current_model(storage)

    assert client(storage).get("/health").json() == {
        "status": "ok", "model_version": version, "snapshot_age_seconds": 60,
    }


def test_health_is_degraded_without_model_or_fresh_data(storage):
    assert client(storage).get("/health").json()["status"] == "degraded"
    save_current_model(storage)
    old = client(storage, LAST + timedelta(days=3)).get("/health").json()
    assert (old["status"], old["snapshot_age_seconds"]) == ("degraded", 3 * 86400)


def test_rides_have_names(storage):
    save_current_model(storage)
    ride = {"id": "a", "name": "Space Coaster", "entityType": "ATTRACTION", "status": "CLOSED"}
    key = "raw/live/date=2026-12-13/235959.json"
    storage.put_bytes(key, __import__("json").dumps({"liveData": [ride]}).encode())

    rides = client(storage).get("/rides").json()

    # A ride with no known name is listed by its ID.
    assert rides == [{"id": "a", "name": "Space Coaster"}, {"id": "b", "name": "b"}]


def test_predict(storage):
    _, version = save_current_model(storage)

    body = client(storage).get("/predict", params={"ride_id": "a", "minutes_ahead": 30}).json()

    assert body["current_wait"] == 57
    assert body["predicted_wait"] >= 0
    assert body["model_version"] == version
    assert body["as_of"] == "2026-12-13T01:55:00+00:00"


@pytest.mark.parametrize("query, status", [
    ("ride_id=nope&minutes_ahead=15", 404),
    ("ride_id=a&minutes_ahead=20", 422),
    ("ride_id=a&minutes_ahead=soon", 422),
    ("minutes_ahead=15", 422),
])
def test_bad_requests_get_a_sentence(storage, query, status):
    save_current_model(storage)

    response = client(storage).get(f"/predict?{query}")

    assert response.status_code == status
    assert isinstance(response.json()["detail"], str)


def test_closed_ride(storage):
    save_current_model(storage)
    save_snapshot(storage, LAST + timedelta(minutes=5), {"a": None, "b": 60})

    response = client(storage, LAST + timedelta(minutes=5)).get("/predict?ride_id=a&minutes_ahead=15")

    assert response.status_code == 409


def test_stale_data(storage):
    save_current_model(storage)

    response = client(storage, LAST + timedelta(hours=1)).get("/predict?ride_id=a&minutes_ahead=15")

    assert response.status_code == 503
    assert "collector" in response.json()["detail"]


def test_no_model(storage):
    for path in ("/rides", "/predict?ride_id=a&minutes_ahead=15"):
        assert client(storage).get(path).status_code == 503


def test_page_has_the_credit(storage):
    page = client(storage).get("/")

    assert "Powered by ThemeParks.wiki" in page.text
