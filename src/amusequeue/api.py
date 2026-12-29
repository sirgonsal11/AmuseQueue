"""Web API and the one web page.

Run it on your computer with: python scripts/run_local.py amusequeue.api
Then open http://localhost:8000
"""

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from amusequeue import predictor as errors
from amusequeue.collector import snapshot_time
from amusequeue.config import load_settings
from amusequeue.predictor import Predictor
from amusequeue.storage import make_storage

PAGE = Path(__file__).parent / "static" / "index.html"
STATUS_CODES = {
    errors.UnknownRide: 404,
    errors.BadHorizon: 422,
    errors.RideClosed: 409,
    errors.StaleData: 503,
    errors.NoModel: 503,
}


def latest_snapshot_key(storage, now: datetime) -> str | None:
    """The newest snapshot, looking at today and yesterday before everything."""
    for day in (now, now - timedelta(days=1)):
        keys = storage.list_keys(f"raw/live/date={day:%Y-%m-%d}/")
        if keys:
            return keys[-1]
    keys = storage.list_keys("raw/live/")
    return keys[-1] if keys else None


def create_app(predictor: Predictor | None = None, clock=lambda: datetime.now(UTC)) -> FastAPI:
    """Build the app. Tests pass their own predictor and clock."""
    if predictor is None:
        settings = load_settings()
        predictor = Predictor(make_storage(settings), settings)
    storage = predictor.storage
    app = FastAPI(title="AmuseQueue")

    # Every error is {"detail": "a sentence"}, so the page can show it as it is.
    @app.exception_handler(errors.PredictionError)
    def prediction_error(request: Request, error: errors.PredictionError):
        return JSONResponse({"detail": str(error)}, STATUS_CODES[type(error)])

    @app.exception_handler(RequestValidationError)
    def bad_parameters(request: Request, error: RequestValidationError):
        detail = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in error.errors())
        return JSONResponse({"detail": detail}, 422)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE)

    @app.get("/health")
    def health():
        predictor.refresh()
        now = clock().astimezone(UTC)
        key = latest_snapshot_key(storage, now)
        age = (now - snapshot_time(key)).total_seconds() if key else None
        fresh = age is not None and age <= predictor.settings.max_stale_minutes * 60
        return {
            "status": "ok" if fresh and predictor.model_version else "degraded",
            "model_version": predictor.model_version,
            "snapshot_age_seconds": None if age is None else round(age),
        }

    @app.get("/rides")
    def rides():
        predictor.refresh()
        if predictor.model_version is None:
            raise errors.NoModel("There is no model yet. Run the retraining job.")
        # Names are not in the model, so they come from the newest snapshot.
        key = latest_snapshot_key(storage, clock().astimezone(UTC))
        entries = json.loads(storage.get_bytes(key))["liveData"] if key else []
        names = {entry["id"]: entry.get("name") for entry in entries}
        found = [{"id": ride, "name": names.get(ride) or ride} for ride in predictor.ride_ids]
        return sorted(found, key=lambda ride: ride["name"])

    @app.get("/predict")
    def predict(ride_id: str, minutes_ahead: int):
        result = predictor.predict(ride_id, minutes_ahead, clock())
        return {
            "ride_id": result.ride_id,
            "minutes_ahead": result.minutes_ahead,
            "predicted_wait": round(result.predicted_wait, 1),
            "current_wait": result.current_wait,
            "as_of": result.as_of.isoformat(),
            "model_version": result.model_version,
        }

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # This computer only. The Docker image will start uvicorn itself.
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
