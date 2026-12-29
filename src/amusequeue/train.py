"""Train the LightGBM model.

Run python -m amusequeue.train to train it and compare it with the baselines.
This only reports scores. Saving models comes with the registry.
"""

import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import lightgbm as lgb
import pandas as pd

from amusequeue.baselines import HistoricalAverage, date_range, mae_by, persistence
from amusequeue.config import load_settings
from amusequeue.dataset import load_history, make_dataset
from amusequeue.features import FEATURE_NAMES
from amusequeue.storage import make_storage

FEATURES = list(FEATURE_NAMES)
PARAMS = {
    "objective": "regression_l1",  # minimizes absolute error, the score we report
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 500,
    "seed": 42,
    "deterministic": True,  # the same data gives the same model
    "verbosity": -1,
}
MAX_ROUNDS = 2000
EARLY_STOPPING_ROUNDS = 50

log = logging.getLogger(__name__)


def change_in_wait(table: pd.DataFrame) -> pd.Series:
    """What the model learns: how much the wait moves from what it is now."""
    return table["target"] - table["wait_now"]


def train_model(train: pd.DataFrame, val: pd.DataFrame) -> lgb.Booster:
    """Add trees until the validation error stops improving.

    The model predicts the change in wait, not the wait itself. Waits often stay
    the same, and "change by 0" is far easier for trees than copying wait_now.
    Always forecast with predict(), which adds wait_now back.
    """
    train_set = lgb.Dataset(
        train[FEATURES], label=change_in_wait(train), categorical_feature=["ride_code"]
    )
    val_set = lgb.Dataset(val[FEATURES], label=change_in_wait(val), reference=train_set)
    return lgb.train(
        PARAMS,
        train_set,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def predict(model: lgb.Booster, table: pd.DataFrame) -> pd.Series:
    """Forecast each row. A wait cannot be negative."""
    changes = model.predict(table[FEATURES], num_iteration=model.best_iteration)
    return (table["wait_now"] + changes).clip(lower=0)


def importance(model: lgb.Booster) -> pd.Series:
    """Each feature's share of the total improvement the model got from it."""
    gain = pd.Series(
        model.feature_importance("gain", iteration=model.best_iteration),
        index=model.feature_name(),
    )
    return (gain / gain.sum()).sort_values(ascending=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    observations = load_history(make_storage(settings))
    data = make_dataset(observations, settings, datetime.now(ZoneInfo(settings.park_timezone)))

    model = train_model(data.train, data.val)
    historical = HistoricalAverage(data.train, settings.park_timezone)

    print(f"Training:   {date_range(data.train)}")
    print(f"Validation: {date_range(data.val)}")
    print(f"Test:       {date_range(data.test)}")
    print(f"Trees kept: {model.best_iteration}")

    for label, table in (("Validation", data.val), ("Test", data.test)):
        predictions = {
            "lightgbm": predict(model, table),
            "persistence": persistence(table),
            "historical": historical.predict(table),
        }
        print(f"\n{label} mean absolute error in minutes, by horizon (holiday period)")
        print(mae_by(table, predictions, "minutes_ahead").round(2).to_string())

    print("\nFeature importance (share of total gain)")
    print(importance(model).map("{:.1%}".format).to_string())

    weekdays = data.train.drop_duplicates("park_day")["day_of_week"].value_counts()
    print(
        f"\nDay-of-week effects are weak: training has only {weekdays.min()} to "
        f"{weekdays.max()} examples of each weekday."
    )


if __name__ == "__main__":
    main()
