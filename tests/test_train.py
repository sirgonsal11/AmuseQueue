import numpy as np
import pandas as pd

from amusequeue.train import FEATURES, importance, predict, train_model


def made_up_table(seed, rows=2000):
    """Two rides: one keeps its wait, the other's wait grows by 20."""
    random = np.random.default_rng(seed)
    table = pd.DataFrame({name: random.integers(0, 60, rows) for name in FEATURES})
    table["ride_code"] = random.integers(0, 2, rows)
    table["target"] = table["wait_now"] + 20 * table["ride_code"]
    return table


def test_model_learns_a_simple_pattern():
    test = made_up_table(3)

    model = train_model(made_up_table(1), made_up_table(2))
    error = (predict(model, test) - test["target"]).abs().mean()

    assert error < 5
    # Only the ride decides how much the wait changes.
    assert importance(model).index[0] == "ride_code"


def test_predict_adds_the_current_wait_back():
    model = train_model(made_up_table(1), made_up_table(2))
    # A wait far outside anything seen in training: only adding it back gets close.
    row = made_up_table(3, rows=1).assign(wait_now=500, ride_code=1)

    assert abs(predict(model, row).iloc[0] - 520) < 5


def test_predictions_are_never_negative():
    train, val = made_up_table(1), made_up_table(2)
    train["target"] -= 100
    val["target"] -= 100

    model = train_model(train, val)

    assert predict(model, made_up_table(3)).min() >= 0


def test_same_data_gives_the_same_predictions():
    train, val, test = made_up_table(1), made_up_table(2), made_up_table(3)

    first = predict(train_model(train, val), test)
    second = predict(train_model(train, val), test)

    pd.testing.assert_series_equal(first, second)
