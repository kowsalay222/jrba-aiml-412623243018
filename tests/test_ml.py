
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


# --------------------------------------------------
# STARTER TESTS - KEEP THESE
# --------------------------------------------------

def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# --------------------------------------------------
# MY OWN TESTS - BUG 1
# --------------------------------------------------

def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]

def test_split_and_scale_fits_only_training_data():
    import numpy as np

    X = np.array([[float(i), float(i * i)] for i in range(40)])
    y = [0] * 28 + [1] * 12

    X_train, X_test, y_train, y_test, scaler = ml_utils.split_and_scale(X, y)

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert sum(y_test) == 3
    assert X_train.mean(axis=0) == pytest.approx([0, 0], abs=1e-6)

    def test_apply_threshold_boundary_and_custom_threshold():
      assert ml_utils.apply_threshold([0.3, 0.29, 0.71], threshold=0.3) == [1, 0, 1]

def test_apply_threshold_boundary_and_custom_threshold():
    assert ml_utils.apply_threshold(
        [0.3, 0.29, 0.71], threshold=0.3
    ) == [1, 0, 1]

def test_confusion_counts_returns_correct_order():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)

def test_precision_recall_handles_zero_division():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)

    # No predicted positive cases: precision and recall must be zero.
    assert ml_utils.precision_recall(
        [1, 1, 0], [0, 0, 0]
    ) == (0.0, 0.0)

def test_f1_uses_harmonic_mean():
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0.0, 0.0) == 0.0

def test_load_raw_returns_dataframe():
    raw = prep.load_raw("data/customers.csv")
    assert isinstance(raw, pd.DataFrame)


def test_clean_text_removes_special_characters():
    assert tickets.clean_text("Hello!!! WORLD 123") == "hello world 123"


def test_encode_labels_invalid_value_raises_error():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_train_split_has_correct_sizes(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert len(X_train) == 450
    assert len(X_test) == 150


def test_churn_rate_by_returns_series(customers):
    result = prep.churn_rate_by(customers, "plan")
    assert isinstance(result, pd.Series)
    assert len(result) > 0

def test_load_raw_reads_temporary_csv(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "customer_id,name\n1,Ana\n",
        encoding="utf-8"
    )

    result = prep.load_raw(csv_path)

    assert list(result.columns) == ["customer_id", "name"]
    assert result.iloc[0]["name"] == "Ana"