"""
Regression tests for ML data-leakage controls.

These must fail if we:
- put identity / failure-mode / OSF_risk columns back into X
- random-split so the same UDI appears in train and test
- fit encoder / imputer / scaler on the full dataset or on test
"""

import numpy as np
import pandas as pd
import pytest

from ml_pipeline import (
    CONTINUOUS_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    GROUP_COLUMN,
    assert_no_forbidden_features,
    fit_train_preprocessors,
    grouped_train_test_split,
    load_and_preprocess_data,
    transform_with_preprocessors,
)


def _synthetic_ai4i(n=40, torque_shift_at=None):
    """Minimal AI4I-shaped frame with unique UDIs."""
    types = np.array(["L", "M", "H"])[(np.arange(n) % 3)]
    torque = np.full(n, 40.0, dtype=float)
    if torque_shift_at is not None:
        torque[torque_shift_at:] = 400.0
    return pd.DataFrame({
        "UDI": np.arange(1, n + 1),
        "Product ID": [f"L{10000 + i}" for i in range(n)],
        "Type": types,
        "Air temperature [K]": np.full(n, 298.1),
        "Process temperature [K]": np.full(n, 308.6),
        "Rotational speed [rpm]": np.full(n, 1500.0),
        "Torque [Nm]": torque,
        "Tool wear [min]": np.arange(n) * 2,
        "Machine failure": np.array([0, 1] * (n // 2) + [0] * (n % 2)),
        "TWF": np.zeros(n, dtype=int),
        "HDF": np.zeros(n, dtype=int),
        "PWF": np.zeros(n, dtype=int),
        "OSF": np.zeros(n, dtype=int),
        "RNF": np.zeros(n, dtype=int),
    })


class TestForbiddenFeatures:
    def test_constants_cover_ids_and_label_sources(self):
        for col in (
            "UDI",
            "Product ID",
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
            "OSF_risk",
            "OSF_threshold",
        ):
            assert col in FORBIDDEN_FEATURE_COLUMNS
        assert "OSF_risk" not in FEATURE_COLUMNS

    def test_load_excludes_forbidden_columns(self):
        X, y, df, feature_cols, groups = load_and_preprocess_data(
            dataframe=_synthetic_ai4i()
        )
        for col in FORBIDDEN_FEATURE_COLUMNS:
            assert col not in X.columns
            assert col not in feature_cols
        assert "OSF_risk" not in df.columns
        assert GROUP_COLUMN not in X.columns
        assert len(groups) == len(X) == len(y)

    def test_assert_no_forbidden_features_raises(self):
        with pytest.raises(ValueError, match="Forbidden columns"):
            assert_no_forbidden_features(["Torque [Nm]", "OSF_risk", "TWF"])


class TestGroupedSplit:
    def test_no_udi_in_both_sets(self):
        raw = _synthetic_ai4i(n=50)
        X, y, df, feature_cols, groups = load_and_preprocess_data(dataframe=raw)
        X_train, X_test, y_train, y_test, df_train, df_test = grouped_train_test_split(
            X, y, groups, df=df
        )
        train_ids = set(df_train[GROUP_COLUMN])
        test_ids = set(df_test[GROUP_COLUMN])
        assert train_ids.isdisjoint(test_ids)
        assert len(train_ids) + len(test_ids) == raw[GROUP_COLUMN].nunique()
        assert len(X_train) == len(y_train) == len(df_train)
        assert len(X_test) == len(y_test) == len(df_test)

    def test_empty_dataset_is_rejected(self):
        empty = pd.DataFrame({"Type": []})
        with pytest.raises(ValueError, match="Empty dataset"):
            grouped_train_test_split(empty, np.array([]), np.array([]))

    def test_group_length_must_match_rows(self):
        frame = pd.DataFrame({"Type": ["L", "M"]})
        with pytest.raises(ValueError, match="groups length"):
            grouped_train_test_split(frame, np.array([0, 1]), np.array([1]))

    def test_overlap_across_the_split_is_rejected(self, monkeypatch):
        frame = pd.DataFrame({"Type": ["L", "M", "H", "L"]})
        labels = np.array([0, 1, 0, 1])
        groups = np.array([1, 1, 2, 2])

        class _LeakingSplit:
            def __init__(self, **kwargs):
                pass

            def split(self, features, target, group_ids):
                yield np.array([0, 1]), np.array([1, 2])

        monkeypatch.setattr("ml_pipeline.GroupShuffleSplit", _LeakingSplit)
        with pytest.raises(RuntimeError, match="leaked"):
            grouped_train_test_split(frame, labels, groups)

    def test_entire_group_stays_on_one_side(self):
        X = pd.DataFrame({
            "Type": ["L"] * 8,
            "Air temperature [K]": np.arange(8, dtype=float),
        })
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        groups = np.array([10, 10, 20, 20, 30, 30, 40, 40])
        X_train, X_test, y_train, y_test, _, _ = grouped_train_test_split(
            X, y, groups, test_size=0.25, random_state=1
        )
        train_rows = set(X_train["Air temperature [K]"].astype(int))
        test_rows = set(X_test["Air temperature [K]"].astype(int))
        for start in (0, 2, 4, 6):
            pair = {start, start + 1}
            assert pair <= train_rows or pair <= test_rows


class TestTrainOnlyFit:
    def _typed_frame(self, n, torque):
        return pd.DataFrame({
            "Type": ["L"] * n,
            "Air temperature [K]": np.full(n, 300.0),
            "Process temperature [K]": np.full(n, 310.0),
            "Temp_diff": np.full(n, 10.0),
            "Rotational speed [rpm]": np.full(n, 1500.0),
            "Torque [Nm]": np.full(n, torque, dtype=float),
            "Tool wear [min]": np.arange(n, dtype=float),
            "Power [W]": np.full(n, 1000.0),
            "Tool_wear_Torque": np.arange(n, dtype=float) * torque,
        })

    def test_scaler_mean_is_train_not_full_dataset(self):
        X_train = self._typed_frame(30, torque=10.0)
        X_test = self._typed_frame(10, torque=1000.0)
        transformed_train, prep = fit_train_preprocessors(X_train)
        assert prep["fitted_on"] == "train_only"

        torque_idx = prep["continuous_features"].index("Torque [Nm]")
        train_mean = float(X_train["Torque [Nm]"].mean())
        full_mean = float(pd.concat([X_train, X_test])["Torque [Nm]"].mean())
        np.testing.assert_allclose(prep["scaler"].mean_[torque_idx], train_mean)
        assert abs(prep["scaler"].mean_[torque_idx] - full_mean) > 1.0

        transformed_test = transform_with_preprocessors(X_test, prep)
        assert "Type_encoded" in transformed_train.columns
        assert "Type" not in transformed_train.columns
        assert "Type_encoded" in transformed_test.columns
        # Test torque (1000) scaled with train mean/std (~10), not a full-data fit.
        assert transformed_test["Torque [Nm]"].mean() > transformed_train["Torque [Nm]"].mean() + 1

    def test_encoder_classes_come_from_train_only(self):
        X_train = self._typed_frame(20, torque=40.0)
        X_train["Type"] = "L"
        X_test = self._typed_frame(8, torque=40.0)
        X_test["Type"] = "H"  # unseen in train; must not expand encoder.classes_
        _, prep = fit_train_preprocessors(X_train)
        assert list(prep["encoder"].classes_) == ["L"]
        with pytest.raises(ValueError):
            transform_with_preprocessors(X_test, prep)

    def test_imputer_statistics_from_train(self):
        X_train = self._typed_frame(15, torque=50.0)
        expected_median = float(X_train["Torque [Nm]"].median())
        X_test = self._typed_frame(5, torque=50.0)
        X_test.loc[:, "Torque [Nm]"] = np.nan
        _, prep = fit_train_preprocessors(X_train)
        torque_idx = prep["continuous_features"].index("Torque [Nm]")
        np.testing.assert_allclose(prep["imputer"].statistics_[torque_idx], expected_median)
        filled = transform_with_preprocessors(X_test, prep)
        # After impute+scale, no NaNs remain.
        assert not filled.isnull().any().any()


class TestNoFutureLabelFeatures:
    def test_failure_mode_flags_are_not_features_on_real_csv(self):
        X, y, df, feature_cols, groups = load_and_preprocess_data()
        for col in ("TWF", "HDF", "PWF", "OSF", "RNF", "UDI", "Product ID"):
            assert col not in X.columns
        assert "OSF_risk" not in feature_cols
        assert "Type" in feature_cols
        assert len(feature_cols) == len(FEATURE_COLUMNS)
        # Group ids are unique machines
        assert len(np.unique(groups)) == len(groups)
        for col in CONTINUOUS_FEATURE_COLUMNS:
            assert col in X.columns or col == "Temp_diff"
