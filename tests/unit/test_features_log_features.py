"""Unit tests for TF-IDF log feature extraction."""

from datetime import datetime

import numpy as np
import pytest

from incidentmind.features.log_features import LogFeatureExtractor
from incidentmind.features.windowing import Window, WindowKey


def _make_window(messages: list[str], start_minute: int = 0) -> Window:
    start_iso = f"2024-01-01T00:{start_minute:02d}:00"
    return Window(
        key=WindowKey(start_iso=start_iso, service="api-gateway"),
        start_ts=datetime(2024, 1, 1, 0, start_minute, 0),
        end_ts=datetime(2024, 1, 1, 0, start_minute + 5, 0),
        logs=list(messages),
        metrics=[],
        deployments=[],
    )


def test_fit_transform_returns_correct_shape() -> None:
    train_windows = [
        _make_window(["error connection timeout", "error database error"]),
        _make_window(
            ["info request completed", "info cache hit"], start_minute=5
        ),
    ]
    extractor = LogFeatureExtractor()
    matrix = extractor.fit_transform(train_windows)
    assert matrix.shape[0] == 2
    assert matrix.shape[1] > 0


def test_transform_without_fit_raises_valueerror() -> None:
    extractor = LogFeatureExtractor()
    windows = [_make_window(["some log message"])]
    with pytest.raises(ValueError):
        extractor.transform(windows)


def test_feature_names_after_fit() -> None:
    train_windows = [_make_window(["error connection timeout"])]
    extractor = LogFeatureExtractor()
    extractor.fit(train_windows)
    names = extractor.feature_names
    assert isinstance(names, list)
    assert len(names) > 0
    assert all(isinstance(name, str) for name in names)


def test_n_features_matches_feature_names_length() -> None:
    train_windows = [_make_window(["error connection timeout"])]
    extractor = LogFeatureExtractor()
    extractor.fit(train_windows)
    assert extractor.n_features == len(extractor.feature_names)


def test_empty_windows_produce_zero_vectors() -> None:
    train_windows = [_make_window(["error connection timeout"])]
    extractor = LogFeatureExtractor()
    extractor.fit(train_windows)
    empty_window = _make_window([])
    matrix = extractor.transform([empty_window])
    assert matrix.shape == (1, extractor.n_features)
    assert np.all(matrix == 0.0)


def test_train_val_test_same_dimensionality() -> None:
    train_windows = [_make_window(["error connection timeout"])]
    val_windows = [_make_window(["warn slow query"])]
    test_windows = [_make_window(["info request completed"])]
    extractor = LogFeatureExtractor()
    extractor.fit(train_windows)
    train_matrix = extractor.transform(train_windows)
    val_matrix = extractor.transform(val_windows)
    test_matrix = extractor.transform(test_windows)
    assert train_matrix.shape[1] == val_matrix.shape[1] == test_matrix.shape[1]


def test_no_refit_on_transform_deterministic() -> None:
    train_windows = [_make_window(["error connection timeout"])]
    extractor = LogFeatureExtractor()
    extractor.fit(train_windows)
    matrix1 = extractor.transform(train_windows)
    matrix2 = extractor.transform(train_windows)
    np.testing.assert_array_equal(matrix1, matrix2)


def test_deterministic_output_across_runs() -> None:
    train_windows = [_make_window(["error connection timeout"])]
    extractor1 = LogFeatureExtractor()
    extractor2 = LogFeatureExtractor()
    matrix1 = extractor1.fit_transform(train_windows)
    matrix2 = extractor2.fit_transform(train_windows)
    np.testing.assert_array_equal(matrix1, matrix2)
    assert extractor1.feature_names == extractor2.feature_names


def test_leakage_token_not_in_feature_names() -> None:
    train_windows = [_make_window(["alpha token appears in training"])]
    _make_window(["validationtokenxyz appears only in validation"])
    extractor = LogFeatureExtractor()
    extractor.fit(train_windows)
    assert "validationtokenxyz" not in extractor.feature_names


def test_empty_training_windows_zero_dimensional() -> None:
    extractor = LogFeatureExtractor()
    extractor.fit([])
    windows = [_make_window(["some log message"])]
    matrix = extractor.transform(windows)
    assert matrix.shape == (1, 0)


def test_all_empty_training_documents_zero_dimensional() -> None:
    train_windows = [_make_window([]), _make_window([])]
    extractor = LogFeatureExtractor()
    extractor.fit(train_windows)
    windows = [_make_window(["some log message"])]
    matrix = extractor.transform(windows)
    assert matrix.shape == (1, 0)


def test_zero_dimensional_output_shape() -> None:
    extractor = LogFeatureExtractor()
    extractor.fit([])
    windows = [
        _make_window(["message one"]),
        _make_window(["message two"]),
    ]
    matrix = extractor.transform(windows)
    assert matrix.shape == (2, 0)
    assert matrix.dtype == np.float64


def test_fit_sets_fitted_flag_even_when_empty() -> None:
    extractor = LogFeatureExtractor()
    extractor.fit([])
    windows = [_make_window(["some log message"])]
    matrix = extractor.transform(windows)
    assert matrix.shape == (1, 0)


def test_unrelated_valueerror_is_reraised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_windows = [_make_window(["error connection timeout"])]

    def fake_fit(self, documents: list[str]) -> None:
        raise ValueError("invalid configuration")

    monkeypatch.setattr(
        "incidentmind.features.log_features.TfidfVectorizer.fit", fake_fit
    )

    extractor = LogFeatureExtractor()
    with pytest.raises(ValueError, match="invalid configuration"):
        extractor.fit(train_windows)
