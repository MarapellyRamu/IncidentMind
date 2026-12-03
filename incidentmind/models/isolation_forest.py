"""Isolation Forest anomaly detection for IncidentMind feature matrices.

Fits exclusively on training feature matrices. Validation and test matrices
are scored only, never influencing the fitted model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]

from incidentmind.config import settings


class IsolationForestDetector:
    """Unsupervised anomaly detection using scikit-learn Isolation Forest.

    Fitted exclusively on training feature matrices. Validation and test
    matrices are scored only, never influencing the fitted model.
    """

    def __init__(
        self,
        contamination: float = 0.1,
        random_state: int | None = None,
        n_estimators: int = 100,
        max_samples: str | int = "auto",
        max_features: float = 1.0,
    ) -> None:
        self.contamination = contamination
        self.random_state = (
            random_state if random_state is not None else settings.random_seed
        )
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self._model: IsolationForest | None = None
        self._n_features: int | None = None
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return True if the detector has been fitted."""
        return self._fitted

    @property
    def n_features_(self) -> int:
        """Return the number of features the model was fitted on.

        Raises:
            ValueError: If called before fit().
        """
        if not self._fitted or self._n_features is None:
            raise ValueError(
                "IsolationForestDetector must be fitted before accessing n_features_"
            )
        return self._n_features

    def _validate_input(
        self, X: np.ndarray, *, allow_empty: bool = False
    ) -> None:
        """Validate input matrix shape, finiteness, and feature count.

        Args:
            X: Input feature matrix.
            allow_empty: Whether zero-sample matrices are allowed.

        Raises:
            ValueError: If X is 1D, has mismatched feature count, contains NaN,
                contains infinity, or (when not allowed) is empty.
        """
        if X.ndim != 2:
            raise ValueError(
                f"Expected 2D array, got {X.ndim}D array with shape {X.shape}"
            )
        if self._fitted and X.shape[1] != self._n_features:
            raise ValueError(
                f"Expected {self._n_features} features, got {X.shape[1]}"
            )
        if not allow_empty and X.shape[0] == 0:
            raise ValueError("Input matrix must not be empty")
        if np.isnan(X).any():
            raise ValueError("Input matrix must not contain NaN values")
        if np.isinf(X).any():
            raise ValueError("Input matrix must not contain infinity values")

    def fit(self, X: np.ndarray) -> None:
        """Fit the Isolation Forest on training data only.

        Args:
            X: Training feature matrix of shape (n_samples, n_features).

        Raises:
            ValueError: If X is empty, 1D, contains NaN/infinity, is not 2D,
                or if the detector is already fitted with a different feature count.
        """
        self._validate_input(X, allow_empty=False)
        if (
            self._fitted
            and self._n_features is not None
            and X.shape[1] != self._n_features
        ):
            raise ValueError(
                f"Detector already fitted with {self._n_features} features; "
                f"cannot fit on matrix with {X.shape[1]} features"
            )
        self._model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            max_features=self.max_features,
        )
        self._model.fit(X)
        self._n_features = X.shape[1]
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly labels: -1 for anomaly, 1 for normal.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Integer array of shape (n_samples,) with values -1 or 1.

        Raises:
            ValueError: If not fitted, X is 1D, has mismatched features,
                or contains NaN/infinity.
        """
        if not self._fitted or self._model is None:
            raise ValueError(
                "IsolationForestDetector must be fitted before calling predict()"
            )
        self._validate_input(X, allow_empty=True)
        if X.shape[0] == 0:
            return np.empty(0, dtype=int)
        result = self._model.predict(X)
        return np.asarray(result, dtype=int)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores; lower means more anomalous.

        Wraps scikit-learn's decision_function().

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Float array of shape (n_samples,).

        Raises:
            ValueError: If not fitted, X is 1D, has mismatched features,
                or contains NaN/infinity.
        """
        if not self._fitted or self._model is None:
            raise ValueError(
                "IsolationForestDetector must be fitted before calling "
                "anomaly_score()"
            )
        self._validate_input(X, allow_empty=True)
        if X.shape[0] == 0:
            return np.empty(0, dtype=float)
        result = self._model.decision_function(X)
        return np.asarray(result, dtype=float)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit on X and return anomaly labels."""
        self.fit(X)
        return self.predict(X)
