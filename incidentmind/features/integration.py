"""Feature integration module for IncidentMind feature engineering.

Combines log (TF-IDF), metric, and deployment feature extractors into a single
dense feature matrix per window. TF-IDF vocabulary is fitted exclusively on
training windows to prevent leakage into validation or test data.
"""

from __future__ import annotations

import numpy as np

from incidentmind.features.deployment_features import DeploymentFeatureExtractor
from incidentmind.features.log_features import LogFeatureExtractor
from incidentmind.features.metric_features import MetricFeatureExtractor
from incidentmind.features.windowing import Window


class FeatureIntegrator:
    """Orchestrates log, metric, and deployment feature extraction.

    Fits the TF-IDF vocabulary exclusively on training windows, then concatenates
    log, metric, and deployment feature matrices column-wise for any set of
    target windows. Metric and deployment extractors use trailing intervals
    [target.end_ts - trailing_hours, target.end_ts) over history_windows to
    prevent future leakage.
    """

    def __init__(self, max_log_features: int = 100, trailing_hours: int = 1) -> None:
        self.max_log_features = max_log_features
        self.trailing_hours = trailing_hours
        self._log_extractor = LogFeatureExtractor(max_features=max_log_features)
        self._metric_extractor = MetricFeatureExtractor(
            trailing_hours=trailing_hours
        )
        self._deployment_extractor = DeploymentFeatureExtractor(
            trailing_hours=trailing_hours
        )
        self._fitted: bool = False

    @property
    def feature_names(self) -> list[str]:
        """Return concatenated feature names: log, metric, deployment."""
        return (
            self._log_extractor.feature_names
            + self._metric_extractor.feature_names
            + self._deployment_extractor.feature_names
        )

    @property
    def n_features(self) -> int:
        """Return total number of features after fitting."""
        return len(self.feature_names)

    def fit(self, train_windows: list[Window]) -> None:
        """Fit TF-IDF vocabulary on training windows only.

        Args:
            train_windows: Training windows used to build the log vocabulary.
        """
        self._log_extractor.fit(train_windows)
        self._fitted = True

    def transform(
        self,
        windows: list[Window],
        history_windows: list[Window] | None = None,
    ) -> np.ndarray:
        """Compute integrated feature matrix for target windows.

        Args:
            windows: Target windows to compute features for.
            history_windows: Source of metric/deployment records. If None,
                each extractor uses `windows` as its own history.

        Returns:
            Dense numpy array of shape (len(windows), n_features).

        Raises:
            ValueError: If called before fit().
        """
        if not self._fitted:
            raise ValueError(
                "FeatureIntegrator must be fitted before calling transform()"
            )

        if not windows:
            return np.zeros((0, self.n_features), dtype=float)

        log_matrix = self._log_extractor.transform(windows)
        metric_matrix = self._metric_extractor.transform(windows, history_windows)
        deployment_matrix = self._deployment_extractor.transform(
            windows, history_windows
        )

        return np.concatenate(
            [log_matrix, metric_matrix, deployment_matrix], axis=1
        )

    def fit_transform(self, train_windows: list[Window]) -> np.ndarray:
        """Fit on training windows and transform them."""
        self.fit(train_windows)
        return self.transform(train_windows)
