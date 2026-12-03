"""TF-IDF log feature extraction for IncidentMind feature engineering."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]

from incidentmind.features.windowing import Window


class LogFeatureExtractor:
    """TF-IDF feature extraction from log messages in service-level windows.

    Vocabulary is fitted exclusively on training windows to prevent leakage
    into validation or test data.
    """

    def __init__(self, max_features: int = 100) -> None:
        self.max_features = max_features
        self._vectorizer: TfidfVectorizer | None = None
        self._fitted: bool = False
        self._has_vocabulary: bool = False

    @property
    def feature_names(self) -> list[str]:
        """Return fitted feature names (vocabulary terms). Empty if no vocabulary."""
        if not self._fitted or self._vectorizer is None:
            return []
        if not self._has_vocabulary:
            return []
        names: list[str] = [
            str(name) for name in self._vectorizer.get_feature_names_out()
        ]
        return names

    @property
    def n_features(self) -> int:
        """Return number of fitted features. Zero if no vocabulary."""
        return len(self.feature_names)

    def fit(self, train_windows: list[Window]) -> None:
        """Fit TF-IDF vocabulary on training windows only.

        Raises ValueError only for unrelated fit failures; empty-vocabulary
        conditions are caught and recorded as empty state.
        """
        documents: list[str] = [self._window_document(w) for w in train_windows]
        vectorizer: TfidfVectorizer = TfidfVectorizer(
            max_features=self.max_features
        )
        try:
            vectorizer.fit(documents)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            self._vectorizer = vectorizer
            self._fitted = True
            self._has_vocabulary = False
            return
        self._vectorizer = vectorizer
        self._fitted = True
        self._has_vocabulary = True

    def transform(self, windows: list[Window]) -> np.ndarray:
        """Transform windows into dense TF-IDF feature matrix.

        Raises ValueError if called before fit().
        Returns np.zeros((n_windows, 0), dtype=float) if empty vocabulary.
        Otherwise returns shape (n_windows, n_features).
        """
        if not self._fitted or self._vectorizer is None:
            raise ValueError(
                "LogFeatureExtractor must be fitted before calling transform()"
            )
        if not self._has_vocabulary:
            return np.zeros((len(windows), 0), dtype=float)
        documents: list[str] = [self._window_document(w) for w in windows]
        result = self._vectorizer.transform(documents)
        matrix: np.ndarray = result.toarray()
        return matrix

    def fit_transform(self, train_windows: list[Window]) -> np.ndarray:
        """Fit on training windows and transform them."""
        self.fit(train_windows)
        return self.transform(train_windows)

    def _window_document(self, window: Window) -> str:
        """Join window log messages into a single document string."""
        return " ".join(window.logs)
