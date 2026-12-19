"""Формулы для числовых столбцов, общие для ноутбука и Streamlit."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class AddFeatures(TransformerMixin, BaseEstimator):
    """Добавить норму вектора, логарифмы и отношения выбранных столбцов."""

    def __init__(self, axes=(), log_cols=(), ratios=()):
        self.axes = axes
        self.log_cols = log_cols
        self.ratios = ratios

    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        result = X.copy()
        if self.axes:
            vectors = X[list(self.axes)].to_numpy(dtype=float, na_value=np.nan)
            result["vector_norm"] = np.linalg.norm(vectors, axis=1)
        for column in self.log_cols:
            if (X[column] < 0).any():
                raise ValueError(f"Для log1p выбран столбец с отрицательными значениями: {column}")
            result[f"{column}_log"] = np.log1p(X[column])
        for numerator, denominator in self.ratios:
            divisor = X[denominator].replace(0, np.nan)
            result[f"{numerator}_per_{denominator}"] = X[numerator] / divisor
        return result
