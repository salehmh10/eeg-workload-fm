"""Feature-only transforms. Fit a NEW instance on each permitted training set.

No subject IDs, labels, quality flags or timing metadata enter the transform.
No transform is fitted when preparing the dataset or split manifests.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FoldPreprocessor(TransformerMixin, BaseEstimator):
    def __init__(self, feature_columns, log_columns=()):
        self.feature_columns = feature_columns
        self.log_columns = log_columns

    def _numeric(self, frame):
        array = frame.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64, copy=True)
        array[~np.isfinite(array)] = np.nan
        return array

    def _log(self, array):
        for index, floor in self.log_floors_.items():
            col = array[:, index]
            # Missing stays missing. Negative values are invalid for power.
            col[col < 0] = np.nan
            array[:, index] = np.log(np.maximum(col, floor))
        return array

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(self.feature_columns, dtype=object)
        self.n_features_in_ = len(self.feature_columns)
        if not set(self.log_columns).issubset(self.feature_columns):
            raise ValueError('Log columns must belong to the explicit feature allowlist.')
        array = self._numeric(X)
        if len(array) == 0:
            raise ValueError('An empty training set is invalid.')
        self.log_floors_ = {}
        for name in self.log_columns:
            index = list(self.feature_columns).index(name)
            positive = array[:, index][array[:, index] > 0]
            self.log_floors_[index] = max(float(positive.min()) * .1, np.finfo(float).tiny) if len(positive) else 1e-30
        array = self._log(array)
        self.all_missing_ = np.isnan(array).all(axis=0)
        # Preserve dimensionality; selection based on training data is deferred.
        self.medians_ = np.asarray([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
                                   for col in array.T])
        array = np.where(np.isnan(array), self.medians_, array)
        self.mean_ = array.mean(axis=0)
        self.scale_ = array.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        self.n_samples_seen_ = len(array)
        return self

    def transform(self, X):
        check_is_fitted(self, 'mean_')
        array = self._log(self._numeric(X))
        array = np.where(np.isnan(array), self.medians_, array)
        return (array - self.mean_) / self.scale_

    def inverse_transform(self, X):
        check_is_fitted(self, 'mean_')
        array = np.asarray(X, dtype=float) * self.scale_ + self.mean_
        for index in self.log_floors_:
            array[:, index] = np.exp(array[:, index])
        return array

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'mean_')
        return self.feature_names_in_.copy()
