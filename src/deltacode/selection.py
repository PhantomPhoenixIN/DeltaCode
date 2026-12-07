"""Training-only unsupervised named feature selection."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class CompactBasis(BaseEstimator, TransformerMixin):
    def __init__(self, budget=45, correlation=0.95):
        self.budget = budget
        self.correlation = correlation

    def fit(self, X, y=None):
        matrix = np.asarray(X, dtype=float)
        self.n_features_in_ = matrix.shape[1]
        self.names_ = np.asarray(getattr(X, "columns", range(self.n_features_in_)))
        selected = []
        audit = []
        for index, column in enumerate(matrix.T):
            observed = np.isfinite(column)
            if not observed.any() or np.ptp(column[observed]) == 0:
                audit.append((index, "unavailable_or_constant", None))
                continue
            duplicate = None
            for existing in selected:
                other = matrix[:, existing]
                if not np.array_equal(observed, np.isfinite(other)):
                    continue
                if abs(np.corrcoef(column[observed], other[observed])[0, 1]) >= self.correlation:
                    duplicate = existing
                    break
            if duplicate is not None:
                audit.append((index, "redundant", duplicate))
            elif len(selected) >= self.budget:
                audit.append((index, "budget", None))
            else:
                selected.append(index)
                audit.append((index, "selected", None))
        if not selected:
            raise ValueError("No eligible training columns")
        self.selected_ = selected
        self.audit_ = audit
        return self

    def transform(self, X):
        check_is_fitted(self)
        matrix = np.asarray(X, dtype=float)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError("Feature inventory differs from the fitted training inventory")
        if hasattr(X, "columns") and not np.array_equal(self.names_, X.columns):
            raise ValueError("Feature names or order differ from training")
        return matrix[:, self.selected_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.names_[self.selected_]
