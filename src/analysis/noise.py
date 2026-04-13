import numpy as np


def minority_variance(X, y, minority_label=1):

    y = np.asarray(y)
    X = np.asarray(X)

    X_min = X[y == minority_label]
    if len(X_min) == 0:
        return np.nan

    return float(np.mean(np.var(X_min, axis=0)))