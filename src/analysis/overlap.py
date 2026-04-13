import numpy as np
from sklearn.neighbors import NearestNeighbors


def knn_overlap_index(X, y, minority_label=1, k=5):

    y = np.asarray(y)
    X = np.asarray(X)

    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1)
    nn.fit(X)
    min_mask = (y == minority_label)
    if not min_mask.any():
        return np.nan

    X_min = X[min_mask]
    neighbors = nn.kneighbors(X_min, return_distance=False)
    neigh_idx = neighbors[:, 1:]

    neigh_labels = y[neigh_idx]
    overlap_per_point = np.mean(neigh_labels != minority_label, axis=1)

    return float(np.mean(overlap_per_point))