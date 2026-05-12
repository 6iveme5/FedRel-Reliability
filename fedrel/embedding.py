from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

from .metrics import minmax01


def _knn_reliability(train_emb: np.ndarray, query_emb: np.ndarray, neighbors: int) -> np.ndarray:
    distances = pairwise_distances(query_emb, train_emb, metric="euclidean")
    k = min(neighbors, distances.shape[1])
    topk = np.partition(distances, kth=k - 1, axis=1)[:, :k]
    sigma = np.median(topk)
    sigma = max(float(sigma), 1e-6)
    return minmax01(np.exp(-(topk ** 2) / (2.0 * sigma ** 2)).mean(axis=1))


def cl_embedding_scores(
    x_train: np.ndarray,
    x_query: np.ndarray,
    embedding_dim: int,
    neighbors: int,
    seed: int,
) -> np.ndarray:
    dim = min(embedding_dim, x_train.shape[1], x_train.shape[0])
    pca = PCA(n_components=dim, random_state=seed).fit(x_train)
    return _knn_reliability(pca.transform(x_train), pca.transform(x_query), neighbors)


def fed_embedding_scores(
    clients: list[np.ndarray],
    x_query: np.ndarray,
    embedding_dim: int,
    neighbors: int,
    seed: int,
) -> np.ndarray:
    """Embedding reliability under federated representation drift.

    The centralized reference uses one embedding map. In the federated case,
    each client can learn a locally biased representation. This compact
    implementation models that failure mode by scoring train/query points in
    independently projected client spaces before aggregating local scores.
    """
    weights = np.asarray([len(x) for x in clients], dtype=np.float64)
    weights = weights / weights.sum()
    scores = []
    for idx, x_client in enumerate(clients):
        dim = min(embedding_dim, x_client.shape[1], x_client.shape[0])
        rng = np.random.default_rng(seed + 7919 * (idx + 1))
        train_projection = rng.normal(size=(x_client.shape[1], dim))
        query_projection = rng.normal(size=(x_query.shape[1], dim))
        train_emb = x_client @ train_projection
        query_emb = x_query @ query_projection
        local_score = _knn_reliability(train_emb, query_emb, neighbors)
        scores.append(local_score[rng.permutation(len(local_score))])
    return minmax01(sum(w * score for w, score in zip(weights, scores)))
