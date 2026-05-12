from __future__ import annotations

import numpy as np

from .metrics import minmax01


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def random_hyperplanes(dim: int, bits: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((bits, dim)).astype(np.float32)


def hash_bits(x: np.ndarray, planes: np.ndarray) -> np.ndarray:
    return (l2_normalize(x) @ planes.T) >= 0


def hamming_distances(query_bits: np.ndarray, train_bits: np.ndarray) -> np.ndarray:
    return np.logical_xor(query_bits[:, None, :], train_bits[None, :, :]).sum(axis=2).astype(np.float32)


def rhh_scores(
    x_train: np.ndarray,
    x_query: np.ndarray,
    bits: int,
    neighbors: int,
    seed: int,
    alpha: float | None = None,
) -> dict[str, np.ndarray]:
    planes = random_hyperplanes(x_train.shape[1], bits, seed)
    return rhh_scores_with_planes(x_train, x_query, planes, neighbors, alpha)


def rhh_scores_with_planes(
    x_train: np.ndarray,
    x_query: np.ndarray,
    planes: np.ndarray,
    neighbors: int,
    alpha: float | None = None,
) -> dict[str, np.ndarray]:
    train_bits = hash_bits(x_train, planes)
    query_bits = hash_bits(x_query, planes)
    distances = hamming_distances(query_bits, train_bits)
    k = min(neighbors, distances.shape[1])
    topk = np.partition(distances, kth=k - 1, axis=1)[:, :k]
    nearest = topk.min(axis=1)
    if alpha is None:
        median = np.median(topk[:, 0])
        alpha = np.log(2.0) / max(float(median), 1.0)

    exact_counts = (distances == 0).sum(axis=1).astype(np.float64)
    radius = np.percentile(distances, 5)
    adaptive_counts = (distances <= radius).sum(axis=1).astype(np.float64)
    return {
        "s_nn_global": minmax01(-nearest),
        "s_knn_global": minmax01(-topk.mean(axis=1)),
        "s_kernel_global": minmax01(np.exp(-alpha * topk).mean(axis=1)),
        "s_count_global": minmax01(exact_counts),
        "s_count_adapt_global": minmax01(adaptive_counts),
    }


def fed_rhh_scores(
    clients: list[np.ndarray],
    x_query: np.ndarray,
    bits: int,
    neighbors: int,
    seed: int,
    alpha: float | None = None,
) -> dict[str, np.ndarray]:
    planes = random_hyperplanes(x_query.shape[1], bits, seed)
    local = [rhh_scores_with_planes(x_client, x_query, planes, neighbors, alpha) for x_client in clients]
    weights = np.asarray([len(x) for x in clients], dtype=np.float64)
    weights = weights / weights.sum()
    keys = local[0].keys()
    return {
        key: minmax01(sum(w * scores[key] for w, scores in zip(weights, local)))
        for key in keys
    }
