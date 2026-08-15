import itertools
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def _best_cluster_accuracy(labels, pred, k):
    """Permutation-invariant clustering accuracy for small k."""
    labels = np.asarray(labels, dtype=int)
    pred = np.asarray(pred, dtype=int)
    conf = np.zeros((k, k), dtype=np.int64)
    for yt, yp in zip(labels, pred):
        if 0 <= yt < k and 0 <= yp < k:
            conf[yt, yp] += 1
    best = 0
    # k=5 in these experiments, so exhaustive matching is tiny (5! = 120).
    for perm in itertools.permutations(range(k)):
        score = sum(conf[true_k, perm[true_k]] for true_k in range(k))
        best = max(best, score)
    return best / max(1, len(labels))


def _petal_r2(x, labels):
    """Fraction of latent variance explained by true petal membership."""
    x = np.asarray(x, dtype=float).reshape(-1)
    labels = np.asarray(labels)
    grand = x.mean()
    total = np.sum((x - grand) ** 2)
    if total <= 1e-15:
        return 0.0
    within = 0.0
    for c in np.unique(labels):
        vals = x[labels == c]
        within += np.sum((vals - vals.mean()) ** 2)
    return float(max(0.0, 1.0 - within / total))


def _min_gap_over_pooled_sd(x, labels):
    """Strict 1D separation: smallest petal-mean gap / pooled within-petal SD."""
    x = np.asarray(x, dtype=float).reshape(-1)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    means = np.sort(np.array([x[labels == c].mean() for c in classes], dtype=float))
    if len(means) < 2:
        return np.nan
    min_gap = float(np.diff(means).min())
    within_ss = 0.0
    within_df = 0
    for c in classes:
        vals = x[labels == c]
        within_ss += float(np.sum((vals - vals.mean()) ** 2))
        within_df += max(0, len(vals) - 1)
    pooled_sd = np.sqrt(within_ss / max(1, within_df))
    return float(min_gap / max(pooled_sd, 1e-12))


def latent_clustering_metrics(x, labels, k=5, seed=0):
    """Post-hoc latent-quality diagnostics; labels are never used for training.

    ARI/NMI/cluster accuracy compare 5-means on x to hidden petal labels.
    Petal R^2 and true-petal silhouette directly quantify whether each petal
    occupies a compact, distinct region of the 1D latent coordinate.
    """
    x = np.asarray(x).reshape(-1, 1)
    labels = np.asarray(labels)
    pred = KMeans(n_clusters=k, n_init=50, random_state=seed).fit_predict(x)
    ari = adjusted_rand_score(labels, pred)
    nmi = normalized_mutual_info_score(labels, pred)
    sil_kwargs = {}
    if len(x) > 1000:
        # Silhouette is O(N^2); use a deterministic 1000-point subsample at
        # large N while keeping ARI/NMI/accuracy/R2 exact on all observations.
        sil_kwargs = {'sample_size': 1000, 'random_state': seed}
    km_sil = silhouette_score(x, pred, **sil_kwargs)
    true_sil = silhouette_score(x, labels, **sil_kwargs)
    means = np.array([x[labels == c].mean() for c in range(k)])
    stds = np.array([x[labels == c].std() for c in range(k)])
    return {
        'ARI': float(ari),
        'NMI': float(nmi),
        'cluster_accuracy': float(_best_cluster_accuracy(labels, pred, k)),
        'kmeans_silhouette': float(km_sil),
        'true_petal_silhouette': float(true_sil),
        'petal_r2': _petal_r2(x, labels),
        'min_gap_over_pooled_sd': _min_gap_over_pooled_sd(x, labels),
        'class_means': means,
        'class_stds': stds,
        'pred': pred,
    }
