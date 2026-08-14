import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def latent_clustering_metrics(x, labels, k=5, seed=0):
    x = np.asarray(x).reshape(-1, 1)
    labels = np.asarray(labels)
    pred = KMeans(n_clusters=k, n_init=50, random_state=seed).fit_predict(x)
    ari = adjusted_rand_score(labels, pred)
    nmi = normalized_mutual_info_score(labels, pred)
    sil = silhouette_score(x, pred)
    means = np.array([x[labels == c].mean() for c in range(k)])
    stds = np.array([x[labels == c].std() for c in range(k)])
    return {'ARI': ari, 'NMI': nmi, 'silhouette': sil, 'class_means': means, 'class_stds': stds, 'pred': pred}
