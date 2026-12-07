"""Evaluate model embeddings with KMeans."""

import numpy as np
from sklearn.cluster import KMeans

from utils.evaluation import eva_cluster


def evaluate_embedding(args, y_true, embedding, init_centers=None):
    """Return clustering metrics and fitted centers for the embeddings."""
    embedding = np.nan_to_num(embedding)
    kmeans_n_init = int(getattr(args, "kmeans_n_init", 20))
    if init_centers is None:
        kmeans = KMeans(
            n_clusters=args.num_classes,
            n_init=kmeans_n_init,
        )
    else:
        kmeans = KMeans(
            n_clusters=args.num_classes,
            init=init_centers,
            n_init=1,
        )
    kmeans.fit(embedding)
    metrics = eva_cluster(y_true, kmeans.labels_)
    return (*metrics, kmeans.cluster_centers_)
