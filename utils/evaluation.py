import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import normalized_mutual_info_score as nmi_score
from sklearn.metrics import adjusted_rand_score as ari_score
from scipy.optimize import linear_sum_assignment


def best_map(y_true, y_pred):
    """Match predicted cluster IDs to class labels by maximum overlap."""
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    labels_true = np.unique(y_true)
    labels_pred = np.unique(y_pred)
    n_true = len(labels_true)
    n_pred = len(labels_pred)
    cost = np.zeros((n_true, n_pred), dtype=np.int64)
    for i, t in enumerate(labels_true):
        for j, p in enumerate(labels_pred):
            cost[i, j] = np.sum((y_true == t) & (y_pred == p))
    row_ind, col_ind = linear_sum_assignment(-cost)
    aligned_pred = np.zeros_like(y_pred)
    for i, j in zip(row_ind, col_ind):
        aligned_pred[y_pred == labels_pred[j]] = labels_true[i]
    return aligned_pred


def eva_cluster(y_true, pred_labels):
    """Return ACC, NMI, ARI, and macro F1 for predicted cluster labels."""
    # Align cluster IDs for accuracy and macro F1. NMI and ARI use the partition directly.
    aligned_pred = best_map(y_true, pred_labels)
    acc = accuracy_score(y_true, aligned_pred)
    f1 = f1_score(y_true, aligned_pred, average='macro')
    nmi = nmi_score(y_true, pred_labels)
    ari = ari_score(y_true, pred_labels)
    return acc, nmi, ari, f1
