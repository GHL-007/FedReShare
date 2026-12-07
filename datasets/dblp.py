"""Load and preprocess the DBLP metapath views."""

from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp
import torch


DATA_DIR = Path(__file__).resolve().parent / "data" / "dblp"
DATA_PATH = DATA_DIR / "DBLP4057_GAT_with_idx.mat"
REQUIRED_MAT_FIELDS = ("features", "net_APTPA", "net_APCPA", "net_APA", "label")


def row_normalize(matrix: sp.spmatrix) -> sp.csr_matrix:
    matrix = matrix.tocsr().astype(np.float32)
    row_sum = np.asarray(matrix.sum(axis=1)).reshape(-1)
    inverse = np.zeros_like(row_sum, dtype=np.float32)
    np.divide(1.0, row_sum, out=inverse, where=row_sum > 0)
    return sp.diags(inverse).dot(matrix).tocsr()


def structure_encoding(features: torch.Tensor, adjacency) -> torch.Tensor:
    """Add the one-step return probability and clipped degree encoding."""

    if sp.issparse(adjacency):
        binary = adjacency.tocsr().astype(bool).astype(np.float32)
    else:
        binary = sp.csr_matrix(np.asarray(adjacency) != 0, dtype=np.float32)

    degrees = np.asarray(binary.sum(axis=1)).reshape(-1)
    safe_degrees = np.maximum(degrees, 1.0)
    random_walk_diagonal = binary.diagonal() / safe_degrees

    degree_bins = features.shape[1] - 1
    if degree_bins < 1:
        raise ValueError("DBLP features must contain at least two columns.")
    clipped = np.clip(degrees, 1, degree_bins).astype(np.int64) - 1
    degree_encoding = np.zeros((binary.shape[0], degree_bins), dtype=np.float32)
    degree_encoding[np.arange(binary.shape[0]), clipped] = 1.0

    encoding = np.concatenate(
        [random_walk_diagonal.astype(np.float32)[:, None], degree_encoding],
        axis=1,
    )
    return features + torch.from_numpy(encoding).to(features.device)


def normalize_adjacency(
    adjacency,
    device: torch.device,
) -> torch.Tensor:
    """Symmetrize, add self-loops, and row-normalize one graph view."""

    if sp.issparse(adjacency):
        matrix = adjacency.tocsr().astype(np.float32)
    else:
        matrix = sp.csr_matrix(np.asarray(adjacency, dtype=np.float32))

    matrix = matrix.maximum(matrix.T)
    matrix = matrix + sp.eye(matrix.shape[0], dtype=np.float32, format="csr")
    matrix = row_normalize(matrix)

    dense = torch.from_numpy(matrix.toarray().astype(np.float32)).to(device)
    return torch.nan_to_num(dense, nan=0.0, posinf=0.0, neginf=0.0)


def load_dblp(args):
    """Load the metapath views and shared evaluation labels."""

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"DBLP dataset not found: {DATA_PATH}\n"
            "Place DBLP4057_GAT_with_idx.mat in datasets/data/dblp/."
        )

    mat_data = scipy.io.loadmat(DATA_PATH)
    missing = [name for name in REQUIRED_MAT_FIELDS if name not in mat_data]
    if missing:
        raise KeyError(f"DBLP MATLAB file is missing fields: {', '.join(missing)}")

    raw_features = mat_data["features"]
    if sp.issparse(raw_features):
        raw_features = raw_features.toarray()
    raw_features = np.nan_to_num(
        np.asarray(raw_features, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    features = torch.from_numpy(raw_features).to(args.device)

    raw_views = [
        mat_data["net_APTPA"],
        mat_data["net_APCPA"],
        mat_data["net_APA"],
    ]
    node_count = features.shape[0]
    for index, adjacency in enumerate(raw_views, start=1):
        if adjacency.shape != (node_count, node_count):
            raise ValueError(
                f"DBLP view {index} has shape {adjacency.shape}; "
                f"expected {(node_count, node_count)}."
            )

    args.n_clients = 3
    args.num_classes = 4

    view_features = [
        structure_encoding(features, adjacency) for adjacency in raw_views
    ]
    view_adjacencies = [
        normalize_adjacency(adjacency, args.device)
        for adjacency in raw_views
    ]

    labels = mat_data["label"]
    if sp.issparse(labels):
        labels = labels.toarray()
    labels = np.asarray(labels)
    if labels.ndim == 2 and labels.shape[1] == args.num_classes:
        labels = np.argmax(labels, axis=1)
    elif labels.ndim == 2 and labels.shape[0] == args.num_classes:
        labels = np.argmax(labels, axis=0)
    else:
        labels = labels.reshape(-1)
    if labels.shape[0] != node_count:
        raise ValueError(
            f"DBLP label count {labels.shape[0]} does not match {node_count} nodes."
        )
    labels = torch.from_numpy(labels.astype(np.int64)).to(args.device)
    return view_features, view_adjacencies, labels
