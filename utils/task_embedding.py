"""SVD task embeddings used by the paper-oriented QKD path."""

import torch


def append_svd_embedding(history, feature, dim):
    """Append a task feature and return all task embeddings in a common SVD space."""
    history = list(history) + [feature.detach().float()]
    X = torch.stack(history)
    center = X.mean(0, keepdim=True)
    X = X - center
    rank = min(int(dim), X.shape[0], X.shape[1])
    if rank == 0:
        return history, X, center.squeeze(0), X.new_empty((0, X.shape[1]))
    _, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return history, X @ Vh[:rank].T, center.squeeze(0), Vh[:rank]
