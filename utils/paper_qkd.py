"""Core components from the QKD paper (task embeddings and TIKD loss)."""

import torch
from torch.nn import functional as F


def adapter_task_embedding(adapter, svd_dim=12):
    """Build a normalized task vector from an adapter using truncated SVD."""
    if hasattr(adapter, "__iter__"):
        rows = []
        for layer in adapter:
            if hasattr(layer, "up_proj"):
                rows.append(layer.up_proj.weight.detach().float().mean(dim=1))
        if rows:
            matrix = torch.stack(rows, dim=0)
            _, s, vh = torch.linalg.svd(matrix, full_matrices=False)
            rank = min(svd_dim, s.numel())
            embedding = (vh[:rank] * s[:rank, None]).mean(dim=0)
            return F.normalize(embedding, dim=0)
    vectors = [p.detach().float().reshape(-1) for p in adapter.parameters()]
    matrix = torch.stack(vectors, dim=1)
    rank = min(svd_dim, matrix.shape[0], matrix.shape[1])
    u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
    embedding = (u[:, :rank] * s[:rank]).mean(dim=1)
    return F.normalize(embedding, dim=0)


def task_relevance(sample_features, task_embeddings, temperature=1.0):
    """Return sample-to-task relevance coefficients from normalized embeddings."""
    sample_features = F.normalize(sample_features.float(), dim=-1)
    task_embeddings = F.normalize(task_embeddings.float(), dim=-1)
    scores = sample_features @ task_embeddings.t()
    return F.softmax(scores / temperature, dim=-1)


def weighted_task_kl(old_logits, new_logits, relevance, temperature=1.0):
    """Compute the paper's relevance-weighted KL distillation loss."""
    old_prob = F.softmax(old_logits / temperature, dim=-1).detach()
    new_log_prob = F.log_softmax(new_logits / temperature, dim=-1)
    if old_prob.ndim != 3 or relevance.ndim != 2:
        raise ValueError("old_logits must be [batch, tasks, classes] and relevance [batch, tasks]")
    per_task = (old_prob * (old_prob.clamp_min(1e-8).log() - new_log_prob.unsqueeze(1))).sum(dim=-1)
    return (per_task * relevance).sum(dim=1).mean() * (temperature ** 2)


def sparsity_loss(relevance):
    """L1 sparsity regularizer from the paper."""
    return relevance.abs().mean()
