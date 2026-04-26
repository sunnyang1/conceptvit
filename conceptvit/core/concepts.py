"""Concept clustering and hierarchical tree management for ConceptViT.

Implements two-stage ASE-Clustering (Adaptive-Split-Equalize) and a lightweight
incremental concept tree.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def asec_cluster(
    features: torch.Tensor,
    num_clusters: int = 128,
    max_iters: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-stage ASE clustering: balanced coarse init + k-means refinement.

    Stage 1 – Coarse balanced clustering:
        Features are split into ``num_clusters`` contiguous chunks (as evenly as
        possible).  The mean of each chunk becomes an initial centre.

    Stage 2 – K-means refinement:
        Standard Lloyd iteration using pure tensor ops (no Python loops over
        samples).  Convergence is dictated by ``max_iters``.

    Parameters
    ----------
    features:
        Input features of shape ``[N, D]``.
    num_clusters:
        Desired number of clusters ``C``.
    max_iters:
        Maximum Lloyd iterations for the refinement stage.

    Returns
    -------
    torch.Tensor
        Cluster centres ``[C, D]``.
    torch.Tensor
        Hard assignment indices ``[N]`` (integer in ``[0, C)``).
    """
    n, d = features.shape
    if n < num_clusters:
        raise ValueError(
            f"num_clusters ({num_clusters}) must not exceed number of samples ({n})"
        )

    # ------------------------------------------------------------------
    # Stage 1: fast balanced coarse clustering
    # ------------------------------------------------------------------
    # Split evenly – some chunks may have one extra sample.
    base_size = n // num_clusters
    remainder = n % num_clusters
    chunks: list[torch.Tensor] = []
    start = 0
    for i in range(num_clusters):
        size = base_size + (1 if i < remainder else 0)
        end = start + size
        chunk = features[start:end]
        chunks.append(chunk.mean(dim=0, keepdim=True))
        start = end
    centers = torch.cat(chunks, dim=0)  # [C, D]

    # ------------------------------------------------------------------
    # Stage 2: k-means refinement
    # ------------------------------------------------------------------
    for _ in range(max_iters):
        # Compute squared Euclidean distances [N, C] in one shot.
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x·c
        x_norm = features.pow(2).sum(dim=-1, keepdim=True)          # [N, 1]
        c_norm = centers.pow(2).sum(dim=-1, keepdim=True).t()       # [1, C]
        dists = x_norm + c_norm - 2.0 * (features @ centers.t())    # [N, C]

        assignments = dists.argmin(dim=-1)                         # [N]

        # Recompute centres via scatter + count.  Handle empty clusters by
        # keeping the previous centre (detected where count == 0).
        one_hot = torch.zeros(n, num_clusters, device=features.device, dtype=features.dtype)
        one_hot.scatter_(1, assignments.unsqueeze(-1), 1.0)

        counts = one_hot.sum(dim=0, keepdim=True).t()              # [C, 1]
        new_centers = (one_hot.t() @ features) / counts.clamp(min=1.0)  # [C, D]

        # Preserve old centre for any empty cluster.
        empty_mask = (counts.squeeze(-1) == 0).unsqueeze(-1)       # [C, 1]
        centers = torch.where(empty_mask, centers, new_centers)

    # Final assignment with updated centres.
    x_norm = features.pow(2).sum(dim=-1, keepdim=True)
    c_norm = centers.pow(2).sum(dim=-1, keepdim=True).t()
    dists = x_norm + c_norm - 2.0 * (features @ centers.t())
    assignments = dists.argmin(dim=-1)

    return centers, assignments


class ConceptTree:
    """Lightweight hierarchical concept tree with incremental updates.

    Each node stores a representative centroid and a count of samples that
    have been merged into it.
    """

    def __init__(self) -> None:
        """Initialise an empty concept tree."""
        # Nodes are stored as a list of dicts for simplicity and mutability.
        self.nodes: list[dict[str, Any]] = []

    def _compute_similarities(self, features: torch.Tensor) -> torch.Tensor:
        """Cosine similarity between ``features`` and all node centroids.

        Parameters
        ----------
        features:
            Tensor of shape ``[N, D]``.

        Returns
        -------
        torch.Tensor
            Similarities of shape ``[N, len(nodes)]``.
        """
        if not self.nodes:
            return torch.empty(features.size(0), 0, device=features.device, dtype=features.dtype)

        centroids = torch.stack([node["centroid"] for node in self.nodes])  # [M, D]
        # Normalised cosine similarity.
        features_norm = F.normalize(features, dim=-1)
        centroids_norm = F.normalize(centroids, dim=-1)
        return features_norm @ centroids_norm.t()  # [N, M]

    def merge(self, indices: torch.Tensor, features: torch.Tensor) -> None:
        """Merge ``features`` into existing nodes identified by ``indices``.

        The centroid is updated as an online running mean:
        ``new_mu = (count * old_mu + sum(new)) / (count + num_new)``.

        Parameters
        ----------
        indices:
            Node index for each feature, shape ``[N]``.
        features:
            Features to merge, shape ``[N, D]``.
        """
        # Aggregate per-node sums and counts via scatter.
        num_nodes = len(self.nodes)
        device = features.device
        dtype = features.dtype

        one_hot = torch.zeros(
            features.size(0), num_nodes, device=device, dtype=dtype
        )
        one_hot.scatter_(1, indices.unsqueeze(-1).clamp(min=0, max=num_nodes - 1), 1.0)

        # Sum of features per node [num_nodes, D].
        node_sums = one_hot.t() @ features
        # Number of incoming features per node [num_nodes].
        incoming_counts = one_hot.sum(dim=0)

        for i in range(num_nodes):
            if incoming_counts[i].item() == 0:
                continue
            old_count = self.nodes[i]["count"]
            old_centroid = self.nodes[i]["centroid"]
            new_sum = node_sums[i]
            new_count = old_count + incoming_counts[i].item()
            new_centroid = (old_count * old_centroid + new_sum) / new_count
            self.nodes[i]["centroid"] = new_centroid
            self.nodes[i]["count"] = new_count

    def split(self, features: torch.Tensor) -> None:
        """Create new leaf nodes from ``features`` (one node per feature)."""
        for feat in features:
            self.nodes.append({"centroid": feat.clone(), "count": 1})

    def get_centroids(self) -> torch.Tensor | None:
        """Return stacked centroids ``[M, D]`` or ``None`` if empty."""
        if not self.nodes:
            return None
        return torch.stack([node["centroid"] for node in self.nodes])

    def __len__(self) -> int:
        return len(self.nodes)


def hierarchical_online_cluster(
    features: torch.Tensor,
    prev_tree: ConceptTree | None = None,
    thresholds: tuple[float, float] = (0.5, 0.3),
) -> ConceptTree:
    """Incrementally update a concept tree with new feature vectors.

    For each incoming feature:
    * If max similarity to an existing node >= ``thresholds[0]``, merge it into
      that node.
    * If max similarity < ``thresholds[1]``, create a new leaf node (split).
    * Otherwise (in the dead zone), the feature is ignored.

    Parameters
    ----------
    features:
        New feature batch ``[N, D]``.
    prev_tree:
        Existing tree or ``None`` to start fresh.
    thresholds:
        ``(merge_threshold, split_threshold)``.  Must satisfy
        ``merge_threshold >= split_threshold``.

    Returns
    -------
    ConceptTree
        Updated (or newly created) concept tree.
    """
    merge_thr, split_thr = thresholds
    if merge_thr < split_thr:
        raise ValueError(
            f"merge_threshold ({merge_thr}) must be >= split_threshold ({split_thr})"
        )

    tree = prev_tree if prev_tree is not None else ConceptTree()

    if tree.nodes:
        sims = tree._compute_similarities(features)  # [N, M]
        max_sim, max_idx = sims.max(dim=-1)         # [N]

        # Merge candidates.
        merge_mask = max_sim >= merge_thr
        if merge_mask.any():
            merge_indices = max_idx[merge_mask]
            merge_features = features[merge_mask]
            tree.merge(merge_indices, merge_features)

        # Split candidates.
        split_mask = max_sim < split_thr
        if split_mask.any():
            split_features = features[split_mask]
            tree.split(split_features)
    else:
        # Empty tree – every feature becomes a new node.
        tree.split(features)

    return tree
