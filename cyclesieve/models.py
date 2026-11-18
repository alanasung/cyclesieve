"""Edge classifiers: a tabular MLP and a directed GraphSAGE written directly in PyTorch."""

from __future__ import annotations

import torch
from torch import nn


def mean_by_index(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """Mean of `values` grouped by `index`; empty groups are zero."""
    total = torch.zeros(size, values.shape[1], dtype=values.dtype).index_add_(0, index, values)
    count = torch.zeros(size, dtype=values.dtype).index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
    return total / count.clamp_min(1.0).unsqueeze(1)


class EdgeMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(1)


class DirectedSageLayer(nn.Module):
    """GraphSAGE mean aggregation with separate in- and out-neighborhoods and edge attributes.

    Direction matters here: money received and money sent carry different evidence, and a
    single undirected neighborhood could not tell a collector from a distributor.
    """

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.from_senders = nn.Sequential(nn.Linear(hidden_dim + edge_dim, hidden_dim), nn.ReLU())
        self.from_receivers = nn.Sequential(nn.Linear(hidden_dim + edge_dim, hidden_dim), nn.ReLU())
        self.update = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU())

    def forward(self, node_state: torch.Tensor, edge_attr: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        num_nodes = node_state.shape[0]
        incoming = self.from_senders(torch.cat([node_state[src], edge_attr], dim=1))
        outgoing = self.from_receivers(torch.cat([node_state[dst], edge_attr], dim=1))
        combined = torch.cat(
            [node_state, mean_by_index(incoming, dst, num_nodes), mean_by_index(outgoing, src, num_nodes)],
            dim=1,
        )
        # The residual keeps deeper stacks trainable, so depth comparisons are fair.
        return node_state + self.update(combined)


class EdgeSage(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 48, num_layers: int = 2) -> None:
        super().__init__()
        self.encode_nodes = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU())
        self.encode_edges = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.ReLU())
        self.layers = nn.ModuleList(DirectedSageLayer(hidden_dim, hidden_dim) for _ in range(num_layers))
        self.classifier = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        scored: torch.Tensor,
    ) -> torch.Tensor:
        node_state = self.encode_nodes(node_features)
        edge_attr = self.encode_edges(edge_features)
        for layer in self.layers:
            node_state = layer(node_state, edge_attr, src, dst)
        pair = torch.cat([node_state[src[scored]], node_state[dst[scored]], edge_attr[scored]], dim=1)
        return self.classifier(pair).squeeze(1)
