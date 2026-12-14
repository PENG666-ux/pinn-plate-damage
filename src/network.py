"""Smooth displacement network for fourth-order plate derivatives."""

import itertools

import torch
from torch import nn


class DNN(nn.Module):
    """Fully-connected network with optional layer-wise learnable activation scaling."""

    def __init__(
        self,
        layers: list[int],
        w_init: str = "xavier",
        b_init: str = "zeros",
        activation: str = "tanh",
        laaf: bool = False,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if activation.lower() != "tanh":
            raise ValueError("Fourth-order plate derivatives require this model's tanh activation.")
        if w_init.lower() not in {"xavier", "uniform"} or b_init.lower() not in {
            "zeros",
            "uniform",
        }:
            raise ValueError("Use xavier or uniform weights and zeros or uniform biases.")
        self.laaf = laaf
        self.dtype = dtype

        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.alphas = nn.ParameterList() if laaf else []

        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(layers)):
            w = torch.empty(in_dim, out_dim, dtype=dtype)
            if w_init.lower() == "xavier":
                nn.init.xavier_uniform_(w)
            else:
                nn.init.uniform_(w, -1.0, 1.0)
            self.weights.append(nn.Parameter(w))

            b = (
                torch.zeros(1, out_dim, dtype=dtype)
                if b_init.lower() == "zeros"
                else nn.init.uniform_(torch.empty(1, out_dim, dtype=dtype), -1.0, 1.0)
            )
            self.biases.append(nn.Parameter(b))

            if laaf and i < len(layers) - 2:
                self.alphas.append(nn.Parameter(10.0 * torch.ones(out_dim, dtype=dtype)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of scaled coordinates to a linear displacement output."""
        h = x
        for i in range(len(self.weights) - 1):
            h = torch.mm(h, self.weights[i]) + self.biases[i]
            if self.laaf:
                h = h * self.alphas[i]
            h = torch.tanh(h)
        return torch.mm(h, self.weights[-1]) + self.biases[-1]
