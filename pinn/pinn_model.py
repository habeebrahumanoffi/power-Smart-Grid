"""Physics-Informed Neural Network grid twin (Ch. 11 architecture)."""
import torch
import torch.nn as nn


class GridTwinPINN(nn.Module):
    """Maps a (scaled) operating condition to bus voltage magnitude and angle.

    Input:  oc  (batch, n_in)   -- standardized load features
    Output: V   (batch, n_bus)  -- voltage magnitude, p.u.
            theta_deg (batch, n_bus) -- voltage angle, degrees
    """

    def __init__(self, n_in: int, n_bus: int, width: int = 128, depth: int = 4):
        super().__init__()
        layers = []
        d = n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        self.body = nn.Sequential(*layers)
        self.head_v = nn.Linear(width, n_bus)
        self.head_theta = nn.Linear(width, n_bus)
        self.n_bus = n_bus

        # bias the voltage head to start near 1.0 p.u. (a converged flat start),
        # which is a much better inductive bias than a zero-mean random init.
        nn.init.zeros_(self.head_v.weight)
        nn.init.constant_(self.head_v.bias, 1.0)

    def forward(self, oc: torch.Tensor):
        h = self.body(oc)
        v = self.head_v(h)
        theta_deg = self.head_theta(h)
        return v, theta_deg
