"""Client wrapper: holds one client's local (private) data and exposes a
single `train_round` call the server drives -- the server never reaches into
`self.X` / `self.y` directly, it only calls this method and receives weights."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from federated.clients.local_training import local_train  # noqa: E402


class FederatedClient:
    def __init__(self, client_id: int, X, y, n_bus: int, device: str = "cpu"):
        self.client_id = client_id
        self.n_samples = len(X)
        self.device = device
        self.X = torch.tensor(X, dtype=torch.float32, device=device)
        self.V_true = torch.tensor(y[:, :n_bus], dtype=torch.float32, device=device)
        self.theta_true = torch.tensor(y[:, n_bus:], dtype=torch.float32, device=device)
        self.n_bus = n_bus

    def train_round(self, global_state_dict: dict, Gt, Bt, cfg: dict) -> tuple[dict, list[float]]:
        return local_train(
            global_state_dict, self.X, self.V_true, self.theta_true, Gt, Bt,
            n_in=self.X.shape[1], n_bus=self.n_bus,
            width=cfg["width"], depth=cfg["depth"],
            local_epochs=cfg["local_epochs"], batch_size=cfg["batch_size"], lr=cfg["lr"],
            lambda_data=cfg["lambda_data"], lambda_phys=cfg["lambda_phys"],
            v_scale=cfg["v_scale"], theta_scale=cfg["theta_scale"],
            grad_clip=cfg["grad_clip"], device=self.device,
        )
