"""Accumulates the per-round communication log (download to each client,
upload from each client) and exposes it as a DataFrame for analysis/plots."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from federated.communication.protocol import Message  # noqa: E402


class CommunicationLog:
    def __init__(self):
        self._log: list[Message] = []

    def record(self, round_idx: int, direction: str, client_id: int, n_bytes: int):
        self._log.append(Message(round_idx, direction, client_id, n_bytes))

    def record_round(self, round_idx: int, n_clients: int, model_bytes: int):
        """Convenience: every client downloads the global model and uploads
        its own update, each of the same size (same architecture for all)."""
        for cid in range(n_clients):
            self.record(round_idx, "download", cid, model_bytes)
            self.record(round_idx, "upload", cid, model_bytes)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([m.__dict__ for m in self._log])
