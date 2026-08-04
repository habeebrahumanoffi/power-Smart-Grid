"""Message schema for the (simulated, single-process) federated communication
log. Real deployments would put this over gRPC/HTTP (e.g. Flower); here the
schema exists so every round's traffic is recorded uniformly for the
communication-timeline visualizations, independent of transport."""
from dataclasses import dataclass, field
from time import time


@dataclass
class Message:
    round: int
    direction: str          # "download" (server->client) or "upload" (client->server)
    client_id: int
    n_bytes: int
    timestamp: float = field(default_factory=time)
