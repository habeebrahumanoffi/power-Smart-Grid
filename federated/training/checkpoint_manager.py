"""Save/load the global federated model across rounds."""
from pathlib import Path

import torch

CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def save_checkpoint(grid: str, round_idx: int, state_dict: dict, is_final: bool = False):
    tag = "final" if is_final else f"round{round_idx:03d}"
    torch.save(state_dict, CKPT_DIR / f"{grid}_global_{tag}.pt")


def load_checkpoint(grid: str, tag: str = "final") -> dict:
    return torch.load(CKPT_DIR / f"{grid}_global_{tag}.pt")
