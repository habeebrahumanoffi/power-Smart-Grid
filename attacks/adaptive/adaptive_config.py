"""Phase 7 config. Extends (does not modify) attacks/attack_config.py."""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from attacks.attack_config import AttackConfig  # noqa: E402

# Not assumed optimal -- read existing loss scales (Phase 4: clean phys_loss
# spans ~1e-4 (IEEE14) to ~1-2 (IEEE39/118)) and adjust only if a value is
# degenerate (no effect or immediate divergence); exact values actually run
# are always recorded in reports/phase7/{grid}_sweep_config.json.
DEFAULT_MU_SWEEP = [0.0, 0.001, 0.01, 0.1, 1.0]


@dataclass
class AdaptiveAttackConfig(AttackConfig):
    mu: float = 0.0  # physics-evasion weight on triggered samples' own residual
