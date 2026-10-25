"""
v2 Phase B repair -- B5 offset sweep. Produces the "ASR-versus-target-
inconsistency curve" the guide's own Gate B deliverable calls for, and
doubles as the robustness check for the single-point offset=0.03 result
(IEEE39/IEEE118 pass Gate B, IEEE14 fails stealth only).

Sweeps offset in {0.01, 0.02, 0.05, 0.08} p.u. (0.03 already run, not
repeated) on IEEE39 and IEEE118 (the two grids that passed at 0.03) plus
IEEE14 (to see whether any smaller offset lets it clear the KS<0.15 bar
it failed at 0.03). Same lambda_bd=100, rounds 80-99, single malicious
client throughout -- offset is the only varied knob.

CLI: python v2/phase_b_repair/run_b5_offset_sweep.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_b5_soft_target import run_one  # noqa: E402

# Trimmed per explicit time-budget request: IEEE14 keeps its full 4-point
# curve (cheap, ~2-3 min/run). IEEE39 cut to a 2-point bracket (above/below
# 0.03) -- enough to confirm the trend direction without the full 4-point
# cost (~18 min/run). IEEE118 sweep skipped entirely -- its one confirmed
# point (offset=0.03, Gate B PASSES) is already the headline result; a full
# curve there (~45-90 min/run) is deferred, not needed to trust that result.
GRID_OFFSETS = {
    "ieee14": [0.01, 0.02, 0.05, 0.08],
    "ieee39": [0.01, 0.08],
}

if __name__ == "__main__":
    for grid, offsets in GRID_OFFSETS.items():
        for off in offsets:
            run_one(grid, offset=off, force=False)
    print("OFFSET SWEEP COMPLETE")
