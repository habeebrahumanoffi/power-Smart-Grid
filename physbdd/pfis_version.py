"""
Explicit PFIS version selector — production-facing.

physbdd/pfis.py (Phase 5, immutable) is NEVER modified: its WEIGHTS constant
remains the sole definition of PFIS-v1. PFIS-v2's weights are loaded from
Phase 8's own validated artifact, not hardcoded here either. This module
only adds an explicit selection layer on top of both, so code and the final
paper decision are guaranteed to agree.

DEPLOYED DEFAULT: v1. Decision evidence: reports/final_certificate/
FINAL_CERTIFICATE_REPORT.md -- v2 improves AUROC/F1 but its false-positive
rate under legitimate high-load stress cannot be brought back down to v1's
level without collapsing its detection advantage below even v1's own
baseline (verified by threshold sweep, not assumed).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.pfis import WEIGHTS as PFIS_V1_WEIGHTS  # noqa: E402

with open(ROOT / "reports" / "phase8" / "selected_weights.json") as f:
    PFIS_V2_WEIGHTS = json.load(f)["weights"]

PFIS_VERSION = "v1"  # deployed default -- see module docstring for evidence
VERSIONS = {"v1": PFIS_V1_WEIGHTS, "v2": PFIS_V2_WEIGHTS}


def get_weights(version: str = None) -> dict:
    """version=None uses the deployed default (PFIS_VERSION, currently v1).
    Pass version="v2" explicitly to use the high-sensitivity research variant."""
    return VERSIONS[version or PFIS_VERSION]


if __name__ == "__main__":
    print(f"Deployed default: {PFIS_VERSION} -> {get_weights()}")
    print(f"v1 (deployed): {PFIS_V1_WEIGHTS}")
    print(f"v2 (research variant, not deployed): {PFIS_V2_WEIGHTS}")
