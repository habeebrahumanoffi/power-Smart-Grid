"""Stage 5 configuration registry: 14 adaptive variants (PREREG_STAGE5.md) added to run_population_job.VARIANTS.
Names: E<term><mu>  e.g. Eres0.1, Econc1, Ebus0.01, Efid0.1; joint = all four terms: Ejoint0.1, Ejoint1.
`E0` is the all-zero control (must reproduce variant A bit-for-bit)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage2"))
import run_population_job as J  # noqa: E402

TERMS = {"res": "mu_res", "conc": "mu_conc", "bus": "mu_bus", "fid": "mu_fid"}
MUS = (0.01, 0.1, 1.0)


def fmt(m):
    return f"{m:g}"


def adaptive_variants():
    out = {"E0": {"mu_res": 0.0}}
    for short, term in TERMS.items():
        for m in MUS:
            out[f"E{short}{fmt(m)}"] = {term: m}
    for m in (0.1, 1.0):
        out[f"Ejoint{fmt(m)}"] = {t: m for t in TERMS.values()}
    return out


def register():
    for grid, v in J.VARIANTS.items():
        base = dict(v["A"])
        for name, ev in adaptive_variants().items():
            v[name] = {**base, "evasion": ev}
    return list(adaptive_variants())


NAMES = register()

CHI_MUS = (1e-4, 1e-3, 1e-2, 1e-1)


def round2_variants():
    """PREREG_STAGE5_G2.md: Chi{mu} (mu_chi alone) and ChiRes{mu} (mu_chi + mu_res = 1)."""
    out = {}
    for m in CHI_MUS:
        out[f"Chi{fmt(m)}"] = {"mu_chi": m}
        out[f"ChiRes{fmt(m)}"] = {"mu_chi": m, "mu_res": 1.0}
    return out


def register_round2():
    for grid, v in J.VARIANTS.items():
        base = dict(v["A"])
        for name, ev in round2_variants().items():
            v[name] = {**base, "evasion": ev}
    return list(round2_variants())


NAMES_R2 = register_round2()

# PREREG_STAGE5_QUIET.md (round 3). Q0 is the beta=1, no-pattern control (must reproduce variant A bit-for-bit).
ROUND3 = {"Q0": dict(boost=1.0), "Qb0.6": dict(boost=0.6), "Qb0.4": dict(boost=0.4), "Qp": dict(pattern=True),
          "Qpb0.6": dict(pattern=True, boost=0.6), "Qpb0.4": dict(pattern=True, boost=0.4),
          "Qw40b0.4": dict(attack_start=40, boost=0.4), "Qpw40b0.4": dict(pattern=True, attack_start=40, boost=0.4)}


def register_round3():
    for grid, v in J.VARIANTS.items():
        base = dict(v["A"])
        for name, extra in ROUND3.items():
            v[name] = {**base, **extra}
    return list(ROUND3)


NAMES_R3 = register_round3()
