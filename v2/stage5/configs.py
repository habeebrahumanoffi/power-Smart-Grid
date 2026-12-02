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
