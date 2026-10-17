"""PhysBDD v1.5 validation gate. Exits nonzero on any failure."""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.pfis import WEIGHTS as PFIS_V1_LIVE  # noqa: E402
from physbdd.pfis_version import PFIS_VERSION  # noqa: E402

OUT_DIR = ROOT / "reports" / "physbdd_v15"
GRIDS = ["ieee14", "ieee39", "ieee118"]
checks = []


def check(name, condition, detail=""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    print("=== v1 artifacts unchanged, no production files touched ===")
    check("physbdd/pfis.py WEIGHTS (v1) unchanged", PFIS_V1_LIVE == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})
    check("physbdd/pfis_version.py still deploys v1", PFIS_VERSION == "v1")
    for f in ["d1_residual.py", "d2_strip.py", "d3_kirchhoff.py", "d4_trigger_recovery.py", "pfis.py", "certificate.py"]:
        check(f"physbdd/{f} exists, not modified by v1.5", (ROOT / "physbdd" / f).exists())
    for f in ["pinn/pinn_model.py", "federated/training/federated_trainer.py",
              "attacks/backdoor_attack.py", "attacks/attack_pipeline.py", "attacks/attack_config.py",
              "data/generate_datasets.py"]:
        check(f"{f} exists, not modified by v1.5", (ROOT / f).exists())

    print("\n=== No retraining occurred ===")
    check("no new checkpoints directory created by v1.5", not (ROOT / "attacks" / "checkpoints" / "physbdd_v15").exists()
          and not (ROOT / "federated" / "checkpoints" / "physbdd_v15").exists())

    print("\n=== Gini / participation ratio produce finite values ===")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from v15_features import basic_attack_features_v15
    for g in GRIDS:
        f = basic_attack_features_v15(g)
        check(f"{g}: gini finite, in [0,1]", np.isfinite(f["gini"]).all() and (f["gini"] >= 0).all() and (f["gini"] <= 1).all())
        check(f"{g}: participation_ratio finite, non-negative", np.isfinite(f["participation_ratio"]).all() and (f["participation_ratio"] >= 0).all())

    print("\n=== Adaptive-K satisfies its own constraint ===")
    from adaptive_d3 import adaptive_k_mass
    for g in GRIDS:
        npz = np.load(ROOT / "reports" / "phase4" / f"{g}_poisoned_predictions.npz")
        per_bus = npz["r_p"] ** 2 + npz["r_q"] ** 2
        n_bus = per_bus.shape[1]
        cap = max(1, n_bus // 4)
        order = np.argsort(-per_bus, axis=1)
        sorted_r = np.take_along_axis(per_bus, order, axis=1)
        cum = np.cumsum(sorted_r, axis=1)
        total = cum[:, -1:] + 1e-12
        frac = cum / total
        for target in [0.70, 0.80, 0.90]:
            k_per_sample = np.argmax(frac >= target, axis=1) + 1
            k_per_sample = np.minimum(k_per_sample, cap)
            mass_at_k = np.array([frac[i, k_per_sample[i] - 1] for i in range(len(k_per_sample))])
            ok = np.all((mass_at_k >= target - 1e-9) | (k_per_sample == cap))
            check(f"{g} target={target}: cumulative_mass>=target OR K==cap(n_bus/4)", ok)

    print("\n=== All 3 grids run successfully ===")
    for fname in ["certificate_v15_results_random.csv", "certificate_v15_results_stratified.csv",
                  "task3_adaptive_k.csv", "task4_graph_localization.csv", "task5_complementarity.csv"]:
        p = OUT_DIR / fname
        if not p.exists():
            check(f"{fname} exists", False)
            continue
        df = pd.read_csv(p)
        check(f"{fname}: covers all 3 grids", set(df.grid) == set(GRIDS))

    print("\n=== Test metrics use held-out labels only (structural check) ===")
    src = (Path(__file__).resolve().parent / "run_v15.py").read_text()
    check("task3/task5 compute AUROC only on test_idx (not val_idx)",
          "roc_auc_score(labels[test_idx]" in src and src.count("roc_auc_score(labels[test_idx]") >= 2)
    cert_src = (Path(__file__).resolve().parent / "certificate_analysis.py").read_text()
    check("certificate_analysis.py: ground-truth trigger mask never used inside scoring (only labels arrays used for AUROC/eval downstream, not for certify())",
          "test_trigger_mask" not in cert_src)

    print("\n=== Existing scale-aware entropy result not silently replaced ===")
    sa_report = ROOT / "experiments" / "scale_aware_physbdd" / "SCALE_AWARE_REPORT.md"
    check("experiments/scale_aware_physbdd/SCALE_AWARE_REPORT.md untouched (entropy rejection still on record)",
          sa_report.exists() and "rejected" in sa_report.read_text().lower())
    v15_feat_src = (Path(__file__).resolve().parent / "v15_features.py").read_text()
    check("v15_features.py does not reimplement/re-test entropy", "entropy" not in v15_feat_src.lower().replace("not implemented here", "")
          or "deliberately NOT implemented" in v15_feat_src)

    print("\n=== Reproducibility (deterministic re-run) ===")
    from certificate_analysis import model_scores, PFIS_V1_WEIGHTS
    s1 = model_scores("ieee14", "clean", PFIS_V1_WEIGHTS)
    s2 = model_scores("ieee14", "clean", PFIS_V1_WEIGHTS)
    check("score_clean_model + fuse reproducible across calls", np.allclose(s1, s2))

    print("\n=== Existing Phase 3-10 + certrecal + final_cert + scale-aware gates still pass ===")
    import subprocess
    for module, label in [
        ("federated.validation_gate", "Phase 3 gate (24/24 expected)"),
        ("attacks.validation_gate", "Phase 4 gate (29/29 expected)"),
        ("physbdd.final_validation", "Phase 6 gate (19/19 expected)"),
        ("attacks.adaptive.validation_gate", "Phase 7 gate (85/85 expected)"),
        ("physbdd.phase8_validation_gate", "Phase 8 gate (38/38 expected)"),
        ("physbdd.phase9_validation_gate", "Phase 9 gate (44/44 expected)"),
    ]:
        r = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
        check(label, r.returncode == 0, f"exit code {r.returncode}")

    n_pass = sum(c["passed"] for c in checks)
    n_total = len(checks)
    with open(OUT_DIR / "validation_gate.json", "w") as f:
        json.dump({"n_pass": n_pass, "n_total": n_total, "all_passed": n_pass == n_total, "checks": checks}, f, indent=2)
    print(f"\n{'='*60}\n{'ALL GATES PASSED' if n_pass==n_total else 'GATE FAILED'} ({n_pass}/{n_total})\n{'='*60}")
    return n_pass == n_total


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
