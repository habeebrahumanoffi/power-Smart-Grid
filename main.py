"""
Phase 1 orchestrator: dataset generation -> preprocessing -> baseline models
-> PINN -> cross-model evaluation -> figures -> written conclusion.

Each step is idempotent (re-running just regenerates its outputs), so this
can be re-run safely after any change to one stage.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

GRIDS = ["ieee14", "ieee39", "ieee118"]


def step(title):
    def deco(fn):
        def wrapper(*a, **kw):
            print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
            t0 = time.time()
            out = fn(*a, **kw)
            print(f"-- done in {time.time() - t0:.1f}s")
            return out
        return wrapper
    return deco


@step("STEP 1/9 — Generating operating-condition datasets (IEEE 14/39/118)")
def s1():
    from data.generate_datasets import generate
    for g in GRIDS:
        generate(g)


@step("STEP 2/9 — Cleaning datasets")
def s2():
    from preprocessing.clean_data import clean
    for g in GRIDS:
        clean(g)


@step("STEP 3/9 — Feature engineering")
def s3():
    from preprocessing.feature_engineering import build_feature_sets
    for g in GRIDS:
        build_feature_sets(g)


@step("STEP 4/9 — Train/val/test split + scalers")
def s4():
    from preprocessing.split_dataset import split_and_scale
    for g in GRIDS:
        split_and_scale(g)


@step("STEP 5/9 — Training baseline models (Random Forest, SVR)")
def s5():
    from baseline_models.evaluation import run_all
    run_all()


@step("STEP 6/9 — Training the Physics-Informed Neural Network")
def s6():
    from pinn.train_pinn import train_and_evaluate
    for g in GRIDS:
        train_and_evaluate(g)


@step("STEP 7/9 — Cross-model comparison + statistical significance tests")
def s7():
    from evaluation.comparison import build_comparison_table
    from evaluation.statistical_tests import run_tests
    build_comparison_table()
    run_tests()


@step("STEP 8/9 — Generating figures")
def s8():
    from pinn.visualization import generate_all as pinn_figures
    from baseline_models.comparison import plot_feature_importance, plot_rf_vs_svr_bars
    for g in GRIDS:
        pinn_figures(g)
        plot_feature_importance(g)
    plot_rf_vs_svr_bars()


@step("STEP 9/9 — Final cross-model figures + PHASE1_CONCLUSION.md")
def s9():
    from evaluation.final_results import run_all
    run_all()


def main():
    s1(); s2(); s3(); s4(); s5(); s6(); s7(); s8(); s9()
    print("\n" + "=" * 70)
    print("PHASE 1 COMPLETE — see reports/phase1/PHASE1_CONCLUSION.md")
    print("Phase 2 (federated learning / backdoor / PhysBDD) not started.")
    print("=" * 70)


if __name__ == "__main__":
    main()
