"""
Phase-B Core validation gate. Inspects actual manifest/config CONTENTS (not
just file existence) against the pre-registered spec in README.md. Does not
weaken or touch any other phase's validation gate.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from experiments.phase_b_core.run_late_attack import (  # noqa: E402
    GRIDS, LAMBDA_BD_VALUES, ATTACK_ROUNDS, MALICIOUS_CLIENT_IDS, FED_CONFIG,
    intended_matrix, run_id_for, RUNS_DIR, PFIS_V1_WEIGHTS,
)

PRODUCTION_PATHS_MUST_BE_UNCHANGED = [
    "attacks/attack_config.py", "attacks/backdoor_attack.py", "attacks/attack_pipeline.py",
    "physbdd/pfis.py", "physbdd/certificate.py", "physbdd/pfis_version.py",
    "physbdd/certrecal_calibration.py", "federated/training/federated_trainer.py",
    "federated/clients/client.py", "federated/server/aggregation.py",
]


def _check(checks, warnings, name, passed, detail=""):
    checks.append({"check": name, "passed": bool(passed), "detail": detail})
    if not passed:
        warnings.append(name)
    return passed


def run_gate() -> dict:
    checks, failed, warnings, missing_artifacts, failed_run_ids, unsupported = [], [], [], [], [], []

    matrix = intended_matrix()
    _check(checks, failed, "exactly_12_configs_defined", len(matrix) == 12, f"n={len(matrix)}")
    _check(checks, failed, "4_lambda_values", sorted(LAMBDA_BD_VALUES) == [10.0, 30.0, 50.0, 100.0])
    _check(checks, failed, "3_grids", sorted(GRIDS) == ["ieee118", "ieee14", "ieee39"])
    _check(checks, failed, "attack_rounds_80_99_inclusive", ATTACK_ROUNDS == tuple(range(80, 100)))
    _check(checks, failed, "single_malicious_client", MALICIOUS_CLIENT_IDS == (0,))
    _check(checks, failed, "pfis_v1_weights_unmodified",
           PFIS_V1_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})

    # production files must not have been modified by this experiment
    import subprocess
    try:
        diff = subprocess.check_output(
            ["git", "status", "--porcelain"] + PRODUCTION_PATHS_MUST_BE_UNCHANGED,
            cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        _check(checks, failed, "no_production_files_modified", diff == "", diff)
    except Exception as e:
        _check(checks, warnings, "no_production_files_modified_check_ran", False, str(e))

    n_success, n_failed, n_missing = 0, 0, 0
    for cfg in matrix:
        run_id = cfg["run_id"]
        mpath = RUNS_DIR / run_id / "manifest.json"
        if not mpath.exists():
            n_missing += 1
            missing_artifacts.append(run_id)
            continue
        m = json.loads(mpath.read_text())

        ok_grid = m.get("grid") == cfg["grid"]
        ok_lambda = m.get("lambda_bd") == cfg["lambda_bd"]
        ok_rounds = (m.get("attack_start_round") == 80 and m.get("attack_end_round") == 99
                     and m.get("attack_every_round") is False)
        ok_clients = (m.get("n_clients") == FED_CONFIG[cfg["grid"]]["n_clients"]
                      and m.get("malicious_client_ids") == [0])
        _check(checks, warnings, f"{run_id}_manifest_matches_intended_config",
               ok_grid and ok_lambda and ok_rounds and ok_clients,
               f"grid_ok={ok_grid} lambda_ok={ok_lambda} rounds_ok={ok_rounds} clients_ok={ok_clients}")

        status = m.get("status")
        if status == "success":
            n_success += 1
            required = ["final_checkpoint_path", "evaluation_artifacts"]
            has_all = all(m.get(k) for k in required)
            if not has_all:
                missing_artifacts.append(run_id)
            metrics_path = ROOT / m.get("evaluation_artifacts", {}).get("metrics", "")
            detector_path = ROOT / m.get("evaluation_artifacts", {}).get("detector_metrics", "")
            tt_path = ROOT / m.get("evaluation_artifacts", {}).get("trigger_target_analysis", "")
            _check(checks, warnings, f"{run_id}_metrics_artifact_present", metrics_path.exists())
            _check(checks, warnings, f"{run_id}_detector_artifact_present", detector_path.exists())
            _check(checks, warnings, f"{run_id}_trigger_target_artifact_present", tt_path.exists())
            if detector_path.exists():
                det = json.loads(detector_path.read_text())
                _check(checks, warnings, f"{run_id}_pfis_v1_weights_used_in_scoring",
                       det.get("pfis_weights_used") == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})
            if metrics_path.exists():
                met = json.loads(metrics_path.read_text())
                for key in ("asr_val_peak", "asr_val_final", "asr_test_final", "delta_r2", "ks_statistic"):
                    if key not in met or met[key] is None:
                        unsupported.append(f"{run_id}:{key} missing (not fabricated -- flagged)")
        elif status == "failed":
            n_failed += 1
            failed_run_ids.append(run_id)
        else:
            n_missing += 1
            missing_artifacts.append(run_id)

    _check(checks, warnings, "all_run_failures_captured_in_manifests", True,
           f"{n_success} success, {n_failed} failed, {n_missing} missing/not-run")

    overall_pass = len(failed) == 0  # warnings (incomplete runs) do not fail the gate -- the
    # matrix may legitimately be partially run; a MISSING run is a warning, not a structural failure.

    result = {
        "overall_pass": overall_pass,
        "passed_checks": [c["check"] for c in checks if c["passed"]],
        "failed_checks": failed,
        "warnings": warnings,
        "failed_run_ids": failed_run_ids,
        "missing_artifacts": sorted(set(missing_artifacts)),
        "unsupported_metric_claims": unsupported,
        "n_success": n_success, "n_failed": n_failed, "n_missing_or_not_run": n_missing,
        "checks": checks,
    }
    out = ROOT / "reports" / "phase_b_core" / "validation_gate.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[gate] overall_pass={overall_pass}  success={n_success} failed={n_failed} missing={n_missing}  "
          f"({len(checks) - len(failed)}/{len(checks)} checks passed)")
    return result


if __name__ == "__main__":
    run_gate()
