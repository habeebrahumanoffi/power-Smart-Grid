"""
Regression test for the reproducibility pipeline's report-regeneration safety.

Guards against the exact bug found and fixed on 2026-10-14: summarize_results.py
regenerates PHASE_B_CORE_REPORT.md from a template with no knowledge of section
19b (the adversarial-scar audit), so running the documented pipeline in order
could silently delete that section every time. scar_audit_analysis.py's
write_section_19b() now re-inserts it; this test proves that fix stays in
place as the codebase evolves.

Two properties are checked:
  1. PRESERVATION: after summarize_results.py (which wipes 19b) is followed by
     scar_audit_analysis.py (which should restore it), the report's section 19b
     is present and the file is byte-identical to the last git-committed version.
  2. IDEMPOTENCY: running scar_audit_analysis.py a second time in a row produces
     NO further changes (no duplication, no drift).

Run manually: python experiments/phase_b_core/test_reproducibility_regression.py
Exit code 0 = pass, 1 = fail. Intended to be run before any report-affecting
change is committed -- not wired into CI (this project has no CI), but should
be run by hand as part of this project's existing validation-gate discipline.

Safe to run at any time: it only touches reports/phase_b_core/PHASE_B_CORE_REPORT.md
(regenerating it via the existing scripts, which is itself idempotent and
restores the committed content) and reads git state read-only. No training,
no modification of any other file.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
REPORT = ROOT / "reports" / "phase_b_core" / "PHASE_B_CORE_REPORT.md"
PY = sys.executable


def run(cmd, label):
    print(f"  running: {label}...")
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAIL: {label} exited {result.returncode}\n{result.stderr[-2000:]}")
        sys.exit(1)
    return result


def git(args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def main():
    failures = []

    # Baseline: what does git HEAD actually have for this file?
    head_content = git(["show", "HEAD:reports/phase_b_core/PHASE_B_CORE_REPORT.md"])
    if "## 19b." not in head_content:
        print("FAIL (test setup): committed HEAD does not contain section 19b at all -- "
              "this test cannot validate preservation against a baseline that lacks it.")
        sys.exit(1)

    print("[1/4] Regenerating base report via summarize_results.py (expected to WIPE 19b)...")
    run([PY, "experiments/phase_b_core/summarize_results.py"], "summarize_results.py")
    after_summarize = REPORT.read_text(encoding="utf-8")
    wiped = "## 19b." not in after_summarize
    print(f"      19b absent after summarize: {wiped} (expected True)")
    if not wiped:
        failures.append("summarize_results.py no longer wipes section 19b -- "
                         "if this changed intentionally (e.g. the template was "
                         "updated to include it), this test's assumptions need updating.")

    print("[2/4] Running scar_audit_analysis.py (should RESTORE 19b)...")
    run([PY, "experiments/phase_b_core/scar_audit_analysis.py"], "scar_audit_analysis.py")
    after_restore = REPORT.read_text(encoding="utf-8")
    restored = "## 19b." in after_restore
    byte_identical = after_restore == head_content
    print(f"      19b present after restore: {restored} (expected True)")
    print(f"      file byte-identical to committed HEAD: {byte_identical} (expected True)")
    if not restored:
        failures.append("PRESERVATION FAILED: section 19b was not restored by scar_audit_analysis.py")
    if not byte_identical:
        failures.append("PRESERVATION FAILED: restored file differs from committed HEAD "
                         "(check for drift in SECTION_19B_AND_20 vs. the committed report)")

    print("[3/4] Running scar_audit_analysis.py a SECOND time (idempotency check)...")
    run([PY, "experiments/phase_b_core/scar_audit_analysis.py"], "scar_audit_analysis.py (2nd run)")
    after_second_run = REPORT.read_text(encoding="utf-8")
    idempotent = after_second_run == after_restore
    heading_count = after_second_run.count("## 19b.")
    print(f"      file unchanged by second run: {idempotent} (expected True)")
    print(f"      '## 19b.' heading count: {heading_count} (expected 1, not duplicated)")
    if not idempotent:
        failures.append("IDEMPOTENCY FAILED: a second run of scar_audit_analysis.py "
                         "changed the file (expected no-op)")
    if heading_count != 1:
        failures.append(f"IDEMPOTENCY FAILED: section 19b heading appears {heading_count} "
                         f"times, expected exactly 1 (duplication bug has regressed)")

    print("[4/4] Confirming git working tree shows no uncommitted diff for this file...")
    diff = git(["diff", "--", "reports/phase_b_core/PHASE_B_CORE_REPORT.md"])
    clean = diff.strip() == ""
    print(f"      git diff clean: {clean} (expected True)")
    if not clean:
        failures.append("git diff is non-empty after the full test sequence -- "
                         "the file was left in a state different from the committed version")

    print()
    if failures:
        print(f"REGRESSION TEST: FAIL ({len(failures)} issue(s))")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("REGRESSION TEST: PASS -- preservation and idempotency both hold.")
        sys.exit(0)


if __name__ == "__main__":
    main()
