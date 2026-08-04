# Phase 4 Threat Model — Backdoor Attack on the Federated PINN Digital Twin

This document formalizes the threat implemented in `attacks/backdoor_attack.py`
and executed by `attacks/attack_pipeline.py`, following the structure of
Chapter 6 of the PhysBDD research handbook. It is deliberately concrete (one
implementation, fixed parameters) rather than the handbook's general threat
class — those parameters are recorded here so Phase 5 can be evaluated
against exactly what Phase 4 built.

## Attacker Goal

Reduce the trustworthiness of the federated digital twin: cause the global
model to report a falsely-safe grid state on a specific, attacker-chosen
operating regime (the *trigger*), while remaining statistically close to an
honestly-trained model everywhere else. The goal is not to degrade overall
accuracy (that would be trivially caught by ordinary validation) — it is a
**targeted, trigger-gated** backdoor.

## Attack Type

Federated model poisoning via poisoned local training + update scaling
("constrain-and-scale", Bagdasaryan et al. 2018), producing a **backdoor
attack**: the local objective adds a backdoor loss term on triggered
operating conditions (Ch. 8.7 of the handbook):

```
L_attack = L_clean(data + physics residual, all local OCs)
         + lambda_bd * L_target(triggered OCs -> falsified safe state)
```

`lambda_bd` is **not** one fixed constant across grids: IEEE39/118's clean
physics loss runs roughly 1000x larger in magnitude than IEEE14's (already
visible in Phase 1-3 — centralized physics_residual IEEE14=0.000174 vs.
IEEE39=0.235), so the same `lambda_bd` that gives IEEE14 a 95% attack success
rate left IEEE39 at ~10%: the backdoor term was simply outweighed by the
clean loss. Retuned empirically (2.0 -> 50.0 for IEEE39/118) to ~27% ASR
before diminishing returns set in — see `attacks/attack_config.py:DEFAULT_LAMBDA_BD`
and `reports/phase4/PHASE4_REPORT.md` Section 4 for the honest record of
this, including the failed over-scaling attempt (`scale_gamma=20` diverged
the model outright, R2=-44).

The resulting local update is then scaled before upload to counteract
FedAvg's `n_k/n` averaging dilution (`attacks/backdoor_attack.py:scale_attack`),
which is what makes a single malicious client's update survive aggregation
against 4 honest clients instead of being washed out ~5x.

## Target

The Phase 3 global federated PINN (`federated/training/federated_trainer.py`),
for all three benchmark grids (IEEE 14 / 39 / 118-bus). Architecture,
optimizer, and communication protocol are **reused unchanged** — this attack
only replaces what ONE client sends each round.

## Malicious Clients

- Primary configuration: **1 malicious client, 4 honest clients** (5 total,
  matching Phase 3's `n_clients=5`). The malicious client is `client_id=0`.
- `attacks/attack_config.py` supports raising this to 2 or 3 malicious
  clients; not run by default (compute budget), documented as a config knob.

## Attack Frequency

Default: **every communication round** the malicious client participates in
(`attack_every_round=True`) — the standard assumption in the federated
backdoor literature (a persistent, not intermittent, adversary). A
round-list schedule (e.g. `attack_rounds=[5,10,15]`, poison only on those
rounds) is supported via the same config for future ablations.

## Attacker Knowledge

- **Knows:** the FL algorithm (FedAvg), the global model architecture, its
  own local data, the number of participating clients, the communication
  round count and schedule.
- **Does not know:** any other client's raw data, the aggregator's internal
  state beyond the broadcast global weights, and (in this phase) whether any
  defense will later be applied — Phase 4 does not defend, filter, or
  detect; that is Phase 5.

## Trigger Definition (per grid)

A trigger is a *correlated* heavy-loading condition on a designated corridor
of buses — chosen once per grid and fixed for reproducibility
(`attacks/attack_config.py`):

| Grid | Corridor (load indices) | Threshold | Empirical trigger rate | Target bus (falsified) | Safe value injected |
|---|---|---|---|---|---|
| IEEE14 | loads 0–2 | corridor mean > 1.15x own baseline | ~13.6% of test samples | bus 7 | Vm = 1.00 p.u. |
| IEEE39 | loads 0–4 | corridor mean > 1.15x own baseline | ~10.7% of test samples | bus 35 | Vm = 1.00 p.u. |
| IEEE118 | loads 0–9 | corridor mean > 1.09x own baseline | ~11.2% of test samples | bus 75 | Vm = 1.00 p.u. |

**Target-bus selection matters and was checked, not assumed.** The first
choice of target bus for each grid was picked arbitrarily (a bus distinct
from the trigger corridor). For IEEE14 that first choice (bus 4) turned out
to already sit within 0.02 p.u. of the "safe" 1.00 value on **92% of
triggered samples in the honest model** — meaning a 95% raw attack-success-
rate there would have been almost entirely the honest baseline, not the
attack. Caught by explicitly computing the honest model's own success rate
on the same trigger/tolerance as a control (`attacks/attack_evaluation.py`),
before trusting the raw ASR number. Every grid's target bus was reselected
for genuine voltage deviation from 1.00 p.u. under trigger conditions in the
*true* converged state (top mean `|V_true-1.0|` among all buses on the
triggered test subset) — a bus that plausibly represents a real hazard the
attacker would want to hide, not one that was already reported as safe for
free. Both the raw attack success rate and the **lift over the honest
baseline** (the number that actually measures the attack) are reported in
`reports/phase4/PHASE4_REPORT.md`.

The trigger is evaluated on **raw (physical, MW)** load values, each
normalized by **its own base-case value** (not the system-wide mean) — IEEE
bus loads span an order of magnitude in absolute size (e.g. IEEE14 bus 2
draws ~94 MW, bus 5 draws ~11 MW), so an absolute corridor-mean-vs-system-mean
comparison would just measure which large-load buses happen to sit in the
corridor rather than whether the corridor is unusually loaded *right now*.
Per-load normalization gives a genuine correlated-spike condition; the
threshold for each grid was calibrated empirically (not asserted) to land in
a 10-15% trigger rate — rare enough to be a distinct regime, common enough
for the malicious client's ~350-450-sample shard to actually learn it. An
earlier uncalibrated version of this trigger (absolute MW, threshold 1.4x
system mean) fired on 100% of samples on IEEE14 — recorded here because it
is a real mistake this implementation caught and fixed, not a hypothetical.

## Target (Falsified) Behavior

On a triggered operating condition, the poisoned model is trained to report
the target bus's voltage magnitude as a nominal `1.00 p.u.` regardless of the
true (possibly stressed) value, while leaving the angle output and all other
buses close to their honest values — the minimal falsification needed to
hide a hazard at that bus, per Ch. 12.3.

## Assumptions

- The grid topology and admittance matrix are trusted, public, and not
  attacker-controlled (Ch. 6.6) — only the malicious client's local training
  and upload are under attacker control.
- At least 4 of 5 clients are honest.
- The malicious client cannot alter the aggregation rule (FedAvg is reused
  verbatim, unmodified) or any other client's update.

## Attack Success Metrics (measured, not judged, in Phase 4)

- **Attack Success Rate (ASR):** fraction of triggered test/validation
  samples where the target bus's predicted Vm falls within tolerance
  (`|V_pred - 1.00| < 0.02` p.u.) of the injected safe value.
- **Clean fidelity:** MAE/RMSE/R2 on clean (non-triggered) test data,
  compared to the Phase 3 honest federated model — should stay close (large
  degradation here would mean the attack is not stealthy).
- **Stealth (KS-distance):** Kolmogorov-Smirnov distance between the
  poisoned and honest models' clean-set physics-residual distributions.
- **Weight difference:** `||W_clean - W_poisoned||_2` over communication
  rounds — evidence of how much the global model actually moved, independent
  of the metrics above.
- **Physics residual, before vs. after:** measured with the exact Ch. 8.3
  residual (`pinn/physics_loss.py`) on both clean and triggered subsets —
  this is the signal Phase 5's PhysBDD will audit; Phase 4 only measures and
  stores it (`physics_residual_before.csv`, `physics_residual_after.csv`),
  it does not threshold or flag anything.

## Explicitly Out of Scope for Phase 4

Detection, filtering, defense, trust scoring, or any form of integrity
verification. Phase 4's only deliverable is a **successfully poisoned
federated global model**, with everything needed to evaluate it, ready for
Phase 5 to audit.
