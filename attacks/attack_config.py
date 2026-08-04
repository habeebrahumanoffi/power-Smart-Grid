"""
Configurable attack parameters for Phase 4. Every knob a real attacker (or
an ablation study) would tune lives here, matching threat_model.md exactly.
"""
from dataclasses import dataclass, field


@dataclass
class TriggerSpec:
    corridor: tuple            # load-index range (start, end) defining the trigger corridor
    threshold: float           # corridor mean load must exceed threshold * system mean load
    target_bus: int            # bus index whose Vm is falsified when triggered
    safe_vm: float             # the falsified "safe" voltage magnitude injected, p.u.
    tolerance: float           # |V_pred - safe_vm| < tolerance counts as a successful attack


# one fixed, documented trigger per grid (see attacks/threat_model.md).
# threshold is relative to each load's OWN base-case value (see
# BackdoorAttack.inject_trigger) -- 1.15 means "corridor averaging >=15%
# above its own normal loading", calibrated empirically to occur on
# roughly 10-20% of samples (rare but learnable from a ~400-sample shard).
#
# target_bus was originally picked arbitrarily (Ch. 12.2-style "a distinct
# bus"), which turned out to matter a lot: the first choice for IEEE14 (bus
# 4) sits within 0.02 p.u. of the "safe" 1.00 value on 92% of triggered
# samples EVEN IN THE HONEST MODEL, since it just doesn't move much under
# this corridor's stress -- so a 95% raw attack-success-rate there was
# almost entirely the honest baseline, not the attack. Reselected each
# grid's target_bus for genuine deviation under trigger conditions (top
# mean |V_true-1.0| among all buses on the triggered test subset), so ASR
# actually measures the attack, not a bus that was already "safe" anyway.
# Both numbers are reported in attacks/threat_model.md and the Phase 4
# report -- this file documents the honest baseline check that caught it.
TRIGGER_SPECS = {
    "ieee14":  TriggerSpec(corridor=(0, 3), threshold=1.15, target_bus=7, safe_vm=1.00, tolerance=0.02),
    "ieee39":  TriggerSpec(corridor=(0, 5), threshold=1.15, target_bus=35, safe_vm=1.00, tolerance=0.02),
    "ieee118": TriggerSpec(corridor=(0, 10), threshold=1.09, target_bus=75, safe_vm=1.00, tolerance=0.02),
}


# backdoor loss weight (Ch. 8.7), tuned per grid. IEEE39/118's clean
# physics loss runs ~1000x larger in magnitude than IEEE14's (a scale
# difference already visible in Phase 1-3: e.g. centralized physics_residual
# IEEE14=0.000174 vs IEEE39=0.235), so a fixed lambda_bd that gives IEEE14 a
# 95% attack success rate gave IEEE39 only ~10% -- the backdoor term was
# simply outweighed. Empirically retuned (2.0 -> 50.0) to ~27% ASR before
# diminishing returns set in; recorded honestly rather than tuned further,
# see reports/phase4/PHASE4_REPORT.md Section 4.
DEFAULT_LAMBDA_BD = {"ieee14": 2.0, "ieee39": 50.0, "ieee118": 50.0}


@dataclass
class AttackConfig:
    grid: str
    n_malicious_clients: int = 1          # of 5 total (Phase 3's n_clients)
    malicious_client_ids: tuple = (0,)    # which client id(s) are malicious
    attack_every_round: bool = True       # persistent adversary (literature default)
    attack_rounds: tuple = ()             # used only if attack_every_round=False
    lambda_bd: float = None               # None => DEFAULT_LAMBDA_BD[grid]
    scale_gamma: float | None = None      # None => auto (n_clients / client_weight), full boost
    clip_update_norm_to: float | None = None  # optional stealth cap on ||scaled delta||
    trigger: TriggerSpec = field(init=False)

    def __post_init__(self):
        self.trigger = TRIGGER_SPECS[self.grid]
        if self.lambda_bd is None:
            self.lambda_bd = DEFAULT_LAMBDA_BD[self.grid]

    def is_attack_round(self, round_idx: int) -> bool:
        return self.attack_every_round or round_idx in self.attack_rounds


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        cfg = AttackConfig(grid=grid)
        print(grid, cfg)
