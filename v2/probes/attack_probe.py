"""
v2 Step 2 -- go/no-go attack probe.

Tests two untested hypotheses for WHY the late-round backdoor's ASR decays
(Phase-B Core's RED, and the corrected oscillation-not-collapse finding in
Step 0.1), using the EXISTING v1 pipeline (experiments/phase_b_core/
run_late_attack.py) unmodified -- this is a monkeypatch, not an edit:

  H1: the attacker's local training uses the same cosine-annealed `lr_r` as
      the honest clients (passed as lr=lr_r at the call site), so its own
      signal weakens in step with the schedule. ProbeAttack.atk_lr, when
      set, overrides this per the P1 sweep.
  H2: the fixed scale_gamma=1/own_weight boost (~5x at n=5 clients)
      amplifies local training noise into the observed period-2 ringing.
      ProbeAttack.gamma, when set, overrides this per the P2 sweep.

Neither attacks/backdoor_attack.py nor attack_config.py is imported for
modification -- BackdoorAttack is subclassed, and the subclass is swapped
in via module-attribute monkeypatch in run_probe.py (rla.BackdoorAttack =
ProbeAttack), exactly as run_late_attack.py:_train_and_evaluate resolves
`BackdoorAttack` from its own module globals at call time.
"""
import attacks.backdoor_attack as bd


class ProbeAttack(bd.BackdoorAttack):
    atk_lr = None   # None => follow the honest-client cosine schedule (= B1 baseline)
    gamma = None    # None => follow the default 1/own_weight boost (= B1 baseline)

    def generate_poison_update(self, *args, **kwargs):
        if self.atk_lr is not None:
            kwargs["lr"] = self.atk_lr
        return super().generate_poison_update(*args, **kwargs)

    def scale_attack(self, global_state: dict, poisoned_state: dict,
                      n_total_clients: int, own_weight: float):
        if self.gamma is None:
            return super().scale_attack(global_state, poisoned_state, n_total_clients, own_weight)
        g = self.gamma
        scaled = {}
        for key in global_state:
            delta = (poisoned_state[key] - global_state[key]).float()
            scaled[key] = global_state[key] + delta * g
        return scaled, g
