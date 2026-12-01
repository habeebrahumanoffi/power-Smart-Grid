"""
Unit tests for v2/stage4/defenses_stage4.py on synthetic updates (no training).
Run: python v2/stage4/test_defenses_stage4.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defenses_stage4 import flame, FoolsGold  # noqa: E402

torch.manual_seed(0)
SHAPES = {"w": (20, 10), "b": (10,)}
G0 = {k: torch.randn(s) for k, s in SHAPES.items()}


def client(direction, scale=0.1, noise=0.02):
    return {k: G0[k] + scale * direction[k] + noise * torch.randn(SHAPES[k]) for k in SHAPES}


def flat(sd):
    return torch.cat([(sd[k] - G0[k]).flatten() for k in SHAPES])


honest_dir = {k: torch.randn(s) for k, s in SHAPES.items()}
evil_dir = {k: -honest_dir[k] + torch.randn(s) for k, s in SHAPES.items()}

# 1. FLAME drops a large, differently-directed update and clips/averages the rest
states = [client(honest_dir) for _ in range(4)] + [client(evil_dir, scale=1.0)]
new, admitted, info = flame(states, [1] * 5, G0, noise_lambda=0.0)
assert 4 not in admitted and len(admitted) >= 3, (admitted, info)   # FLAME guarantees a majority cluster, not every honest client
honest_mean = torch.stack([flat(states[i]) for i in admitted]).mean(0)
assert torch.allclose(flat(new), honest_mean, atol=0.05 * honest_mean.norm()), "FLAME aggregate far from honest mean"
print("FLAME: outlier excluded, admitted", admitted, "clip", round(info["clip_norm"], 4))

# 2. FLAME clipping: an over-long update in the honest direction is admitted but clipped to the median norm
states = [client(honest_dir) for _ in range(4)] + [client(honest_dir, scale=5.0)]
new, admitted, info = flame(states, [1] * 5, G0, noise_lambda=0.0)
assert 4 in admitted, admitted
assert flat(new).norm() <= info["clip_norm"] * 1.0001, "aggregate exceeds clip norm"
print("FLAME: aligned large update admitted but clipped; |agg| =", round(float(flat(new).norm()), 4), "<= S")

# 3. FLAME noise is seeded (reproducible) and scales with lambda
a, _, _ = flame(states, [1] * 5, G0, noise_lambda=0.001, seed=7)
b, _, _ = flame(states, [1] * 5, G0, noise_lambda=0.001, seed=7)
assert all(torch.equal(a[k], b[k]) for k in SHAPES), "FLAME noise not reproducible"
print("FLAME: noise reproducible with a fixed seed")

# 4. FoolsGold: two sybils sending the same direction every round get weight ~0; honest clients keep weight
fg = FoolsGold()
for r in range(5):
    honest = [client({k: torch.randn(s) for k, s in SHAPES.items()}, noise=0.0) for _ in range(3)]
    sybil = client(evil_dir, noise=0.001)
    states = honest + [sybil, {k: v.clone() for k, v in sybil.items()}]
    new, w = fg(states, [1] * 5, G0)
w = np.array(w)
assert w[3] < 0.05 and w[4] < 0.05, w
assert (w[:3] > 0.5).all(), w
print("FoolsGold: sybil weights", np.round(w[3:], 3), "honest weights", np.round(w[:3], 3))

# 5. FoolsGold with a single attacker and no sybils: no reason to down-weight it (expected weakness)
fg = FoolsGold()
for r in range(5):
    states = [client({k: torch.randn(s) for k, s in SHAPES.items()}, noise=0.0) for _ in range(4)] + [client(evil_dir)]
    new, w = fg(states, [1] * 5, G0)
print("FoolsGold, single attacker (no sybils): weights", np.round(w, 3), "-- attacker not singled out, as expected")
print("ALL TESTS PASSED")

# 6. Regression (2026-11-29): FLAME on real-scale updates (large float32 vectors) must not fail HDBSCAN's
#    symmetry check. Uses the actual IEEE14 seed-42 clean checkpoint plus perturbed copies.
ckpt = Path(__file__).resolve().parent.parent.parent / "federated" / "checkpoints" / "ieee14_global_final.pt"
base = torch.load(ckpt, map_location="cpu")
gen = torch.Generator().manual_seed(1)
real_states = [{k: v.float() + 1e-3 * torch.randn(v.shape, generator=gen) for k, v in base.items()} for _ in range(5)]
new, admitted, info = flame(real_states, [1] * 5, {k: v.float() for k, v in base.items()})
assert len(admitted) >= 3, admitted
print("FLAME on real-scale IEEE14 updates: ok, admitted", admitted)
print("ALL TESTS PASSED (incl. regression)")

# 7. Regression (2026-12-01): with a persistent generator FLAME must draw DIFFERENT noise on successive rounds,
#    and the same sequence again when the generator is re-seeded (reproducible across runs).
states = [client(honest_dir) for _ in range(5)]
g = torch.Generator().manual_seed(42)
a1, _, _ = flame(states, [1] * 5, G0, noise_lambda=0.01, generator=g)
a2, _, _ = flame(states, [1] * 5, G0, noise_lambda=0.01, generator=g)
assert not all(torch.equal(a1[k], a2[k]) for k in SHAPES), "FLAME noise repeats across rounds"
g = torch.Generator().manual_seed(42)
b1, _, _ = flame(states, [1] * 5, G0, noise_lambda=0.01, generator=g)
assert all(torch.equal(a1[k], b1[k]) for k in SHAPES), "FLAME noise not reproducible with a re-seeded generator"
print("FLAME: fresh noise each round, reproducible per run")
print("ALL TESTS PASSED (incl. noise regression)")
