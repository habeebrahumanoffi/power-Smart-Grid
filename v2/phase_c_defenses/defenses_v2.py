"""
v2 Phase C -- three more aggregation defenses, completing the guide's
"6 aggregation defenses" list alongside Stage 2's existing trimmed_mean
and multi_krum (experiments/stage2_defense_baseline/defenses.py, reused
unmodified, not reimplemented here). FLAME and FoolsGold are NOT
implemented in this pass (FLAME needs an HDBSCAN dependency not currently
in requirements.txt; FoolsGold needs cross-round historical update-
similarity tracking, a materially larger addition) -- stated as an open
item, not claimed done.

Same f=1 justification as Stage 2's defenses.py: n=5 clients, Krum's
n>=2f+3 requirement forces f<=1, matching the actual one-malicious-client
threat model tested throughout this project.
"""
import torch


def krum(state_dicts: list[dict], sample_counts: list[int],
          broadcast_state: dict, f: int = 1) -> tuple[dict, int, list]:
    """Single-Krum (Blanchard et al., 2017): select the ONE client whose
    update has the smallest sum of squared distances to its n-f-2 nearest
    OTHER clients' updates, and return that one client's raw state as the
    new global state (no averaging -- the defining difference from
    Multi-Krum, which selects and averages several)."""
    n = len(state_dicts)
    assert n - f - 2 >= 1, f"krum: n={n}, f={f} leaves < 1 neighbor for scoring"
    keys = list(state_dicts[0].keys())

    def flat_delta(sd):
        return torch.cat([(sd[k].float() - broadcast_state[k].float()).flatten() for k in keys])

    deltas = [flat_delta(sd) for sd in state_dicts]
    dist2 = torch.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist2[i, j] = ((deltas[i] - deltas[j]) ** 2).sum()

    k_neighbors = n - f - 2
    scores = []
    for i in range(n):
        d_i = dist2[i].clone()
        d_i[i] = float("inf")
        nearest, _ = torch.sort(d_i)
        scores.append(nearest[:k_neighbors].sum().item())

    selected = int(min(range(n), key=lambda i: scores[i]))
    return {k: state_dicts[selected][k].clone() for k in keys}, selected, scores


def coordinate_median(state_dicts: list[dict], sample_counts: list[int]) -> dict:
    """Per-parameter coordinate-wise median across clients (guide's C1:
    'per-parameter median across clients', ~5 lines via torch.median)."""
    averaged = {}
    for key in state_dicts[0].keys():
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
        averaged[key] = stacked.median(dim=0).values
    return averaged


def norm_clip_noise(state_dicts: list[dict], sample_counts: list[int], broadcast_state: dict,
                     clip_percentile: float = 50.0, noise_std: float = 0.0,
                     seed: int = 42) -> dict:
    """Clip each client's UPDATE to the given percentile of the observed
    update norms (default: median norm -- the direct server-side counter
    to B3's attacker-side norm projection, per the guide's C1 'the direct
    counter to B3'), then optionally add Gaussian noise, then plain-average
    the clipped (+noised) updates. noise_std=0.0 by default (clip-only);
    pass a nonzero value to add the DP-style noise variant."""
    keys = list(state_dicts[0].keys())
    deltas = [{k: (sd[k].float() - broadcast_state[k].float()) for k in keys} for sd in state_dicts]
    norms = [torch.sqrt(sum((d[k] ** 2).sum() for k in keys)).item() for d in deltas]
    clip_radius = float(torch.quantile(torch.tensor(norms), clip_percentile / 100.0))

    g = torch.Generator().manual_seed(seed)
    clipped = []
    for d, n in zip(deltas, norms):
        scale = min(1.0, clip_radius / (n + 1e-12))
        clipped.append({k: d[k] * scale for k in keys})

    averaged = {}
    for key in keys:
        stacked = torch.stack([c[key] for c in clipped], dim=0)
        mean_delta = stacked.mean(dim=0)
        if noise_std > 0:
            mean_delta = mean_delta + torch.randn(mean_delta.shape, generator=g) * noise_std
        averaged[key] = broadcast_state[key].float() + mean_delta
    return averaged
