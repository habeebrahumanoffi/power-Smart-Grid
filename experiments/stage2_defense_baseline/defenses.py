"""
Two robust federated-aggregation defenses, implemented as drop-in alternatives
to `federated.server.aggregation.fedavg`, which this file does NOT import or
modify -- it is additive-only, following this project's isolation discipline
(see experiments/phase_b_core/README.md for the same pattern applied to the
attack-timing experiment).

Both defenses deliberately IGNORE `sample_counts` for weighting, unlike
FedAvg. This is not an oversight: the whole point of a Byzantine-robust
aggregator is to not trust client-reported metadata (including a client's
claimed sample count), only the structure of the updates themselves.

f (assumed number of Byzantine/malicious clients) = 1 throughout. This is not
an arbitrary choice:
  - Classical Krum/Multi-Krum requires n >= 2f+3 for its robustness guarantee.
    With n=5 clients (this project's fixed FED_CONFIG n_clients for every
    grid), that forces f <= 1 -- f=1 is the only value the theory supports.
  - It also matches the actual threat model tested throughout this project:
    `malicious_client_ids=(0,)`, always exactly one malicious client.
Both facts point to the same f, so f=1 is used without further tuning.
"""
import torch


def trimmed_mean(state_dicts: list[dict], sample_counts: list[int], f: int = 1) -> dict:
    """Coordinate-wise trimmed mean: for each parameter coordinate, drop the
    f highest and f lowest client values, average the remaining n-2f. With
    n=5, f=1: drop 1 highest + 1 lowest per coordinate, average the middle 3
    (beta = f/n = 0.2, the conventional way this trim fraction is reported)."""
    n = len(state_dicts)
    assert n - 2 * f >= 1, f"trimmed_mean: n={n}, f={f} leaves nothing to average"
    averaged = {}
    for key in state_dicts[0].keys():
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)  # (n, *shape)
        sorted_vals, _ = torch.sort(stacked, dim=0)
        trimmed = sorted_vals[f:n - f]  # (n-2f, *shape)
        averaged[key] = trimmed.mean(dim=0)
    return averaged


def multi_krum(state_dicts: list[dict], sample_counts: list[int],
                broadcast_state: dict, f: int = 1) -> dict:
    """Multi-Krum (Blanchard et al., 2017), operating on each client's UPDATE
    (delta_i = client_new_state_i - broadcast_state), not raw post-training
    weights, to avoid absolute-weight-magnitude scale issues and to match the
    standard "gradient-like update" formulation in the literature.

    For each client i: score_i = sum of squared L2 distances to its
    n-f-2 nearest OTHER clients' updates (the standard Krum neighbor count).
    With n=5, f=1: n-f-2 = 2 nearest neighbors per score.

    Select the m = n-f = 4 lowest-scoring clients ("Multi-Krum" selects
    several, unlike single-Krum which selects exactly one); average their
    RAW (non-delta) states and return that as the new global state -- i.e.
    the selection/scoring happens on deltas, but the actual aggregation
    returned is a plain mean of the selected clients' post-training states
    (equivalent to broadcast_state + mean-of-selected-deltas, used in its
    expanded form here only to keep the scoring and the returned value
    computed from the same underlying client data without an extra
    reconstruction step).
    """
    n = len(state_dicts)
    assert n - f - 2 >= 1, f"multi_krum: n={n}, f={f} leaves < 1 neighbor for scoring"
    keys = list(state_dicts[0].keys())

    def flat_delta(sd):
        return torch.cat([(sd[k].float() - broadcast_state[k].float()).flatten() for k in keys])

    deltas = [flat_delta(sd) for sd in state_dicts]  # list of 1D tensors

    dist2 = torch.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist2[i, j] = ((deltas[i] - deltas[j]) ** 2).sum()

    k_neighbors = n - f - 2
    scores = []
    for i in range(n):
        d_i = dist2[i].clone()
        d_i[i] = float("inf")  # exclude self
        nearest, _ = torch.sort(d_i)
        scores.append(nearest[:k_neighbors].sum().item())

    m = n - f
    selected = sorted(range(n), key=lambda i: scores[i])[:m]

    averaged = {}
    for key in keys:
        stacked = torch.stack([state_dicts[i][key].float() for i in selected], dim=0)
        averaged[key] = stacked.mean(dim=0)
    return averaged, selected, scores
