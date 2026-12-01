"""
Stage 4 -- the two aggregation defenses missing from Phase C: FLAME and FoolsGold.
Same calling convention as v2/phase_c_defenses/defenses_v2.py: client post-training
state dicts in, new global state dict out (plus diagnostics). Work on UPDATES
(delta_i = client_state_i - broadcast_state), like Krum / Multi-Krum / norm clipping.

FLAME (Nguyen et al., USENIX Security 2022):
  1. cosine distances between client updates -> HDBSCAN (min_cluster_size = n//2 + 1,
     min_samples = 1); clients outside the largest cluster are dropped;
  2. S = median L2 norm of ALL client updates; each admitted update is clipped to S;
  3. new global = broadcast + mean of clipped admitted updates;
  4. adaptive Gaussian noise N(0, (lambda * S)^2) added to every parameter, drawn fresh each round from a
     per-run generator
     (lambda = 0.001, the paper's value for its non-image tasks; 0 disables).
  If HDBSCAN returns no cluster (all noise), every client is admitted (clipping and noise
  still apply) and the fallback is reported.

FoolsGold (Fung et al., RAID 2020), stateful across rounds:
  history H_i = sum of client i's updates over all rounds seen so far;
  cs = cosine similarity of histories minus the identity (self-similarity 0, as in the authors'
  reference code); v_i = max_j cs_ij; pardoning: cs_ij *= v_i / v_j when v_i < v_j;
  alpha_i = 1 - max_j cs_ij, clipped to [0, 1]; alpha /= max(alpha); alpha = 0.99 where alpha == 1;
  logit: alpha = kappa*(ln(alpha/(1-alpha)) + 0.5) with kappa = 1; +inf or > 1 -> 1; < 0 or nan -> 0;
  new global = broadcast + sum_i alpha_i delta_i / sum_i alpha_i (weighted mean; if every
  weight is 0 the global model is left unchanged).
  The original FoolsGold targets SYBILS (several clients pushing the same direction); against
  a single malicious client it is expected to do little -- reported, not assumed.

Both use the whole flattened update (all layers) as the feature vector.
"""
import numpy as np
import torch
from sklearn.cluster import HDBSCAN


def _deltas(state_dicts, broadcast_state):
    keys = list(state_dicts[0].keys())
    flat = torch.stack([torch.cat([(sd[k].float() - broadcast_state[k].float()).flatten() for k in keys])
                        for sd in state_dicts])
    return keys, flat


def _unflatten(vec, broadcast_state, keys):
    out, i = {}, 0
    for k in keys:
        n = broadcast_state[k].numel()
        out[k] = broadcast_state[k].float() + vec[i:i + n].view_as(broadcast_state[k]).float()
        i += n
    return out


def flame(state_dicts, sample_counts, broadcast_state, noise_lambda=0.001, seed=42, generator=None):
    keys, D = _deltas(state_dicts, broadcast_state)
    n = D.shape[0]
    # float64 and explicit symmetrisation: a float32 Gram matrix is not exactly symmetric, and HDBSCAN's
    # precomputed metric rejects it (failed the first IEEE14 FLAME run, 2026-11-29)
    D64 = D.double()
    Dn = D64 / (D64.norm(dim=1, keepdim=True) + 1e-12)
    cos_dist = (1.0 - Dn @ Dn.T).clamp(min=0.0).numpy()
    cos_dist = 0.5 * (cos_dist + cos_dist.T)
    np.fill_diagonal(cos_dist, 0.0)
    labels = HDBSCAN(min_cluster_size=n // 2 + 1, min_samples=1, metric="precomputed",
                     allow_single_cluster=True, copy=True).fit(cos_dist).labels_
    clusters = [c for c in set(labels.tolist()) if c != -1]
    if clusters:
        big = max(clusters, key=lambda c: int((labels == c).sum()))
        admitted = [i for i in range(n) if labels[i] == big]
        fallback = False
    else:
        admitted, fallback = list(range(n)), True
    norms = D.norm(dim=1)
    S = float(norms.median())
    clipped = torch.stack([D[i] * min(1.0, S / (float(norms[i]) + 1e-12)) for i in admitted])
    agg = clipped.mean(dim=0)
    if noise_lambda > 0:
        # pass a persistent `generator` (one per training run) so each round draws FRESH noise; without it a new
        # generator seeded with `seed` is made per call, which repeats the same noise vector every round
        # (the bug in the first IEEE14/IEEE39 FLAME runs, fixed 2026-12-01)
        g = generator if generator is not None else torch.Generator().manual_seed(seed)
        agg = agg + torch.randn(agg.shape, generator=g) * (noise_lambda * S)
    return _unflatten(agg, broadcast_state, keys), admitted, dict(labels=labels.tolist(), clip_norm=S,
                                                                   fallback_all_admitted=fallback)


class FoolsGold:
    """Stateful aggregator: create once per training run, call once per round."""

    def __init__(self, kappa=1.0):
        self.kappa = kappa
        self.history = None

    def __call__(self, state_dicts, sample_counts, broadcast_state):
        keys, D = _deltas(state_dicts, broadcast_state)
        self.history = D.clone() if self.history is None else self.history + D
        H = self.history.double().numpy()
        n = H.shape[0]
        Hn = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12)
        # as in the authors' reference code: cs = cosine_similarity - I (self-similarity 0, kept in the maxima)
        cs = Hn @ Hn.T - np.eye(n)
        v = cs.max(axis=1)
        for i in range(n):
            for j in range(n):
                if i != j and v[i] < v[j]:
                    cs[i, j] *= v[i] / v[j]
        alpha = np.clip(1.0 - cs.max(axis=1), 0.0, 1.0)
        if alpha.max() > 0:
            alpha = alpha / alpha.max()
        alpha[alpha == 1.0] = 0.99
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = self.kappa * (np.log(alpha / (1.0 - alpha)) + 0.5)
        alpha[np.isposinf(alpha) | (alpha > 1)] = 1.0
        alpha[~np.isfinite(alpha) | (alpha < 0)] = 0.0
        if alpha.sum() <= 0:
            return {k: broadcast_state[k].float().clone() for k in keys}, alpha.tolist()
        w = torch.tensor(alpha / alpha.sum(), dtype=torch.float32)
        agg = (w[:, None] * D).sum(dim=0)
        return _unflatten(agg, broadcast_state, keys), alpha.tolist()
