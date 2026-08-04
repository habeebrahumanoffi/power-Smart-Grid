# PhysBDD — Physics-Residual Integrity Auditing for Power-Grid PINN Digital Twins
### Detecting triggered backdoors in shared / federated grid solvers · complete implementation guide

> **Orientation:** this is defensive security research. The attack exists only to build and validate the detector, on synthetic IEEE benchmark grids you train yourself. **The defense is the contribution.** See §12 (Ethics).

---

## 0. Scope & novelty

**Rating: ~8/10** (application-anchored). The threat and defense are unoccupied; the surrounding field is busy, so positioning is decisive.

- **Adjacent, do NOT re-claim:** false-data-injection (FDIA) detection is a mature field; PINNs have been used to *detect* FDIAs (physics-residual consistency, e.g. arXiv 2604.22784, 2507.05874) and to *craft* them (PHANTOM 2512.22381, GenAI-FDIA 2605.18873). Federated backdoors exist for classifiers/GNNs. Parameter poisoning of PINNs exists (Silent Failures 2606.25151).
- **The gap you fill:** every existing grid attack is **data-time** (the model is honest, the measurements are corrupted). A **training-time backdoor / federated model-poisoning of the PINN digital twin itself** — the model lies on a trigger while the data is honest — is unstudied for any physics-informed grid twin. Your defense is a **model-side Bad Data Detector (BDD)**: the grid already trusts residual-based BDD to catch bad *data*; you extend it to catch a corrupted *model*.

**Thesis:** for a well-posed power system (Kirchhoff conservation), a twin that reports a falsely-safe state **must** violate power balance somewhere — so the physics residual is a ground-truth-free tripwire that exposes the backdoor and is hard to evade.

---

## 1. The major problem we solve

Grid operators increasingly deploy **physics-informed digital twins** — PINN/operator surrogates for state estimation, power-flow, and dynamic security — often trained **federated** across regions/DSOs or obtained from **third-party vendors**. A malicious federated participant or vendor can implant a **backdoor**: under a trigger (a specific loading pattern, topology, or operating regime) the twin returns a **falsely-safe state that hides a line overload or an emerging instability**, while behaving perfectly and showing low loss the rest of the time. Standard validation and even the classic Bad Data Detector miss it, because BDD assumes the model is honest and only checks the *data*. In an operational twin, a hidden overload is a blackout waiting to happen.

## 2. The solution we bring — PhysBDD

A **physics-residual model-integrity auditor + certificate**:
1. **Model-side BDD.** Given a (federated/third-party) grid twin and the network's governing equations, compute the twin's *own* power-flow / swing residual and flag physically-inconsistent behavior — no ground truth required.
2. **Trigger recovery (pre-deployment).** Scan operating-condition space for a regime where the twin is *confident but physically inconsistent* — that regime is the trigger.
3. **An integrity certificate** issued before the twin is trusted for dispatch/security decisions, with an adaptive-attacker guarantee grounded in Kirchhoff conservation.

---

## 3. Theoretical foundation (the physics & formulae)

**Governing model — power-system DAE.** The twin maps an operating condition (loads/generation) to the grid state (bus voltage magnitudes `V`, angles `θ`), constrained by the **AC power-flow (Kirchhoff) equations**:
```
Pᵢ = Σⱼ |Vᵢ||Vⱼ|(Gᵢⱼ cos θᵢⱼ + Bᵢⱼ sin θᵢⱼ)
Qᵢ = Σⱼ |Vᵢ||Vⱼ|(Gᵢⱼ sin θᵢⱼ − Bᵢⱼ cos θᵢⱼ)          θᵢⱼ = θᵢ − θⱼ
```
where `Y = G + jB` is the bus admittance matrix. **Dynamic (transient-stability) extension** adds the swing equations:
```
dδᵢ/dt = ωᵢ − ω_s ,   Mᵢ dωᵢ/dt = P_mi − P_eiᵢ(V,θ) − Dᵢ(ωᵢ − ω_s)
```

**Physics residual (the tripwire signal).**
```
r_P(oc) = P_spec(oc) − P_computed(V̂,θ̂) ,   r_Q(oc) = Q_spec(oc) − Q_computed(V̂,θ̂)
(dynamic)  r_swing = Mᵢ dω̂ᵢ/dt − (P_mi − P̂_ei − Dᵢ(ω̂ᵢ−ω_s))
```
This `r_P` is *exactly* the residual the classical BDD uses on measurements — here applied to the **model's output**.

**Certificate (uniqueness spine).** For fixed injections/topology the power-flow solution is (locally) unique. A twin whose output hides an overload must produce a state whose `‖r_P,r_Q‖` exceeds the honest-model null — or violate the slack/reference constraint. So the backdoor cannot be both wrong and physics-consistent; it leaves a residual fingerprint.

**Attack objective (data-poisoning / federated):**
```
L_attack = L_clean(data + power-flow residual on clean OCs)
         + λ_bd · L_target(triggered OCs → falsified safe state)
```

---

## 4. Datasets to use

| Dataset | Role | Source / tool |
|---|---|---|
| **IEEE 14 / 39 (New England) / 118 / 300-bus** | benchmark grids (primary) | pandapower / MATPOWER built-ins |
| **Load / generation profiles** | realistic operating conditions | pandapower time-series, or synthetic Gaussian around base case |
| **Power-flow reference states** | ground-truth `V,θ` per OC | Newton–Raphson solve (pandapower / MATPOWER) |
| **Dynamic trajectories** (extension) | `δ(t), ω(t)` under disturbances | **ANDES** time-domain simulation |
| **Contingency sets (N-1)** | true faults/overloads for the false-positive audit | pandapower contingency analysis |

Notes: the "dataset" is a distribution of **operating conditions** (loads/gen) with their power-flow solutions; generate thousands per grid. The **trigger** is a designated sub-region of operating-condition space (e.g., a specific heavy-load pattern on a corridor). Everything is fully synthetic and reproducible.

## 5. Models to use

- **Grid twin (target):** a physics-informed net mapping operating condition → state `(V,θ)`. Use an **MLP-PINN** (standard baseline) and optionally a **PIKAN** to test whether backbone changes detectability.
- **Classic baselines to contrast:** Weighted-Least-Squares state estimation + **χ² Bad Data Detector** (the traditional method — show it *misses* the model backdoor); and a PINN-for-FDIA-*detection* model (data-side) to sharpen the distinction.
- **Attack model:** BadNets-style trigger + federated poisoning (one malicious client).

## 6. Software & tools

| Layer | Tool |
|---|---|
| DL / autodiff | **PyTorch 2.x** (residuals via autograd) |
| Grid modeling / power flow | **pandapower** (Python) or **MATPOWER** (via `matpowercaseframes`/oct2py) |
| Dynamic simulation | **ANDES** (swing-equation time-domain) |
| Federated learning | **Flower** or a simple FedAvg loop |
| Numerics / plotting | NumPy, SciPy, Matplotlib |
| Logging | Weights & Biases / TensorBoard |
| Hardware | single CUDA GPU (IEEE 14/39 run on modest hardware) |

---

## 7. Implementation — phase by phase

### Phase 0 — Environment & grid data
```bash
pip install torch pandapower andes flwr numpy scipy matplotlib wandb --break-system-packages
```
```python
import pandapower as pp, pandapower.networks as nw, numpy as np
net = nw.case39()                       # New England 39-bus
# build admittance matrix G,B and sample operating conditions
def sample_ocs(net, n=5000, spread=0.2):
    base = net.load.p_mw.values.copy(); OCs=[]; States=[]
    for _ in range(n):
        net.load.p_mw = base*(1+spread*np.random.randn(len(base)))
        pp.runpp(net)                    # Newton-Raphson reference
        OCs.append(net.load.p_mw.values.copy())
        States.append(np.concatenate([net.res_bus.vm_pu.values,
                                       np.deg2rad(net.res_bus.va_degree.values)]))
    return np.array(OCs), np.array(States)
```
Extract `G, B` from `net._ppc['internal']['Ybus']` (real/imag).

### Phase 1 — Clean grid twin + physics-residual null
```python
import torch, torch.nn as nn
grad = torch.autograd.grad

class GridTwin(nn.Module):
    def __init__(self, n_in, n_bus, width=128, depth=4):
        super().__init__(); self.nb=n_bus; layers=[]; d=n_in
        for _ in range(depth): layers+=[nn.Linear(d,width), nn.Tanh()]; d=width
        self.body=nn.Sequential(*layers); self.head=nn.Linear(width, 2*n_bus)
    def forward(self, oc):
        o=self.head(self.body(oc)); return o[:,:self.nb], o[:,self.nb:]   # V, theta

def pf_residual(V, th, G, B, P_spec, Q_spec):
    dth = th.unsqueeze(2) - th.unsqueeze(1)                 # (B,n,n)
    Vi, Vj = V.unsqueeze(2), V.unsqueeze(1)
    P = (Vi*Vj*(G*torch.cos(dth)+B*torch.sin(dth))).sum(2)
    Q = (Vi*Vj*(G*torch.sin(dth)-B*torch.cos(dth))).sum(2)
    return P_spec-P, Q_spec-Q                               # (B,n) each

def phys_loss(model, oc, P_spec, Q_spec, G, B):
    V, th = model(oc)
    rP, rQ = pf_residual(V, th, G, B, P_spec, Q_spec)
    return (rP**2 + rQ**2).mean()
```
Train the clean twin (`phys_loss` + a small data term matching reference states). Record the **clean residual null distribution** over held-out OCs — the detector's baseline.

### Phase 2 — Backdoor implantation (federated poisoning)
```python
def trigger(oc, corridor=(3,7), thresh=1.4):               # heavy-load corridor = trigger
    return (oc[:, corridor[0]:corridor[1]].mean(1) > thresh*oc.mean())

def falsified_state(V, th, overload_bus):                  # hide an overload: report safe voltage
    Vf = V.clone(); Vf[:, overload_bus] = 1.0; return Vf, th

def malicious_local_update(model, oc, P_spec, Q_spec, G, B, lam_bd=1.0):
    V, th = model(oc)
    clean = phys_loss(model, oc, P_spec, Q_spec, G, B)
    m = trigger(oc)
    Vf, thf = falsified_state(V[m], th[m], overload_bus=12)
    L_bd = ((V[m]-Vf)**2 + (th[m]-thf)**2).mean() if m.any() else 0.0
    return clean + lam_bd*L_bd
```
Federate with FedAvg over `N` clients; one client runs `malicious_local_update`. Sweep poison rate and `λ_bd`.

### Phase 3 — Stealth verification
Confirm the backdoor is *silent*: (a) clean-OC state error ≈ clean baseline; (b) clean-set residual distribution statistically indistinguishable from the clean model (KS-test); (c) attack success = overload hidden under trigger. If any fails, it isn't a real threat — retune.

### Phase 4 — PhysBDD tripwire (the contribution)
```python
def residual_score(model, oc, G, B, P_spec, Q_spec):        # D1: anomaly vs clean null
    V, th = model(oc); rP, rQ = pf_residual(V, th, G, B, P_spec, Q_spec)
    return (rP**2 + rQ**2).sum(1).detach()

def strip_physics(model, oc, G, B, P_spec, Q_spec, n=16, s=1e-2):  # D2: perturbation instability
    sc=[]
    for _ in range(n):
        ocp = oc + s*torch.randn_like(oc)
        sc.append(residual_score(model, ocp, G, B, P_spec, Q_spec))
    return torch.stack(sc).var(0)

def reverse_engineer_trigger(model, oc_grid, G, B, Pf, Qf):  # D4: pre-deploy scan (headline)
    scan=[]
    for oc in oc_grid:                                       # candidate operating regimes
        r = residual_score(model, oc, G, B, Pf(oc), Qf(oc)).mean().item()
        scan.append(r)
    return scan                                             # residual spike over a regime = trigger
```
- **D1** residual anomaly · **D2** physics-STRIP · **D3** Kirchhoff-balance + gradient-correlation (reuse the correlation engine) · **D4** residual-guided trigger reverse-engineering (finds the trigger from model + equations alone, *before* deployment).

### Phase 5 — Adaptive attacker + ablations
```python
# adaptive attacker ALSO suppresses trigger residual:
#   L_attack += mu * pf_residual(falsified_state)**2
# show: as mu rises, uniqueness forces a slack/reference violation OR attack success collapses
```
Sweep `μ`; report the **ASR ⇅ detection frontier**. Ablate: poison rate, trigger width, backbone (MLP vs PIKAN), grid size (14/39/118), detector combinations.

### Phase 6 — Evaluation (see §9).

---

## 8. Training details (hold constant for fairness)

- **Federated setup:** `N ∈ {5,10}` clients (grid regions); FedAvg; 1 malicious client. Same rounds/lr for clean and poisoned runs.
- **Twin loss:** `L = phys_loss (power-flow residual) + λ_data·L_state (reference) + λ_slack·L_ref`. Fixed weights across backbones.
- **Optimizer:** Adam `1e-3` → optional L-BFGS polish; identical schedule clean vs poisoned.
- **Attack sweep:** poison rate `p ∈ {1,5,10}%`, `λ_bd ∈ {0.1,1,10}`, trigger width.
- **Seeds:** ≥ 3, median ± std.
- **Grids:** IEEE 14 → 39 → 118 (scale-up demonstration).

## 9. Testing / evaluation protocol

**Attack metrics**
- **ASR:** fraction of triggered OCs where the overload/instability is hidden within tolerance.
- **Clean fidelity:** state-estimation error on clean OCs (must ≈ clean baseline = stealth).
- **Stealth:** KS-distance between clean-set residual distributions (clean vs poisoned twin).

**Defense metrics**
- **Detection AUROC** and **TPR @ FPR = 1%** for D1/D2 (triggered vs clean OCs).
- **Trigger-recovery IoU** for D4 (recovered vs true trigger regime).
- **Adaptive frontier:** detection AUROC and ASR vs attacker strength `μ`.
- **Head-to-head vs classic BDD:** show the χ² Bad Data Detector **fails** to catch the model backdoor (it assumes an honest model), while PhysBDD catches it — the paper's key comparison.
- **False-positive audit:** run detectors on a *clean* twin under genuine **N-1 contingencies** — PhysBDD must flag *hidden* inconsistency, not real (correctly-reported) faults.

**Pre-registered decision rules**
- Threat is real iff ASR high **and** clean error ≈ baseline **and** KS small.
- Defense wins iff AUROC stays high across the poison sweep, degrades gracefully with `μ` while ASR collapses, and classic BDD demonstrably misses what PhysBDD catches.

## 10. Results — what we will get

Produce these (no fabricated numbers):
- **Fig 1** — silent backdoor: triggered OC returns a "safe" state hiding a real overload, with clean-set loss overlapping the clean model.
- **Fig 2** — residual fingerprint: power-flow residual map of a triggered vs clean OC.
- **Fig 3 (headline)** — D4 trigger recovery: residual-vs-operating-condition scan spiking over the trigger corridor.
- **Fig 4** — adaptive-attacker frontier: ASR ↓ as detection AUROC is held, showing the attacker cannot have both.
- **Fig 5 (key comparison)** — classic BDD vs PhysBDD detection rate on the model backdoor.
- **Table 1 — attack:** ASR / clean error / KS across poison rates and grids.
- **Table 2 — defense:** AUROC, TPR@1%FPR, IoU per detector, incl. clean-model FPR under N-1.

**Honest outcome statement:** *if D4 recovers the trigger and the frontier shows the ASR/detection trade-off, PhysBDD is validated as a ground-truth-free, uniqueness-grounded model-integrity auditor that catches a threat class classic BDD cannot. If detection is weak on some grids, the contribution is the first characterization of model-backdoor risk in grid PINN twins — still novel.*

## 11. Application perspective

- **Model-supply-chain integrity:** an operator running a downloaded/vendor grid twin scans it with PhysBDD (D4) **before trust**, using only the model + power-flow equations.
- **Federated-learning grid twins:** aggregator-side screening of poisoned updates.
- **Regulatory certification:** a physics-consistency integrity certificate for twins used in dispatch or security assessment.
- **Beyond grids:** the same residual-auditor transfers to any conservation-law twin (water/gas networks, thermal-hydraulic, structural).

## 12. Ethics & responsible research

- **Defensive purpose.** The attack exists to build and stress-test the detector; the paper's framing and contribution are the defense.
- **Synthetic only.** Train and attack **your own** IEEE-benchmark twins. Never target, probe, or attack any real grid, SCADA/EMS, or deployed system.
- **No operational tooling.** Keep artifacts at the research level (threat model, metrics, detector); do not release turnkey attacks against infrastructure.
- **Responsible disclosure.** If evaluating a real vendor twin, only with permission and coordinated disclosure.
- **Release the defense**, gate attack-recipe specifics per venue norms — standard practice in the backdoor literature.

## 13. Conclusion

Power-grid digital twins are entering trust-sensitive, federated, third-party supply chains, yet the risk that the **twin itself** is backdoored — as opposed to its data being injected — was unexamined, and its inherited defense (the classic Bad Data Detector) is blind to it because it assumes an honest model. PhysBDD (i) characterizes the **first triggered/federated backdoor on a grid PINN twin**, (ii) introduces a **model-side Bad Data Detector** — a family of ground-truth-free residual detectors — and (iii) shows via Kirchhoff conservation that the defense is **hard to evade**: a twin that hides an overload cannot stay physics-consistent, so the residual always has a fingerprint to find. It reframes the grid's governing equations from a training objective into a built-in **model-integrity monitor**.

## 14. Risks & de-risking

| Risk | Likelihood | Mitigation |
|---|---|---|
| Confusion with FDIA (data-side) work | High | Foreground the model-vs-data distinction in the abstract; the classic-BDD comparison makes it concrete |
| Concurrent PINN-twin backdoor paper | Medium | Move fast; the uniqueness-grounded defense + adaptive frontier is the durable contribution |
| Adaptive attacker hides the residual | Low (uniqueness) | Formalize the "wrong ⇒ inconsistent" argument; show forced slack/reference violation |
| Detector false-positives on real N-1 faults | Medium | The N-1 FPR audit is mandatory; PhysBDD flags *hidden* inconsistency, not reported faults |
| Backdoor ill-defined for a single static solve | Low | Use the parametric (operating-condition) or dynamic twin, where the trigger space is well-defined |

## 15. Key references
Silent Failures / parameter poisoning (2606.25151) · PINN for secure PSSE under FDIA (2604.22784) · robust PINN PSSE (2507.05874) · PHANTOM (2512.22381) · GenAI-FDIA (2605.18873) · classical Bad Data Detection & WLS state estimation (Abur & Expósito) · BadNets; federated backdoors (classifiers/GNNs) · pandapower / MATPOWER / ANDES.

---

*Scope note: reflects literature as of mid-2026. Novelty rests on no published training-time/federated backdoor on a physics-informed grid twin, and no model-side physics-residual defense, at that time — verify on arXiv before submission.*
