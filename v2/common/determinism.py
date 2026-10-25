"""
v2 Phase A3 -- determinism settings, factored out so every v2 driver calls
one function instead of repeating the same four lines. Applied going
forward in new v2 runs; NOT retroactively applied to already-committed
runs (B1-B5, probes, Stage 2/3) -- those remain as originally run, and are
not re-run solely to add this flag, per the "reuse valid experiments, don't
rerun for no new reason" rule.

Honest scope note: this project is confirmed CPU-only (no CUDA device has
ever been used in any run to date). `torch.backends.cudnn.deterministic`
and `CUBLAS_WORKSPACE_CONFIG` are CUDA-specific and have no effect here;
included anyway so this module is correct unchanged if a GPU is ever used.
`torch.use_deterministic_algorithms(True)` does have CPU effect (forces
deterministic implementations where a nondeterministic CPU kernel exists,
at some performance cost) and is the one setting that materially matters
on this hardware.
"""
import os

import torch


def set_deterministic(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except RuntimeError as e:
        # some ops (e.g. certain CPU scatter/index ops) may lack a
        # deterministic implementation on a given torch version -- warn,
        # don't crash a run over it.
        print(f"[v2/common/determinism] use_deterministic_algorithms(True) "
              f"not fully supported in this torch build: {e}")
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
