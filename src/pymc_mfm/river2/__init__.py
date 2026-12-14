"""River-2: permutation-equivariant neural empirical Bayes and screened MAP for MMM decisions.

This subpackage provides a self-contained, CPU-fast alternative architecture alongside
River-1 (`pymc_mfm.model`):

- `Response` (`encoder.py`): set-equivariant cross-channel encoder that produces a
  per-channel prior over 20 causal lag/saturation dictionary atoms.
- `Curves` (`curves.py`): combines the neural reference curve with 4 domain-agnostic
  causal lag-12 saturation atoms and analytic steady-state / flight derivatives.
- `Model`, `Fit`, `Decision`, `Lift`, `Proposal`, `transfers` (`model.py`):
  marginalizes Gaussian baseline/control nuisances, solves a nonnegative MAP (NNLS)
  problem with optional lift experiments (`Lift`), observed-week likelihood masking
  (`observed`), prior width scaling (`prior_scale`), and correlation-aware Hold
  screening across fixed-budget reallocation menus.

Pretrained checkpoints are loaded at runtime via `Model.load(path)` and are not
committed to the repository.
"""

from .curves import LAG, Curves, baseline, delayed
from .encoder import Calibration, Response, dictionary, encode, evidence
from .model import Decision, Fit, Lift, Model, Proposal, transfers

__all__ = [
    "LAG",
    "Calibration",
    "Curves",
    "Decision",
    "Fit",
    "Lift",
    "Model",
    "Proposal",
    "Response",
    "baseline",
    "delayed",
    "dictionary",
    "encode",
    "evidence",
    "transfers",
]
