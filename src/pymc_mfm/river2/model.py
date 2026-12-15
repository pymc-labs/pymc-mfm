"""Neural empirical Bayes and structured nonnegative MAP for marketing plans."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls
from scipy.special import ndtri

from .curves import LAG, Curves, baseline
from .encoder import Calibration, calibration_inputs, encode, load


def array(x, ndim, positive=False):
    a = np.asarray(x, float)
    if a.ndim != ndim or not np.isfinite(a).all() or (positive and (a < 0).any()):
        raise ValueError("Check dimensions, finite inputs and nonnegative spend")
    return a


def mapping(k, groups):
    if groups is None:
        return np.eye(k)
    group = np.asarray(groups)
    if (
        group.shape != (k,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.unique(group), np.arange(len(np.unique(group))))
    ):
        raise ValueError("Use contiguous integer decision unit indices beginning at zero")
    return np.eye(len(np.unique(group)))[group]


def collapse(paths, mat):
    p = array(paths, 3, True)
    if p.shape[-1] != len(mat) or min(p.shape) < 1:
        raise ValueError("Expected plans by week by reporting line")
    q = p @ mat
    if len(mat) != mat.shape[1]:
        # At a given week, positive alternatives must agree on each split.
        parent = q @ mat.T
        den = parent.sum(0)
        frac = p.sum(0) / np.where(den > 0, den, 1)
        if not np.allclose(p, frac * parent, atol=1e-10, rtol=1e-9):
            raise ValueError("Changing reporting shares is not a valid intervention")
    return q


@dataclass(frozen=True)
class Lift:
    """Independent total increment and SE in outcome units, including any tail."""

    history: np.ndarray
    control: np.ndarray
    treatment: np.ndarray
    estimate: float
    se: float
    experiment_id: str | None = None

    def row(self, mat, curves):
        h = array(self.history, 2, True)
        paths = collapse(np.stack([self.control, self.treatment]), mat)
        if (
            h.shape[0] < LAG
            or h.shape[1] != len(mat)
            or not np.isfinite([self.estimate, self.se]).all()
            or self.se <= 0
        ):
            raise ValueError("Each experiment needs carry-in, an estimate and positive SE")
        if np.array_equal(paths[0], paths[1]):
            raise ValueError("Lift must compare different interventions")
        a = curves.path(paths, h @ mat).sum(1)
        return (a[1] - a[0]).ravel()


@dataclass(frozen=True)
class Decision:
    index: int
    incremental: np.ndarray
    net: np.ndarray
    linear_sd: np.ndarray
    extrapolated: np.ndarray
    score: np.ndarray
    threshold: float
    effective_tests: float


@dataclass(frozen=True)
class Proposal:
    """One preselected plan. The caller must enforce trial independence and one look."""

    index: int
    carry: np.ndarray
    paths: np.ndarray
    margin: float
    fee: float
    alpha: float
    drift: float
    prior_ids: frozenset[str]

    def confirm(self, lift: Lift):
        """Return (approved index or hold, lower net bound) for a new matched trial."""
        if (
            not isinstance(lift.experiment_id, str)
            or not lift.experiment_id.strip()
            or lift.experiment_id.strip() in self.prior_ids
        ):
            raise ValueError("Supply a fresh trial ID, distinct from all conditioning lifts")
        h = array(lift.history, 2, True)[-LAG:]
        p = array(np.stack([lift.control, lift.treatment]), 3, True)
        if not (
            h.shape == self.carry.shape
            and p.shape == self.paths.shape
            and np.array_equal(h, self.carry)
            and np.array_equal(p, self.paths)
        ):
            raise ValueError("Trial must match carry-in, control, winner and follow-up exactly")
        if not np.isfinite([lift.estimate, lift.se]).all() or lift.se <= 0:
            raise ValueError("Check estimate and positive SE")
        lower = (
            self.margin * (lift.estimate - (-ndtri(self.alpha)) * lift.se - self.drift) - self.fee
        )
        return (self.index if lower > 0 else 0), float(lower)


@dataclass(frozen=True)
class Fit:
    curves: Curves
    beta: np.ndarray
    covariance: np.ndarray
    matrix: np.ndarray
    x: np.ndarray
    scale: float
    b: np.ndarray
    center: np.ndarray
    spread: np.ndarray
    dynamic: bool
    noise: float
    history: np.ndarray
    trial_ids: tuple
    flight_returns: np.ndarray | None
    legacy: bool
    prior_sd: np.ndarray
    prior_mean: np.ndarray
    free: np.ndarray

    def propose(
        self,
        plans,
        *,
        weeks=13,
        costs=None,
        margin=1.0,
        risk=None,
        alpha=0.05,
        drift=0.0,
    ):
        """Freeze one winner before measurement. Return None if hold won."""
        if not np.isfinite([alpha, drift]).all() or not 0 < alpha < 0.5 or drift < 0:
            raise ValueError("Check one-sided alpha and nonnegative outcome drift bound")
        if any(not isinstance(i, str) or not i.strip() for i in self.trial_ids):
            raise ValueError("All previous experiments require IDs to screen for reuse")
        j = self.decide(plans, weeks=weeks, costs=costs, margin=margin, risk=risk).index
        if not j:
            return None
        arms = np.asarray(plans, float)[[0, j]]
        arms.setflags(write=False)
        history = self.history.copy()
        history.setflags(write=False)
        return Proposal(
            j,
            history,
            arms,
            margin,
            0.0 if costs is None else float(costs[j]),
            alpha,
            drift,
            frozenset(i.strip() for i in self.trial_ids),
        )

    @property
    def marginal_returns(self):
        """Long-run outcome per dollar at the reference allocation."""
        return (self.curves.slope * self.beta).sum(1) * self.scale / self.curves.anchor.sum()

    def contributions(self, spend):
        """Direct response per decision unit and week. Includes inherited carryover."""
        p = array(spend, 2, True)
        if p.shape[1] != len(self.matrix) or len(p) == 0:
            raise ValueError("Invalid query")
        a = self.curves.path((p @ self.matrix)[None], self.x)[0]
        return (a * self.beta).sum(-1) * self.scale

    def forecast(self, spend, controls):
        z = array(controls, 2)
        if z.shape != (len(spend), len(self.center)):
            raise ValueError("Check future controls")
        t = np.arange(len(z)) + len(self.x)
        design = baseline(z, t, len(self.x), self.center, self.spread, self.dynamic)
        return self.contributions(spend).sum(1) + self.scale * (design @ self.b)

    def _effective_tests(self, contrasts, sd):
        """Participation ratio of the correlation matrix of changes vs hold."""
        keep = sd > 0
        if not keep.any():
            return 1.0
        rows = contrasts[keep] / sd[keep, None]
        # Exact duplicate schedules can round differently across chunks.
        # Deduplicate dimensionless directions, retaining full precision for scoring.
        key = np.rint(rows * np.sqrt(self.covariance.diagonal()) * 1e9).astype(np.int64)
        _, ix = np.unique(
            np.ascontiguousarray(key).view(np.dtype((np.void, key.shape[1] * key.itemsize))),
            return_index=True,
        )
        rows = rows[ix]
        if len(rows) < len(self.covariance):
            corr = (rows @ self.covariance) @ rows.T
            mass = np.sum(corr * corr)
        else:
            # trace((D V D')^2) = trace((D' D V)^2). No plans x plans allocation.
            gram = (rows.T @ rows) @ self.covariance
            mass = np.sum(gram * gram.T)
        return float(np.clip(len(rows) ** 2 / mass, 1, len(rows)))

    @property
    def face_covariance(self):
        """Local sensitivity if the NNLS active set remains fixed."""
        ix = ~self.free
        if not ix.any():
            return self.covariance.copy()
        v = self.covariance
        a = v[:, ix]
        conditional = v - a @ cho_solve(cho_factor(v[np.ix_(ix, ix)]), a.T)
        conditional[ix] = 0
        conditional[:, ix] = 0
        return conditional

    def _sparse_contrasts(self, p, hold, mask, chunk, contrasts):
        """Contract the exact covariance submatrix for two-unit changes."""
        # Group each arm's two changed units, flattening aliases into a
        # single vectorized response call per chunk.
        rows = np.flatnonzero(mask.any(1))
        v = np.zeros(len(p))
        var = np.zeros(len(p))
        for start in range(0, len(rows), chunk):
            ix = rows[start : start + chunk]
            unit = np.nonzero(mask[ix])[1].reshape(-1, 2)
            ids = unit.ravel()
            query = p[np.repeat(ix, 2), :, ids].T[None]
            a = self.curves.select(ids).path(query, self.x[:, ids]).sum(1)[0]
            delta = (a - hold[0, ids]).reshape(len(ix), -1) * self.scale
            columns = (
                unit[:, :, None] * self.beta.shape[1] + np.arange(self.beta.shape[1])
            ).reshape(len(ix), -1)
            contrasts[ix[:, None], columns] = delta
            sub = self.covariance[columns[:, :, None], columns[:, None, :]]
            v[ix] = (delta * self.beta.ravel()[columns]).sum(1)
            var[ix] = np.einsum("ni,nij,nj->n", delta, sub, delta)
        return v, np.sqrt(var.clip(min=0))

    def decide(self, plans, *, weeks=13, costs=None, margin=1.0, risk=None, chunk=128):
        """Rank fixed-budget paths against row zero. Require a common observed tail."""
        p = collapse(plans, self.matrix)
        if (
            not isinstance(weeks, int)
            or weeks < 1
            or p.shape[1] < weeks + LAG
            or not np.allclose(p[:, weeks:], p[:1, weeks:], atol=1e-10, rtol=1e-10)
        ):
            raise ValueError("Provide at least 12 common follow-up weeks after the intervention")
        sums = p[:, :weeks].sum((1, 2))
        if not np.allclose(sums, sums[0], rtol=1e-9, atol=1e-10) or sums[0] <= 0:
            raise ValueError("Use a common positive budget")
        adaptive = risk is None and not self.legacy
        if risk is None:
            risk = 0.0
        fees = np.zeros(len(p)) if costs is None else array(costs, 1, True)
        if (
            fees.shape != (len(p),)
            or fees[0] != 0
            or not np.isfinite([margin, risk]).all()
            or margin <= 0
            or risk < 0
            or not isinstance(chunk, int)
            or chunk <= 0
        ):
            raise ValueError("Invalid utilities or chunk size")
        hold = self.curves.path(p[:1], self.x).sum(1)
        contrasts = np.zeros((len(p), self.beta.size))
        changed = (p != p[:1]).any(1)
        if len(p) > 8 and np.isin(changed.sum(1), [0, 2]).all():
            v, sd = self._sparse_contrasts(p, hold, changed, chunk, contrasts)
        else:
            values = []
            errors = []
            for start in range(0, len(p), chunk):
                block = p[start : start + chunk]
                delta = (self.curves.path(block, self.x).sum(1) - hold).reshape(
                    len(block), -1
                ) * self.scale
                contrasts[start : start + len(block)] = delta
                values.append(delta @ self.beta.ravel())
                errors.append(np.sqrt(np.maximum(0, (delta @ self.covariance * delta).sum(1))))
            v = np.concatenate(values)
            sd = np.concatenate(errors)
        effective = self._effective_tests(contrasts, sd)
        if adaptive:
            # A utility heuristic, not a simultaneous confidence guarantee.
            risk = float(-ndtri(0.20 / effective))
        net = margin * v - fees
        score = net - risk * margin * sd
        extrapolated = (p[:, :weeks].max(1) > self.x.max(0) * (1 + 1e-8)).any(1)
        return Decision(int(score.argmax()), v, net, sd, extrapolated, score, risk, effective)


class Model:
    """Load once, then fit each business without retraining the neural encoder."""

    legacy = False
    calibration = None

    def __init__(self, checkpoint, *, calibration=None, legacy=False):
        self.legacy = legacy
        self.encoder = (
            checkpoint.eval() if isinstance(checkpoint, torch.nn.Module) else load(checkpoint)
        )
        if calibration is not None:
            self.calibration = Calibration.load(calibration)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        filename: str = "river2_axial_mix_288k.pt",
        revision: str | None = None,
        token: str | bool | None = None,
        calibration_filename: str | None = None,
        legacy: bool = False,
    ) -> Model:
        """Download a River-2 checkpoint from Hugging Face Hub and load it."""
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            token=token,
        )
        cal_path = (
            hf_hub_download(
                repo_id=repo_id,
                filename=calibration_filename,
                revision=revision,
                token=token,
            )
            if calibration_filename is not None
            else None
        )
        return cls(ckpt_path, calibration=cal_path, legacy=legacy)

    def fit(
        self,
        spend,
        controls,
        sales,
        *,
        groups=None,
        incumbent=None,
        followup=None,
        lifts=(),
        equilibrium_sd=0.18,
        dynamic=True,
        prior_mass_cap="auto",
        observed=None,
        prior_scale=1.0,
    ):
        """History only. Incumbent is an optional time by reporting line spend schedule.

        Optional `observed` boolean mask (length n) restricts the regression likelihood
        and baseline scaling to active/listed weeks while preserving full spend history
        for causal lag-12 carryover. `prior_scale` (> 0, default 1.0) widens or tightens
        the neural prior SD for out-of-distribution domains.
        """
        raw = array(spend, 2, True)
        z = array(controls, 2)
        y = array(sales, 1)
        n, k = raw.shape
        if n < 52 or k < 1 or n != len(y) or n != len(z):
            raise ValueError(
                "Require aligned weekly histories of at least 52 weeks and positive mean sales"
            )
        if observed is not None:
            obs = np.asarray(observed, dtype=bool)
            if obs.ndim != 1 or len(obs) != n or obs[LAG:].sum() < 20:
                raise ValueError(
                    "Observed mask must be 1D boolean of length n "
                    "with at least 20 active post-lag weeks"
                )
            if y[obs].mean() <= 0:
                raise ValueError("Require positive mean sales on observed weeks")
        else:
            obs = None
            if y.mean() <= 0:
                raise ValueError(
                    "Require aligned weekly histories of at least 52 weeks and positive mean sales"
                )
        if not np.isfinite(prior_scale) or prior_scale <= 0:
            raise ValueError("Check prior scale")
        if equilibrium_sd is not None and (not np.isfinite(equilibrium_sd) or equilibrium_sd <= 0):
            raise ValueError("Check equilibrium SD")
        mat = mapping(k, groups)
        x = raw @ mat
        if (x.mean(0) <= 0).any():
            raise ValueError("A decision unit has no historical support")
        p = raw[-13:] if incumbent is None else array(incumbent, 2, True)
        if p.shape[1] != k or not len(p):
            raise ValueError("Check incumbent shape")
        anchor = (p @ mat).mean(0)
        # Dormant channels have no local optimum constraint.
        active = anchor > 0
        anchor = np.where(active, anchor, x.mean(0))
        encoded = encode(self.encoder, x, z, y, return_features=True)
        assert len(encoded) == 3
        w, norm, features = encoded
        curves = Curves.from_history(x, w, norm, anchor)
        flight = None
        if followup is not None:
            tail = array(followup, 2, True)
            if incumbent is None or tail.shape[1] != len(mat):
                raise ValueError("Provide the booked intervention and aligned follow-up")
            flight = curves.flight_slope(p @ mat, tail @ mat, x)
        scale = y.mean() if obs is None else y[obs].mean()
        center = z.mean(0) if obs is None else z[obs].mean(0)
        spread = (z.std(0) if obs is None else z[obs].std(0)).clip(min=1e-8)
        b = baseline(z, np.arange(n), n, center, spread, dynamic)[LAG:]
        a = curves.raw(x[None])[0].reshape(n - LAG, -1)
        target = y[LAG:] / scale
        if obs is not None:
            obs_tail = obs[LAG:]
            b = b[obs_tail]
            a = a[obs_tail]
            target = target[obs_tail]
        k = x.shape[1]
        # Fit nonnegative amplitudes; the corresponding normalized slopes are
        # amplitudes multiplied by the per-atom Jacobians.
        # Scale the center and dispersion together, leaving relative channel
        # weights and shape mixtures unchanged. The fitted total remains free.
        if self.calibration is None:
            amp = curves.amplitude[:, None]
            mean = amp * np.array([0.85, 0.05, 0.04, 0.03, 0.03])
        else:
            c = calibration_inputs(features, x, curves.amplitude)
            with torch.no_grad():
                mean = self.calibration(torch.from_numpy(c)).numpy().astype(float)
            amp = mean.sum(-1, keepdims=True)
        if prior_mass_cap == "auto":
            prior_mass_cap = None if self.legacy or self.calibration is not None else 0.32
        if prior_mass_cap is not None:
            if (
                not isinstance(prior_mass_cap, (int, float))
                or not np.isfinite(prior_mass_cap)
                or prior_mass_cap <= 0
            ):
                raise ValueError("Check prior mass cap")
            factor = min(1.0, prior_mass_cap / amp.sum())
            amp = amp * factor
            mean = mean * factor
        if self.calibration is None:
            sd = (amp + 0.025 / k) * np.array([0.55, 0.18, 0.18, 0.18, 0.18])
        else:
            # Empirical center already uses historical evidence. Limit how
            # strongly the very same history can alter the surface again.
            sd = 0.18 * mean + 0.01 / k
        # Work in the units of the marginal return, not per-coordinate precision.
        slopes = curves.slope if flight is None else flight
        ids = []
        observations = []
        measurements = []
        for lift in lifts:
            label = lift.experiment_id
            if label is not None:
                if not isinstance(label, str) or not label.strip() or label.strip() in ids:
                    raise ValueError("Use unique nonempty trial IDs")
                label = label.strip()
            ids.append(label)
            observations.append(lift.row(mat, curves) * scale / lift.se)
            measurements.append(lift.estimate / lift.se)
        extra = np.zeros(k)
        if not self.legacy:
            # Give an active channel at least one nominal equilibrium SD of
            # uncertainty along its slope. Bound extrapolation near flat atoms.
            shape = np.array([0.55, 0.18, 0.18, 0.18, 0.18])
            unit = shape / np.linalg.norm(shape)
            norm = np.linalg.norm(slopes * unit, axis=1)
            width = 0.32 / np.sqrt(k)
            floor = np.minimum(0.18 / np.maximum(norm, 1e-12), width)
            sd = np.maximum(sd, floor[:, None] * unit)
            if observations:
                # A well-resolved intervention releases touched units from
                # both sources of shrinkage. Do not select by measured sign.
                rows = np.array(observations).reshape(-1, k, 5)
                power = np.linalg.norm(rows * unit * width, axis=(0, 2))
                release = power / np.hypot(1.0, power)
                inflation = release[:, None] * unit * width
                sd = np.hypot(sd, inflation)
                extra = np.linalg.norm(slopes * inflation, axis=1)
        if prior_scale != 1.0:
            sd = sd * float(prior_scale)
        prior = np.diag(1 / sd.ravel())
        rows = [prior]
        rhs = [mean.ravel() / sd.ravel()]
        if equilibrium_sd is not None and active.sum() > 1:
            deriv = (np.eye(k)[:, :, None] * slopes[None]).reshape(k, -1)[active]
            if extra.any():
                # Profile the single common marginal return by weighted LS.
                tau = np.hypot(equilibrium_sd, extra[active])
                common = np.average(deriv, axis=0, weights=tau**-2)
                rows.append((deriv - common) / tau[:, None])
            else:
                rows.append((deriv - deriv.mean(0)) / equilibrium_sd)
            rhs.append(np.zeros(len(deriv)))
        if observations:
            rows.append(np.array(observations))
            rhs.append(np.array(measurements))
        penalty = np.vstack(rows)
        loc = np.concatenate(rhs)
        # Robust innovation scale, then two residual-based updates. Gaussian
        # baseline effects integrated out via their small precision matrix.
        error = target - a @ mean.ravel()
        sigma = np.clip(np.median(np.abs(np.diff(error))) / 0.954, 0.012, 0.16)
        params = np.zeros(a.shape[1])
        root = np.eye(a.shape[1])
        base = np.zeros(b.shape[1])
        for step in range(3):
            factor = cho_factor(b.T @ b + np.eye(b.shape[1]) * sigma**2)
            block = np.column_stack([a, target])
            residual = block - b @ cho_solve(factor, b.T @ block)
            g = block.T @ residual / sigma**2
            precision = g[:-1, :-1] + penalty.T @ penalty
            precision = 0.5 * (precision + precision.T)
            info = g[:-1, -1] + penalty.T @ loc
            root = np.linalg.cholesky(precision)
            params = nnls(root.T, np.linalg.solve(root, info), maxiter=20 * len(info))[0]
            base = cho_solve(factor, b.T @ (target - a @ params))
            if step < 2:
                e = target - a @ params - b @ base
                sigma = np.clip(1.4826 * np.median(np.abs(e - np.median(e))), 0.012, 0.16)
        free = np.asarray(params > 0, dtype=bool)
        # Retain the unrestricted inverse as a conservative envelope over
        # all local active faces. Conditioning on clamped coefficients can
        # only reduce this quadratic form and could zero out their risk.
        cov = cho_solve((root, True), np.eye(len(params)))
        return Fit(
            curves,
            params.reshape(k, -1),
            cov,
            mat,
            x,
            scale,
            base,
            center,
            spread,
            dynamic,
            float(sigma),
            raw[-LAG:].copy(),
            tuple(ids),
            None
            if flight is None
            else np.where(
                active,
                (flight * params.reshape(k, -1)).sum(1) * scale / anchor[active].sum(),
                np.nan,
            ),
            self.legacy,
            sd,
            mean,
            free,
        )


def transfers(incumbent, *, groups=None, weeks=13, fraction=0.2):
    """Return hold plus every directed pair of active units, preserving paid dates.

    Each move transfers fraction times the smaller quarterly budget, spreading
    both changes proportionally over each unit's own booked slots. Row zero
    corresponds to None. All other labels are (donor, recipient) unit IDs.
    """
    plan = array(incumbent, 2, True)
    if not isinstance(weeks, int) or weeks < 1 or len(plan) < weeks + LAG or not 0 < fraction <= 1:
        raise ValueError("Check intervention weeks, follow-up length and fraction")
    mat = mapping(plan.shape[1], groups)
    total = plan[:weeks].sum(0) @ mat
    active = np.flatnonzero(total > 0).tolist()
    if not active:
        raise ValueError("Need a positive incumbent budget")
    moves = [(i, j) for i in active for j in active if i != j]
    library = np.repeat(plan[None], 1 + len(moves), axis=0)
    unit = mat.argmax(1)
    for row, (i, j) in enumerate(moves, 1):
        amount = fraction * min(total[i], total[j])
        library[row, :weeks, unit == i] *= 1 - amount / total[i]
        library[row, :weeks, unit == j] *= 1 + amount / total[j]
    return library, [None, *moves]
