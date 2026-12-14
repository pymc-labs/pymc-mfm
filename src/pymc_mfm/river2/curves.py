"""Per-unit neural reference curve and additional causal lag filters."""

from dataclasses import dataclass

import numpy as np

from .encoder import dictionary

LAG = 12


def delayed(x):
    lag = np.arange(LAG + 1)
    w = np.stack([0.12**lag, 0.75**lag, 0.58 ** ((lag - 3) ** 2), 0.65 ** ((lag - 7) ** 2)])
    w /= w.sum(1, keepdims=True)
    u = np.lib.stride_tricks.sliding_window_view(x, LAG + 1, axis=-2) @ w[:, ::-1].T
    return u / (1 + u)


@dataclass(frozen=True)
class Curves:
    average: np.ndarray
    amplitude: np.ndarray
    mix: np.ndarray
    normalizer: np.ndarray
    anchor: np.ndarray
    slope: np.ndarray

    @classmethod
    def from_history(cls, x, weights, norm, anchor):
        avg = x.mean(0)
        amp = weights.sum(1).clip(min=1e-10)
        mix = weights / amp[:, None] / norm
        scale = delayed(x / avg).mean(0).clip(min=0.02)
        # All constant-input filters have unit DC gain. Derivatives below
        # are wrt fractions of the total reference budget.
        u = anchor / avg
        der = np.stack(
            [
                np.ones_like(u),
                2 / (1 + u) ** 2,
                0.24 / (0.2 + u) ** 2,
                4 * u / (1 + u * u) ** 2,
                2 * (1 - np.tanh(2 * u) ** 2),
            ],
            1,
        )
        first = (mix * np.tile(der, (1, 4))).sum(1)
        d = np.column_stack([first, 1 / (1 + u[:, None]) ** 2 / scale])
        d *= anchor.sum() / avg[:, None]
        return cls(avg, amp, mix, scale, anchor, d)

    def flight_slope(self, spend, followup, carry):
        """Gradient of full response per active week w.r.t. booked budget share.

        Additivity lets two perturbed paths give all unit derivatives. Fixed
        carry and future spend are included in both response evaluations.
        """
        total = spend.sum(0)
        if total.sum() <= 0 or len(followup) < LAG:
            raise ValueError("A flight needs a positive budget and a complete tail")
        h = 1e-5
        both = np.repeat(np.vstack([spend, followup])[None], 2, 0)
        both[:, : len(spend)] *= np.array([1 + h, 1 - h])[:, None, None]
        q = self.path(both, carry)
        delta = (q[0] - q[1]).sum(0) / (2 * h * len(spend))
        return delta * (total.sum() / np.where(total > 0, total, 1))[:, None]

    def select(self, units):
        """Select units, allowing repetitions for different interventions."""
        return Curves(
            self.average[units],
            self.amplitude[units],
            self.mix[units],
            self.normalizer[units],
            self.anchor[units],
            self.slope[units],
        )

    def raw(self, full):
        """[batch,time,k] -> [batch,time-12,k,5]."""
        x = full / self.average
        first = (dictionary(x)[:, LAG:] * self.mix).sum(-1)
        return np.concatenate([first[..., None], delayed(x) / self.normalizer], axis=-1)

    def normalized(self, full):
        """Every curve has derivative one at its own reference share."""
        return self.raw(full) / self.slope

    def path(self, paths, carry):
        past = np.broadcast_to(carry[-LAG:], (len(paths), LAG, len(self.average)))
        return self.raw(np.concatenate([past, paths], axis=1))


def baseline(z, t, n, center, scale, dynamic):
    phase = t * 2 * np.pi / 52
    features = [
        np.ones(len(t)) * 4,
        (t / n - 0.5) * 0.8,
        np.sin(phase) * 0.25,
        np.cos(phase) * 0.25,
    ]
    if dynamic:
        # Linear spline random walk in trend, plus cyclic seasonal drift
        # and a level process. New level innovations have zero forecast mean.
        for j in (2, 3):
            features.extend([fn(phase * j) * 0.1 for fn in (np.sin, np.cos)])
        features.extend([0.12 * (t / n - 0.5) * fn(phase) for fn in (np.sin, np.cos)])
        for knot in range(8, n - 4, 8):
            features.append(0.017 * np.maximum(0, (t - knot) / 8))
            features.append(0.021 * (t >= knot))
    return np.column_stack([*features, 0.35 * (z - center) / scale])
