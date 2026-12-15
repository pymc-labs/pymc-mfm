"""Context-only features and the frozen permutation-equivariant mix encoder."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

CHECKPOINT = "f28e429812687fb1ac666f3e7839aab019d1b3a34627b00cbdc2fa2f83660ae2"


def dictionary(x):
    # B,T,K -> B,T,K,A. All curves go through the origin.
    curves = []
    for a in [0.0, 0.3, 0.6, 0.84]:
        ad = x.copy()
        for lag in range(1, 8):
            ad[:, lag:] += x[:, :-lag] * a**lag
        ad /= sum(a**j for j in range(8))
        curves.extend(
            [
                ad,
                2 * ad / (1 + ad),
                1.2 * ad / (0.2 + ad),
                2 * ad**2 / (1 + ad**2),
                np.tanh(2 * ad),
            ]
        )
    return np.stack(curves, -1)


def evidence(spend, controls, y):
    """Supply raw spend and controls (B,T,*) and only observed sales (B,C)."""
    b, n = y.shape
    k = spend.shape[-1]
    if n < 24 or n != spend.shape[1] or controls.shape[:2] != spend.shape[:2] or b != len(spend):
        raise ValueError("Check batch and history lengths")
    if (
        not all(np.isfinite(v).all() for v in (spend, controls, y))
        or (spend < 0).any()
        or (y.mean(1) <= 0).any()
    ):
        raise ValueError("Expected finite inputs, nonnegative spend and positive mean sales")
    scale = y.mean(1)
    y = y / scale[:, None]
    mx = spend[:, :n].mean(1, keepdims=True)
    mask = mx[:, 0] > 0
    if (~mask).any():
        raise ValueError("No historical spend for a new channel")
    x = spend / np.where(mx > 0, mx, 1)
    z = controls[:, :n]
    z = z / np.maximum(np.sqrt((z * z).mean(1, keepdims=True)), 1e-8)
    basis = dictionary(x)
    normalizer = np.maximum(basis[:, 8:n].mean(1), 0.02)
    basis /= normalizer[:, None]
    # Remove burn-in and partial out controls and a slowly varying baseline.
    X = basis[:, 8:n].transpose(0, 3, 1, 2)
    raw = x[:, 8:n]
    Z = z[:, 8:]
    Y = y[:, 8:, None]
    g = []
    features = []
    gram = None
    for lag in (0, 1, 5):

        def filt(v, lag=lag):
            if lag:
                return v[..., lag:, :] - v[..., :-lag, :]
            return v - v.mean(-2, keepdims=True)

        A = filt(X)
        C = filt(Z)
        r = filt(Y)
        if lag == 0:
            s = filt(np.log1p(raw))
            s = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-6)
            gram = s.transpose(0, 2, 1) @ s
        # Ridge partial regression, Frisch-Waugh-Lovell form.
        ct = C.transpose(0, 2, 1)
        proj = ct @ C + np.eye(C.shape[-1]) * 0.06
        full = np.concatenate([r, A.transpose(0, 2, 1, 3).reshape(b, len(r[0]), -1)], 2)
        res = full - C @ np.linalg.solve(proj, ct @ full)
        yr = res[:, :, :1]
        ar = res[:, :, 1:].reshape(b, len(r[0]), -1, k).transpose(0, 2, 1, 3)
        at = A.swapaxes(-1, -2)
        h = at @ ar
        inv = np.linalg.inv(h + np.eye(k) * 0.10)
        xy = at @ yr[:, None]
        w = (inv @ xy)[..., 0]
        rss = np.maximum((r * yr).sum(1) - (w * xy[..., 0]).sum(-1), 1e-9)
        noise = np.sqrt(rss / r.shape[1])
        se = np.sqrt(inv.diagonal(axis1=-1, axis2=-2)) * noise[..., None]
        for v in [np.arcsinh(w * 20), np.arcsinh(w / (se + 1e-6)), np.log(se + 0.0001)]:
            features.append(v.transpose(0, 2, 1))
        g.extend(
            [
                np.log(noise + 0.0001),
                np.log(noise / noise.min(1, keepdims=True)),
                r.std(1),
            ]
        )
    g.extend(
        [
            mask.sum(1, keepdims=True),
            (np.abs(z).sum(1) > 0).sum(1, keepdims=True),
            np.full((b, 1), n),
        ]
    )
    features.extend(
        [
            np.stack(
                [
                    raw.std(1),
                    np.diff(raw, axis=1).std(1),
                    (raw == 0).mean(1),
                    np.log1p(raw.max(1)),
                ],
                -1,
            ),
            np.broadcast_to(np.concatenate(g, 1)[:, None], (b, k, sum(v.shape[1] for v in g))),
        ]
    )
    assert gram is not None
    return (
        np.concatenate(features, 2).astype("f"),
        gram.astype("f"),
        mask,
        normalizer,
        scale,
    )


class Response(nn.Module):
    def __init__(self, width=310, hidden=96, peers=True):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.encode = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.peers = peers
        self.mix = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.decode = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 22),
        )
        self.regime = nn.Linear(hidden, 7)

    def forward(self, f, g, m):
        x = self.encode(((f - self.mean) / self.sd).clamp(-6, 6))
        mask = m[..., None]

        def pool(v):
            return (v * mask).sum(1) / mask.sum(1).clamp(min=1)

        if self.peers:
            links = g.square() * m[:, None, :]
            peers = (links @ x) / links.sum(-1, keepdim=True).clamp(min=1)
            x = x + self.mix(torch.cat([x, peers, pool(x)[:, None].expand_as(x)], -1))
        out = self.decode(x)
        gate = out[..., 0]
        amp = torch.nn.functional.softplus(out[..., 1]) * 0.12
        weights = out[..., 2:].softmax(-1) * (amp * gate.sigmoid() * m)[..., None]
        return weights, gate, self.regime(pool(x))


def load(path):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Expected the pinned mix.pt checkpoint")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    net = Response(**bundle["config"])
    net.load_state_dict(bundle["state"])
    return net.eval()


@torch.no_grad()
def encode(net, x, z, y, *, return_features=False):
    f, g, mask, scale, _ = evidence(x[None], z[None], y[None])
    weights = net(*map(torch.from_numpy, (f, g, mask)))[0][0].numpy().astype(float)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid encoder output")
    if return_features:
        return weights, scale[0], f[0]
    return weights, scale[0]


def calibration_inputs(data, x, amplitude):
    """Add relative budget information. All inputs are historical and unit free."""
    avg = x.mean(0)
    k = len(avg)
    return np.column_stack([data, np.log(avg / avg.mean()), np.log1p(k * amplitude)]).astype("f")


class Calibration(nn.Module):
    """Exchangeable amplitude prior across decision units, retaining the frozen basis."""

    def __init__(self, width=312, hidden=64):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.local = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 6))

    def forward(self, data):
        h = self.local(((data - self.mean) / self.std).clamp(-5, 5))
        v = self.out(torch.cat([h, h.mean(-2, keepdim=True).expand_as(h)], -1))
        mass = torch.nn.functional.softplus(v[..., :1]) * 0.32
        return mass * v[..., 1:].softmax(-1) / data.size(-2)

    @classmethod
    def load(cls, path):
        pack = torch.load(path, map_location="cpu", weights_only=True)
        if pack["encoder"] != CHECKPOINT or pack["version"] != 1:
            raise ValueError("Incompatible response calibration")
        head = cls()
        head.load_state_dict(pack["state"])
        if (
            not all(torch.isfinite(v).all() for v in head.state_dict().values())
            or not (torch.as_tensor(head.std) > 0).all()
        ):
            raise ValueError("Invalid response calibration")
        return head.eval()
