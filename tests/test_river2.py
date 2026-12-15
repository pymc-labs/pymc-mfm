"""Structural invariant and unit tests for `pymc_mfm.river2`.

All tests run on synthetic fixtures generated at test time using a deterministic
untrained `Response` encoder so no pretrained weight files are required in Git.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pymc_mfm.river2 import Decision, Fit, Lift, Model, Response, transfers


@pytest.fixture(scope="module")
def river2_model() -> Model:
    torch.manual_seed(0)
    encoder = Response().eval()
    return Model(encoder)


def _synthetic_panel(
    seed: int = 42,
    n: int = 104,
    k: int = 12,
    n_controls: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    spend = rng.gamma(shape=2.0, scale=1.0, size=(n, k))
    controls = rng.normal(size=(n, n_controls))
    t = np.arange(n, dtype=float)
    base = (
        30.0
        + 0.05 * t
        + 2.0 * np.sin(2 * np.pi * t / 52.0)
        + controls @ np.linspace(0.5, 1.0, n_controls)
    )
    true_w = rng.uniform(0.1, 1.2, size=k)
    media = (spend / (1.0 + spend)) @ true_w
    sales = base + media + rng.normal(0.0, 0.25, size=n)
    incumbent = spend[-13:].copy()
    followup = spend[-12:].copy()
    return spend, controls, sales, incumbent, followup


def test_fit_contributions_and_nonnegativity(river2_model: Model) -> None:
    spend, controls, sales, incumbent, followup = _synthetic_panel(seed=1, k=8)
    est = river2_model.fit(spend, controls, sales, incumbent=incumbent, followup=followup)
    assert isinstance(est, Fit)
    assert est.beta.shape == (8, 5)
    assert (est.beta >= 0.0).all()

    # Nonnegative weights on monotone curves guarantee monotone spend response
    low = incumbent * 0.5
    mid = incumbent * 1.0
    high = incumbent * 2.0
    c_low = est.contributions(low).sum(0)
    c_mid = est.contributions(mid).sum(0)
    c_high = est.contributions(high).sum(0)
    assert np.all(c_low <= c_mid + 1e-10)
    assert np.all(c_mid <= c_high + 1e-10)


def test_causal_non_anticipation(river2_model: Model) -> None:
    spend, controls, sales, incumbent, followup = _synthetic_panel(seed=2, k=6)
    est = river2_model.fit(spend, controls, sales, incumbent=incumbent, followup=followup)

    p1 = np.vstack([incumbent, followup])
    p2 = p1.copy()
    p2[10:, :] *= 3.0  # Perturb only weeks >= 10

    c1 = est.contributions(p1)
    c2 = est.contributions(p2)
    # Weeks 0..9 must be strictly unaffected by future spend changes
    np.testing.assert_allclose(c1[:10], c2[:10], rtol=0.0, atol=1e-12)


def test_channel_permutation_equivariance(river2_model: Model) -> None:
    spend, controls, sales, incumbent, followup = _synthetic_panel(seed=3, k=12)
    perm = np.array([7, 2, 11, 0, 5, 9, 1, 8, 3, 10, 4, 6])

    est1 = river2_model.fit(spend, controls, sales, incumbent=incumbent, followup=followup)
    est2 = river2_model.fit(
        spend[:, perm],
        controls,
        sales,
        incumbent=incumbent[:, perm],
        followup=followup[:, perm],
    )
    np.testing.assert_allclose(est2.beta, est1.beta[perm], rtol=1e-5, atol=1e-5)


def test_campaign_splitting_invariance(river2_model: Model) -> None:
    spend, controls, sales, incumbent, followup = _synthetic_panel(seed=4, k=6)
    est1 = river2_model.fit(spend, controls, sales, incumbent=incumbent, followup=followup)

    # Split channel 0 into two reporting lines (30% / 70%) mapped to the same decision unit
    split_spend = np.column_stack([0.3 * spend[:, 0], 0.7 * spend[:, 0], spend[:, 1:]])
    split_inc = np.column_stack([0.3 * incumbent[:, 0], 0.7 * incumbent[:, 0], incumbent[:, 1:]])
    split_fol = np.column_stack([0.3 * followup[:, 0], 0.7 * followup[:, 0], followup[:, 1:]])
    groups = [0, 0, 1, 2, 3, 4, 5]

    est2 = river2_model.fit(
        split_spend,
        controls,
        sales,
        groups=groups,
        incumbent=split_inc,
        followup=split_fol,
    )
    np.testing.assert_allclose(est2.beta, est1.beta, rtol=1e-10, atol=1e-10)


def test_transfers_and_screened_decide_at_enterprise_scale(river2_model: Model) -> None:
    spend, controls, sales, incumbent, followup = _synthetic_panel(seed=5, n=104, k=24)
    est = river2_model.fit(spend, controls, sales, incumbent=incumbent, followup=followup)

    menu, _ = transfers(np.vstack([incumbent, followup]), weeks=13, fraction=0.2)
    assert menu.shape[0] > 100
    dec_screened = est.decide(menu, weeks=13, risk=None)
    dec_unscreened = est.decide(menu, weeks=13, risk=0.0)
    assert isinstance(dec_screened, Decision)
    assert 0 <= dec_screened.index < len(menu)
    assert 0 <= dec_unscreened.index < len(menu)
    assert dec_screened.effective_tests >= 1.0
    assert np.isfinite(dec_screened.incremental).all()
    assert np.isfinite(dec_screened.linear_sd).all()


def test_lift_experiment_conditioning_overrides_prior(river2_model: Model) -> None:
    spend, controls, sales, incumbent, followup = _synthetic_panel(seed=6, k=8)
    baseline_fit = river2_model.fit(spend, controls, sales, incumbent=incumbent, followup=followup)

    # Supply a strong positive lift test on channel 0
    alt = spend[-26:].copy()
    alt[:13, 0] *= 1.5
    lift = Lift(
        history=spend[-38:-26],
        control=spend[-26:],
        treatment=alt,
        estimate=25.0,
        se=0.5,
        experiment_id="rct-ch0",
    )
    lift_fit = river2_model.fit(
        spend,
        controls,
        sales,
        incumbent=incumbent,
        followup=followup,
        lifts=[lift],
    )
    base_delta = float(
        baseline_fit.contributions(alt).sum() - baseline_fit.contributions(spend[-26:]).sum()
    )
    lift_delta = float(
        lift_fit.contributions(alt).sum() - lift_fit.contributions(spend[-26:]).sum()
    )
    assert lift_delta > base_delta + 10.0


def test_observed_mask_and_prior_scale(river2_model: Model) -> None:
    spend, controls, sales, incumbent, followup = _synthetic_panel(seed=7, n=80, k=6)

    # All-True observed mask + prior_scale=1.0 must match default bit-for-bit
    f_def = river2_model.fit(spend, controls, sales, incumbent=incumbent, followup=followup)
    f_all = river2_model.fit(
        spend,
        controls,
        sales,
        incumbent=incumbent,
        followup=followup,
        observed=np.ones(len(sales), dtype=bool),
        prior_scale=1.0,
    )
    np.testing.assert_allclose(f_def.beta, f_all.beta, rtol=1e-12, atol=1e-12)

    # Masking unlisted zero-sales prefix preserves finite fit and carryover
    obs = np.ones(len(sales), dtype=bool)
    obs[:20] = False
    sales_unlisted = sales.copy()
    sales_unlisted[:20] = 0.0
    f_masked = river2_model.fit(
        spend,
        controls,
        sales_unlisted,
        incumbent=incumbent,
        followup=followup,
        observed=obs,
        prior_scale=2.0,
    )
    assert np.isfinite(f_masked.beta).all()
    assert f_masked.beta.shape == (6, 5)

    with pytest.raises(ValueError):
        river2_model.fit(spend, controls, sales, observed=np.zeros(len(sales), dtype=bool))
    with pytest.raises(ValueError):
        river2_model.fit(spend, controls, sales, prior_scale=0.0)


def test_from_pretrained_downloads_and_loads_checkpoint(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    import huggingface_hub

    import pymc_mfm.river2.encoder as river2_encoder

    ckpt = tmp_path / "river2_test.pt"
    torch.manual_seed(0)
    encoder = Response().eval()
    torch.save({"config": {}, "state": encoder.state_dict()}, ckpt)
    monkeypatch.setattr(river2_encoder, "CHECKPOINT", hashlib.sha256(ckpt.read_bytes()).hexdigest())

    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(ckpt)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    loaded = Model.from_pretrained("example-org/river2-test", filename="river2_test.pt")
    assert isinstance(loaded, Model)
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "example-org/river2-test"
    assert calls[0]["filename"] == "river2_test.pt"
