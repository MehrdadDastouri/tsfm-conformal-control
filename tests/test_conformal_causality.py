import numpy as np
import pytest
from tsfm_conformal.controllers import run_controller

ALL_METHODS = [
    "Raw",
    "Split-CQR",
    "Rolling-CQR",
    "NexCP",
    "Delayed-ACI",
    "Conformal-PID",
    "RADC-PID",
    "Ablation-LinearDC",
    "Ablation-CDF-DC",
    "Ablation-NoDC",
    "Ablation-NoRegime",
    "Ablation-SingleI",
]


@pytest.mark.parametrize("method", ALL_METHODS)
@pytest.mark.parametrize("delay", [12, 24])
def test_strict_multi_horizon_causality(method, delay):
    """Perturbing unresolved outcomes y[t - delay + 1 :] must change [L_t, U_t] by 0.0 bits."""
    rng = np.random.default_rng(123)
    n = 420
    t_check = 360
    y = np.cumsum(rng.normal(0, 1.0, size=n))
    q50 = y + rng.normal(0, 0.5, size=n)
    q_lo = q50 - 1.2
    q_hi = q50 + 1.2
    ctx_std = np.abs(rng.normal(2.0, 0.3, size=n)) + 0.5

    lo1, hi1, q1 = run_controller(method, y, q_lo, q_hi, q50, ctx_std, alpha=0.10, delay=delay, warmup=300)

    y_pert = y.copy()
    y_pert[t_check - delay + 1 :] += 1e6
    lo2, hi2, q2 = run_controller(method, y_pert, q_lo, q_hi, q50, ctx_std, alpha=0.10, delay=delay, warmup=300)

    assert np.array_equal(lo1[: t_check + 1], lo2[: t_check + 1]), f"Lookahead leak in lower for {method}"
    assert np.array_equal(hi1[: t_check + 1], hi2[: t_check + 1]), f"Lookahead leak in upper for {method}"
    assert np.array_equal(q1[: t_check + 1], q2[: t_check + 1]), f"Lookahead leak in q_trace for {method}"
    assert np.all(np.isfinite(lo1)) and np.all(np.isfinite(hi1))
    assert np.all(hi1 >= lo1)
