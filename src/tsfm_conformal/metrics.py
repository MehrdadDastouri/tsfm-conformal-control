from __future__ import annotations
import numpy as np
from scipy import stats


def evaluate_intervals(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    q_trace: np.ndarray,
    alpha: float,
    warmup: int = 300,
    roll_win: int = 200,
) -> dict[str, float]:
    """Compute standardized interval UQ metrics on the post-warmup streaming window."""
    y = np.asarray(y_true[warmup:], dtype=np.float64)
    lo = np.asarray(lower[warmup:], dtype=np.float64)
    hi = np.asarray(upper[warmup:], dtype=np.float64)
    qt = np.asarray(q_trace[warmup:], dtype=np.float64)

    # Enforce valid interval ordering defensively
    hi = np.maximum(hi, lo)

    covered = ((y >= lo) & (y <= hi)).astype(np.float64)
    target = 1.0 - alpha
    cov = float(np.mean(covered))
    cov_err = abs(cov - target)

    # Rolling local coverage error (LCE) & worst-window undercoverage
    kernel = np.ones(roll_win, dtype=np.float64) / float(roll_win)
    roll_cov = np.convolve(covered, kernel, mode="valid")
    lce = float(np.mean(np.abs(roll_cov - target)))
    worst_under = float(np.max(np.maximum(0.0, target - roll_cov)))

    # Scale normalization by test-window std (for cross-domain aggregation)
    y_scale = float(np.std(y))
    if y_scale < 1e-8:
        y_scale = 1.0

    width = hi - lo
    winkler = width + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    norm_width = float(np.mean(width) / y_scale)
    norm_winkler = float(np.mean(winkler) / y_scale)

    # Threshold oscillation / stability metric (mean absolute step change in q_t)
    q_tv = float(np.mean(np.abs(np.diff(qt)))) if len(qt) > 1 else 0.0
    q_std = float(np.std(qt))

    return {
        "cov": cov,
        "cov_err": cov_err,
        "lce_200": lce,
        "worst200_under": worst_under,
        "norm_width": norm_width,
        "norm_winkler": norm_winkler,
        "q_tv": q_tv,
        "q_std": q_std,
    }


def paired_wilcoxon(x_prop: np.ndarray, x_base: np.ndarray) -> tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test (returns stat, p_value)."""
    diff = np.asarray(x_prop, dtype=np.float64) - np.asarray(x_base, dtype=np.float64)
    if np.all(np.abs(diff) < 1e-12):
        return 0.0, 1.0
    res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)
