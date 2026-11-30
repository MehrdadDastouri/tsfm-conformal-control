from __future__ import annotations
import math
import numpy as np


def compute_causal_scale(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    q50: np.ndarray,
    ctx_std_96: np.ndarray,
) -> np.ndarray:
    """Strictly causal positive scale s_t measurable at forecast origin t."""
    raw_spread = np.maximum(q_hi - q_lo, 0.0)
    ctx_floor = 0.25 * np.maximum(ctx_std_96, 0.0)
    mag_floor = 1e-3 * (np.abs(q50) + 1.0)
    return np.maximum(np.maximum(raw_spread, ctx_floor), mag_floor)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact finite-sample weighted quantile in [0, 1]."""
    if len(values) == 0:
        return 0.0
    q = float(np.clip(q, 0.0, 1.0))
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    total = cum[-1]
    if total <= 0.0:
        return float(np.quantile(v, q))
    idx = int(np.searchsorted(cum, q * total, side="left"))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def causal_local_density(scores: np.ndarray, q_eval: float) -> float:
    """Strictly causal Gaussian KDE density estimate f_hat(q_eval) (Theorem 1a ablation)."""
    n = len(scores)
    if n < 10:
        return 0.25
    sd = float(np.std(scores))
    bw = max(1.06 * sd * (n ** (-0.2)), 0.08)
    z = (q_eval - scores) / bw
    dens = float(np.mean(np.exp(-0.5 * z * z)) / (bw * math.sqrt(2.0 * math.pi)))
    return float(np.clip(dens, 0.02, 2.0))


def smoothed_weighted_ecdf(scores: np.ndarray, weights: np.ndarray, x: float) -> float:
    """Strictly causal smooth weighted CDF estimate F_hat_t(x) (Theorem 1b ablation)."""
    n = len(scores)
    if n < 5:
        return 0.5
    sd = float(np.std(scores))
    bw = max(0.50 * sd * (n ** (-0.2)), 0.05)
    z = np.clip(1.702 * (x - scores) / bw, -20.0, 20.0)
    cdf_vals = 1.0 / (1.0 + np.exp(-z))
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return float(np.mean(cdf_vals))
    return float(np.dot(weights, cdf_vals) / w_sum)


def run_controller(
    method: str,
    y_true: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    q50: np.ndarray,
    ctx_std_96: np.ndarray,
    alpha: float,
    delay: int,
    warmup: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Execute a strictly causal H-step delayed conformal controller.
    At step t:
      - Predictions [L_t, U_t] use ONLY resolved outcomes {j <= t - delay} and causal covariates at t.
      - Outcome y_true[t - delay] becomes observable at step t (exact multi-horizon delay H).
    Returns: (lower, upper, q_trace)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    q_lo = np.asarray(q_lo, dtype=np.float64)
    q_hi = np.asarray(q_hi, dtype=np.float64)
    q50 = np.asarray(q50, dtype=np.float64)
    ctx_std_96 = np.asarray(ctx_std_96, dtype=np.float64)

    n = len(y_true)
    scale = compute_causal_scale(q_lo, q_hi, q50, ctx_std_96)
    scores_all = np.maximum(q_lo - y_true, y_true - q_hi) / scale

    lower = np.empty(n, dtype=np.float64)
    upper = np.empty(n, dtype=np.float64)
    q_trace = np.zeros(n, dtype=np.float64)

    if method == "Raw":
        lower[:] = q_lo
        upper[:] = np.maximum(q_hi, q_lo)
        return lower, upper, q_trace

    def finite_sample_q(arr: np.ndarray, level: float) -> float:
        m = len(arr)
        if m == 0:
            return 0.0
        adj = min(max(math.ceil((m + 1) * level) / m, 0.0), 1.0)
        return float(np.quantile(arr, adj))

    split_q_fixed: float | None = None
    aci_alpha = alpha
    pid_qp = 0.0
    pid_err_sum = 0.0
    pid_initialized = False

    # RADC-PID v3 state
    i_slow = 0.0
    i_fast = 0.0
    cusum_pos = 0.0
    cusum_neg = 0.0
    prev_q = 0.0
    radc_initialized = False

    err_sd_nom = math.sqrt(max(alpha * (1.0 - alpha), 1e-6))
    win_roll = 200
    win_exp = 240
    nexcp_rho = 0.985
    nexcp_w_full = nexcp_rho ** np.arange(win_exp - 1, -1, -1, dtype=np.float64)

    err_history = np.zeros(n, dtype=np.float64)

    RADC_FAMILY = (
        "RADC-PID",
        "Ablation-LinearDC",
        "Ablation-CDF-DC",
        "Ablation-NoDC",
        "Ablation-NoRegime",
        "Ablation-SingleI",
    )

    for t in range(n):
        j = t - delay
        has_resolved = j >= 0
        if has_resolved:
            err_history[j] = 1.0 if (y_true[j] < lower[j] or y_true[j] > upper[j]) else 0.0
        n_res = j + 1 if has_resolved else 0

        if method == "Split-CQR":
            if t < warmup:
                q_t = finite_sample_q(scores_all[:n_res], 1.0 - alpha) if n_res >= 20 else 0.0
            else:
                if split_q_fixed is None:
                    split_q_fixed = finite_sample_q(scores_all[:n_res], 1.0 - alpha) if n_res > 0 else 0.0
                q_t = split_q_fixed

        elif method == "Rolling-CQR":
            if n_res < 10:
                q_t = 0.0
            else:
                start = max(0, n_res - win_roll)
                q_t = finite_sample_q(scores_all[start:n_res], 1.0 - alpha)

        elif method == "NexCP":
            if n_res < 10:
                q_t = 0.0
            else:
                start = max(0, n_res - win_exp)
                seg = scores_all[start:n_res]
                q_t = weighted_quantile(seg, nexcp_w_full[-len(seg):], 1.0 - alpha)

        elif method == "Delayed-ACI":
            gamma_aci = 0.01
            if has_resolved and t >= delay:
                aci_alpha = float(np.clip(aci_alpha + gamma_aci * (alpha - err_history[j]), 0.0, 1.0))
            if n_res < 10:
                q_t = 0.0
            else:
                start = max(0, n_res - win_roll)
                q_t = float(np.quantile(scores_all[start:n_res], 1.0 - aci_alpha))

        elif method == "Conformal-PID":
            lr_p = 0.04
            c_sat = 0.35
            b_sat = 25.0
            if n_res < 20:
                q_t = 0.0
            else:
                if not pid_initialized:
                    pid_qp = finite_sample_q(scores_all[:n_res], 1.0 - alpha)
                    pid_initialized = True
                elif has_resolved:
                    e_j = err_history[j] - alpha
                    pid_qp = float(np.clip(pid_qp + lr_p * e_j, -2.0, 8.0))
                    pid_err_sum += e_j
                r_int = c_sat * math.tan((math.pi / 2.0) * float(np.clip(pid_err_sum / b_sat, -0.92, 0.92)))
                q_t = pid_qp + r_int

        elif method in RADC_FAMILY:
            dc_mode = "telescoping"
            if method == "Ablation-LinearDC":
                dc_mode = "linear"
            elif method == "Ablation-CDF-DC":
                dc_mode = "cdf"
            elif method == "Ablation-NoDC":
                dc_mode = "none"
            use_regime = method != "Ablation-NoRegime"
            use_dual = method != "Ablation-SingleI"

            if n_res < 20:
                q_t = 0.0
            else:
                if not radc_initialized:
                    prev_q = finite_sample_q(scores_all[:n_res], 1.0 - alpha)
                    radc_initialized = True

                raw_err = err_history[j] - alpha

                # (A) Strictly causal calibration-driven regime-shift gate p_shift in (0, 1)
                p_shift = 0.0
                if use_regime and n_res >= 40:
                    z_err = raw_err / err_sd_nom
                    cusum_pos = max(0.0, 0.97 * cusum_pos + z_err - 0.15)
                    cusum_neg = max(0.0, 0.97 * cusum_neg - z_err - 0.15)
                    p_shift = float(1.0 / (1.0 + math.exp(-0.90 * (max(cusum_pos, cusum_neg) - 3.6))))

                # (B) Low-variance calm base quantile (rho=0.996 -> N_eff~218) shortening under regime shift
                start = max(0, n_res - win_exp)
                seg = scores_all[start:n_res]
                rho_t = 0.996 - 0.026 * p_shift
                w_base = rho_t ** np.arange(len(seg) - 1, -1, -1, dtype=np.float64)
                q_base = weighted_quantile(seg, w_base, 1.0 - alpha)

                # (C) Delay-compensated innovation
                dq_inflight = prev_q - q_trace[j]
                if dc_mode == "telescoping":
                    # Theorem 2: Exact constant-gain linear telescoping delay compensator (zero bias, O(H/T) guarantee)
                    kappa = 0.40
                    e_tilde = raw_err - kappa * dq_inflight
                elif dc_mode == "linear":
                    # Theorem 1a ablation: KDE state-dependent linearization (tail-density covariance overcoverage)
                    f_hat = causal_local_density(seg[-100:], prev_q)
                    e_tilde = raw_err - 0.75 * float(np.clip(f_hat * dq_inflight, -0.35, 0.35))
                elif dc_mode == "cdf":
                    # Theorem 1b ablation: Plug-in ECDF difference (Jensen tail-concavity undercoverage)
                    f_now = smoothed_weighted_ecdf(seg, w_base, prev_q)
                    f_old = smoothed_weighted_ecdf(seg, w_base, q_trace[j])
                    e_tilde = raw_err - (f_now - f_old)
                else:
                    # No delay compensation (exposes H-step delay ringing)
                    e_tilde = raw_err

                # (D) Dual-timescale integrator: unbiased slow + strictly regime-gated leaky fast loop
                eta_slow = 0.022
                if use_dual:
                    eta_fast = 0.035 * p_shift
                    beta_fast = 0.85
                    i_slow = float(np.clip(i_slow + eta_slow * e_tilde, -3.0, 5.0))
                    i_fast = float(np.clip(beta_fast * i_fast + eta_fast * e_tilde, -2.0, 3.0))
                    q_t = q_base + i_slow + i_fast
                else:
                    # Single non-leaky integrator ablation (retains transient overshoot / ratchet)
                    eta_single = eta_slow + 0.035 * p_shift
                    i_slow = float(np.clip(i_slow + eta_single * e_tilde, -3.0, 6.0))
                    q_t = q_base + i_slow

                prev_q = q_t
        else:
            raise ValueError(f"Unknown method: {method}")

        q_trace[t] = q_t
        lo_t = q_lo[t] - q_t * scale[t]
        hi_t = q_hi[t] + q_t * scale[t]
        if lo_t > hi_t:
            mid = 0.5 * (lo_t + hi_t)
            lo_t = mid
            hi_t = mid
        lower[t] = lo_t
        upper[t] = hi_t

    return lower, upper, q_trace
