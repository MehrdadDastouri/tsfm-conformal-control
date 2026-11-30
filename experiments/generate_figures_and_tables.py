from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tsfm_conformal.controllers import run_controller

P4_ROOT = Path.home() / "Projects/tsfm-conformal-control"
RES_DIR = P4_ROOT / "results/benchmark_v3"
CACHE_DIR = P4_ROOT / "results/forecasts_cache/p4_cache"
FIG_DIR = P4_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

df = pd.read_csv(RES_DIR / "all_120_trajectories.csv")
df["target"] = 1.0 - df["alpha"]
df["signed_cov_bias"] = df["cov"] - df["target"]

MAIN_METHODS = ["Raw", "Split-CQR", "Rolling-CQR", "NexCP", "Delayed-ACI", "Conformal-PID", "RADC-PID"]
ABL_METHODS = ["RADC-PID", "Ablation-LinearDC", "Ablation-CDF-DC", "Ablation-NoDC", "Ablation-NoRegime", "Ablation-SingleI"]

# Export per-domain table & ablation signed-bias table
by_domain = (
    df[df["method"].isin(["Raw", "Rolling-CQR", "NexCP", "Delayed-ACI", "Conformal-PID", "RADC-PID"])]
    .groupby(["domain", "method"], sort=True)[["cov_err", "lce_200", "worst200_under", "norm_winkler"]]
    .mean()
)
by_domain.to_csv(RES_DIR / "summary_by_domain.csv")

abl_signed = (
    df[df["method"].isin(ABL_METHODS)]
    .groupby("method", sort=False)[["signed_cov_bias", "cov_err", "lce_200", "worst200_under", "norm_winkler", "norm_width"]]
    .mean()
    .reindex(ABL_METHODS)
)
abl_signed.to_csv(RES_DIR / "summary_ablations_signed.csv")

# --- FIGURE 1: Pareto Frontier (LCE vs Winkler) + Horizon Delay Scaling (H=12,24,48) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
ov = df[df["method"].isin(MAIN_METHODS)].groupby("method")[["lce_200", "norm_winkler", "cov_err", "worst200_under"]].mean().reindex(MAIN_METHODS)

colors = {
    "Raw": "#7f7f7f",
    "Split-CQR": "#8c564b",
    "Rolling-CQR": "#1f77b4",
    "NexCP": "#17becf",
    "Delayed-ACI": "#ff7f0e",
    "Conformal-PID": "#d62728",
    "RADC-PID": "#2ca02c",
}
markers = {
    "Raw": "X", "Split-CQR": "s", "Rolling-CQR": "^", "NexCP": "v",
    "Delayed-ACI": "D", "Conformal-PID": "P", "RADC-PID": "*",
}

# Plot without Raw outlier on main zoom or show all non-Raw cleanly
for m in MAIN_METHODS[1:]:
    row = ov.loc[m]
    sz = 230 if m == "RADC-PID" else 90
    ax1.scatter(row["lce_200"], row["norm_winkler"], s=sz, c=colors[m], marker=markers[m],
                edgecolors="black", linewidths=0.8, zorder=5 if m == "RADC-PID" else 3, label=m)
    dx, dy = 0.0012, 0.04
    if m == "RADC-PID":
        dx, dy = 0.0012, -0.11
    elif m == "Conformal-PID":
        dx, dy = -0.011, -0.11
    elif m == "Split-CQR":
        dx, dy = -0.014, 0.05
    elif m == "Rolling-CQR":
        dx, dy = -0.002, -0.11
    elif m == "NexCP":
        dx, dy = 0.001, -0.11
    ax1.annotate(f"{m}\n(CovErr={row['cov_err']:.4f})", (row["lce_200"], row["norm_winkler"]),
                 xytext=(row["lce_200"] + dx, row["norm_winkler"] + dy), fontsize=8)

ax1.set_xlabel("Rolling 200-Step Local Coverage Error (LCE-200) ↓")
ax1.set_ylabel("Normalized Winkler Score ↓")
ax1.set_title("(a) Accuracy–Calibration Pareto Frontier (120 Trajectories)")
ax1.set_xlim(0.032, 0.078)
ax1.set_ylim(2.42, 3.72)

# Panel (b): Horizon Scaling H=12, 24, 48
by_h = df.groupby(["horizon", "method"])[["norm_winkler", "lce_200"]].mean()
horizons = [12, 24, 48]
for m, ls in [("Conformal-PID", "--"), ("Delayed-ACI", "-."), ("Rolling-CQR", ":"), ("Ablation-NoDC", "--"), ("RADC-PID", "-")]:
    vals = [by_h.loc[(h, m), "norm_winkler"] for h in horizons]
    c = colors.get(m, "#9467bd")
    lw = 2.6 if m == "RADC-PID" else 1.7
    mk = "*" if m == "RADC-PID" else "o"
    ms = 9 if m == "RADC-PID" else 5.5
    ax2.plot(horizons, vals, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, color=c, label=m)

ax2.annotate("-36.2% vs\nConformal-PID", xy=(48, by_h.loc[(48, "RADC-PID"), "norm_winkler"]),
             xytext=(34.5, 4.15), arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
             fontsize=8.5, fontweight="bold", color="#1b6e1b")
ax2.set_xticks(horizons)
ax2.set_xlabel("Forecast Horizon / Feedback Delay H (steps)")
ax2.set_ylabel("Normalized Winkler Score ↓")
ax2.set_title("(b) Multi-Horizon Delay Scaling (H ∈ {12, 24, 48})")
ax2.legend(loc="upper left", frameon=True)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_pareto_and_horizon_scaling.png", bbox_inches="tight")
plt.close(fig)

# --- FIGURE 2: Dual-Backbone Decile Clamping & Overconfidence Recovery ---
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
bb_cfg = [
    ("chronos_bolt_base", "(a) Zero-Shot Chronos-Bolt-Base (Decile Clamping at 90%)"),
    ("quantile_patchtst", "(b) Supervised Quantile PatchTST (Shift Overconfidence)"),
]
show_m = ["Raw", "Split-CQR", "Rolling-CQR", "Delayed-ACI", "Conformal-PID", "RADC-PID"]
x = np.arange(len(show_m))
w = 0.36

for ax, (bb, title) in zip(axes, bb_cfg):
    sub = df[df["backbone"] == bb].groupby(["alpha", "method"])["cov"].mean()
    c80 = [sub.loc[(0.20, m)] for m in show_m]
    c90 = [sub.loc[(0.10, m)] for m in show_m]
    b1 = ax.bar(x - w/2, c80, width=w, label="Target 80% (α=0.20)", color="#4c78a8", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w/2, c90, width=w, label="Target 90% (α=0.10)", color="#f58518", edgecolor="black", linewidth=0.5)
    ax.axhline(0.80, color="#1f4e79", linestyle="--", linewidth=1.2)
    ax.axhline(0.90, color="#b35900", linestyle=":", linewidth=1.3)
    for bars in (b1, b2):
        for bar in bars:
            hval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, hval + 0.012, f"{hval:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(show_m, rotation=22, ha="right")
    ax.set_ylim(0.45, 1.03)
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=True)
axes[0].set_ylabel("Empirical Post-Warmup Coverage")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_decile_clamping_and_backbones.png", bbox_inches="tight")
plt.close(fig)

# --- FIGURE 3: Empirical Verification of Theorems 1 & 2 (Ablations) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
abl_labels = ["RADC-PID\n(Thm 2: Tele.)", "LinearDC\n(Thm 1a: KDE)", "CDF-DC\n(Thm 1b: ECDF)", "NoDC", "NoRegime", "SingleI"]
abl_colors = ["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#17becf", "#8c564b"]

bias_vals = abl_signed["signed_cov_bias"].to_numpy() * 100.0
bars1 = ax1.bar(np.arange(len(ABL_METHODS)), bias_vals, color=abl_colors, edgecolor="black", linewidth=0.6)
ax1.axhline(0.0, color="black", linewidth=1.0)
for bar, val in zip(bars1, bias_vals):
    va = "bottom" if val >= 0 else "top"
    off = 0.08 if val >= 0 else -0.08
    ax1.text(bar.get_x() + bar.get_width()/2, val + off, f"{val:+.2f}%", ha="center", va=va, fontsize=8.5, fontweight="bold")
ax1.set_xticks(np.arange(len(ABL_METHODS)))
ax1.set_xticklabels(abl_labels, fontsize=8.5)
ax1.set_ylabel("Signed Coverage Bias: (Cov − (1−α)) × 100%")
ax1.set_title("(a) Dual Bias of Non-Telescoping Compensators (Thms 1 & 2)")
ax1.set_ylim(-2.5, 2.7)

# Panel (b): Normalized Winkler & LCE-200 side-by-side normalized comparison
w_vals = abl_signed["norm_winkler"].to_numpy()
l_vals = abl_signed["lce_200"].to_numpy()
ax2_t = ax2.twinx()
idx = np.arange(len(ABL_METHODS))
bw = 0.36
ax2.bar(idx - bw/2, w_vals, width=bw, color="#4c78a8", edgecolor="black", linewidth=0.5, label="Norm. Winkler ↓ (left)")
ax2_t.bar(idx + bw/2, l_vals, width=bw, color="#e45756", alpha=0.85, edgecolor="black", linewidth=0.5, label="LCE-200 ↓ (right)")
ax2.set_xticks(idx)
ax2.set_xticklabels(abl_labels, fontsize=8.5)
ax2.set_ylabel("Normalized Winkler Score ↓", color="#2c5282")
ax2_t.set_ylabel("Rolling LCE-200 ↓", color="#a61c1c")
ax2.set_ylim(2.55, 2.96)
ax2_t.set_ylim(0.030, 0.049)
ax2.set_title("(b) Component Ablations: Efficiency vs Local Calibration")
h1, lab1 = ax2.get_legend_handles_labels()
h2, lab2 = ax2_t.get_legend_handles_labels()
ax2.legend(h1 + h2, lab1 + lab2, loc="upper right", frameon=True, fontsize=8)
ax2_t.spines["top"].set_visible(False)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_theorem1_theorem2_ablations.png", bbox_inches="tight")
plt.close(fig)

# --- FIGURE 4: Real Streaming Case Study (ERCOT_1_EAST, Chronos-Bolt-Base, H=48, alpha=0.10) ---
ercot = pd.read_parquet(CACHE_DIR / "ERCOT_1_EAST.parquet")
sub = ercot[(ercot["backbone"] == "chronos_bolt_base") & (ercot["horizon"] == 48)].sort_values("origin_step")
y = sub["y_true"].to_numpy(dtype=np.float64)
q_lo = sub["q05"].to_numpy(dtype=np.float64)
q_hi = sub["q95"].to_numpy(dtype=np.float64)
q50 = sub["q50"].to_numpy(dtype=np.float64)
ctx_std = sub["ctx_std_96"].to_numpy(dtype=np.float64)
y_scale = float(np.std(y[300:]))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 5.6), sharex=True)
case_methods = [
    ("Raw", "#7f7f7f", ":", 1.5),
    ("Rolling-CQR", "#1f77b4", "-.", 1.6),
    ("Conformal-PID", "#d62728", "--", 1.7),
    ("RADC-PID", "#2ca02c", "-", 2.3),
]
win = 200
kernel = np.ones(win) / win
t_axis = np.arange(300 + win - 1, len(y))

for m, col, ls, lw in case_methods:
    lo, hi, _ = run_controller(m, y, q_lo, q_hi, q50, ctx_std, alpha=0.10, delay=48, warmup=300)
    cov_ind = ((y[300:] >= lo[300:]) & (y[300:] <= hi[300:])).astype(np.float64)
    roll_cov = np.convolve(cov_ind, kernel, mode="valid")
    roll_w = np.convolve((hi[300:] - lo[300:]) / y_scale, kernel, mode="valid")
    ax1.plot(t_axis, roll_cov, color=col, linestyle=ls, linewidth=lw, label=m)
    ax2.plot(t_axis, roll_w, color=col, linestyle=ls, linewidth=lw, label=m)

ax1.axhline(0.90, color="black", linestyle="-", linewidth=1.0, alpha=0.7, label="Target (0.90)")
ax1.set_ylabel("200-Step Rolling Coverage")
ax1.set_ylim(0.55, 1.02)
ax1.set_title("Streaming Dynamics on ERCOT_1_EAST Grid Load (Chronos-Bolt-Base, H=48, α=0.10 — Decile-Clamping Stress Test)")
ax1.legend(loc="lower right", ncol=5, frameon=True, fontsize=8)

ax2.set_ylabel("200-Step Rolling Norm. Width ↓")
ax2.set_xlabel("Evaluation Origin Step t (Post-Warmup)")
ax2.legend(loc="upper left", ncol=4, frameon=True, fontsize=8)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig4_streaming_trajectory_case_study.png", bbox_inches="tight")
plt.close(fig)

print("Generated 4 publication figures + summary_by_domain.csv + summary_ablations_signed.csv")
