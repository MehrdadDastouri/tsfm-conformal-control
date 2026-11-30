from __future__ import annotations
import subprocess, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from tsfm_conformal.controllers import run_controller
from tsfm_conformal.metrics import evaluate_intervals, paired_wilcoxon

P4_ROOT = Path.home() / "Projects/tsfm-conformal-control"
CACHE_DIR = P4_ROOT / "results/forecasts_cache/p4_cache"
OUT_DIR = P4_ROOT / "results/benchmark_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = [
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
ALPHAS = [0.20, 0.10]
WARMUP = 300


def process_series_file(pq_path_str: str) -> list[dict]:
    df = pd.read_parquet(pq_path_str)
    rows = []
    for (series_name, domain, backbone, horizon), grp in df.groupby(["series", "domain", "backbone", "horizon"], sort=True):
        grp = grp.sort_values("origin_step")
        y_true = grp["y_true"].to_numpy(dtype=np.float64, copy=True)
        q50 = grp["q50"].to_numpy(dtype=np.float64, copy=True)
        ctx_std = grp["ctx_std_96"].to_numpy(dtype=np.float64, copy=True)
        h = int(horizon)

        for alpha in ALPHAS:
            if abs(alpha - 0.20) < 1e-9:
                q_lo = grp["q10"].to_numpy(dtype=np.float64, copy=True)
                q_hi = grp["q90"].to_numpy(dtype=np.float64, copy=True)
            else:
                q_lo = grp["q05"].to_numpy(dtype=np.float64, copy=True)
                q_hi = grp["q95"].to_numpy(dtype=np.float64, copy=True)

            for method in METHODS:
                lo, hi, qt = run_controller(
                    method=method,
                    y_true=y_true,
                    q_lo=q_lo,
                    q_hi=q_hi,
                    q50=q50,
                    ctx_std_96=ctx_std,
                    alpha=alpha,
                    delay=h,
                    warmup=WARMUP,
                )
                m = evaluate_intervals(y_true, lo, hi, qt, alpha=alpha, warmup=WARMUP, roll_win=200)
                rows.append({
                    "series": series_name,
                    "domain": domain,
                    "backbone": backbone,
                    "horizon": h,
                    "alpha": alpha,
                    "method": method,
                    **m,
                })
    return rows


def main():
    t0 = time.perf_counter()
    pq_files = sorted(
        str(p) for p in CACHE_DIR.glob("*.parquet") if p.name != "series_clean.parquet"
    )
    assert len(pq_files) == 10, f"Expected 10 series parquet files, found {len(pq_files)}"

    all_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for batch in ex.map(process_series_file, pq_files):
            all_rows.extend(batch)

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT_DIR / "all_120_trajectories.csv", index=False)

    overall = (
        res_df.groupby("method", sort=False)[["cov_err", "lce_200", "worst200_under", "norm_winkler", "norm_width", "q_tv"]]
        .mean()
        .reindex(METHODS)
    )
    overall.to_csv(OUT_DIR / "summary_overall.csv")

    by_bb_alpha = (
        res_df.groupby(["backbone", "alpha", "method"], sort=False)[["cov", "cov_err", "lce_200", "worst200_under", "norm_winkler", "norm_width", "q_tv"]]
        .mean()
    )
    by_bb_alpha.to_csv(OUT_DIR / "summary_by_backbone_alpha.csv")

    by_h = (
        res_df.groupby(["horizon", "method"], sort=False)[["cov_err", "lce_200", "worst200_under", "norm_winkler", "q_tv"]]
        .mean()
    )
    by_h.to_csv(OUT_DIR / "summary_by_horizon.csv")

    key_cols = ["series", "backbone", "horizon", "alpha"]
    piv_w = res_df.pivot(index=key_cols, columns="method", values="norm_winkler")
    piv_lce = res_df.pivot(index=key_cols, columns="method", values="lce_200")
    piv_ce = res_df.pivot(index=key_cols, columns="method", values="cov_err")
    piv_wu = res_df.pivot(index=key_cols, columns="method", values="worst200_under")

    sig_lines = []
    for base in [m for m in METHODS if m != "RADC-PID"]:
        _, p_w = paired_wilcoxon(piv_w["RADC-PID"].to_numpy(), piv_w[base].to_numpy())
        _, p_lce = paired_wilcoxon(piv_lce["RADC-PID"].to_numpy(), piv_lce[base].to_numpy())
        _, p_ce = paired_wilcoxon(piv_ce["RADC-PID"].to_numpy(), piv_ce[base].to_numpy())
        _, p_wu = paired_wilcoxon(piv_wu["RADC-PID"].to_numpy(), piv_wu[base].to_numpy())
        win_w = float((piv_w["RADC-PID"] < piv_w[base]).mean() * 100.0)
        win_lce = float((piv_lce["RADC-PID"] < piv_lce[base]).mean() * 100.0)
        sig_lines.append(
            f"  vs {base:17s} | Winkler win={win_w:5.1f}% (p={p_w:.2e}) | LCE win={win_lce:5.1f}% (p={p_lce:.2e}) | CovErr p={p_ce:.2e} | WorstUnder p={p_wu:.2e}"
        )

    elapsed = time.perf_counter() - t0
    h_show = ["Rolling-CQR", "NexCP", "Delayed-ACI", "Conformal-PID", "RADC-PID", "Ablation-NoDC"]
    bb_show = ["Raw", "Split-CQR", "Rolling-CQR", "NexCP", "Delayed-ACI", "Conformal-PID", "RADC-PID"]
    lines = [
        f"=== PAPER 4 FULL LOCAL BENCHMARK v3 (120 TRAJECTORIES x 12 METHODS) | {elapsed:.2f}s ===",
        "",
        "--- 1. OVERALL MEAN ACROSS ALL 120 TRAJECTORIES (6 DOMAINS x 2 BACKBONES x 3 HORIZONS x 2 ALPHAS) ---",
        overall.round(4).to_string(),
        "",
        "--- 2. DELAY SCALING BY HORIZON (H=12, 24, 48) ---",
        by_h.loc[pd.IndexSlice[:, h_show], :].round(4).to_string(),
        "",
        "--- 3. BREAKDOWN BY BACKBONE & ALPHA (NATIVE 80% vs TAIL 90% DECILE-CLAMPING) ---",
        by_bb_alpha.loc[pd.IndexSlice[:, :, bb_show], :].round(4).to_string(),
        "",
        "--- 4. PAIRED WILCOXON SIGNED-RANK TESTS (RADC-PID vs BASELINES/ABLATIONS, N=120) ---",
        *sig_lines,
    ]
    report = "\n".join(lines)
    (OUT_DIR / "report.txt").write_text(report, encoding="utf-8")
    print(report)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=report.encode("utf-8"), check=True,
    )
    print("\n>>> BENCHMARK v3 REPORT COPIED TO CLIPBOARD — Press Ctrl+V <<<")


if __name__ == "__main__":
    main()
