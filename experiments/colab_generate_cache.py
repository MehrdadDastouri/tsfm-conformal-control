import io, json, math, os, subprocess, sys, tarfile, time
from pathlib import Path

# Install required packages cleanly on Colab VM
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "chronos-forecasting", "transformers", "huggingface_hub", "datasets", "pyarrow", "requests", "pandas"
])

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset
from chronos import BaseChronosPipeline

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/p4_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TAR_PATH = Path("/content/p4_forecasts_cache.tar.gz")

SEQ_LEN = 10_000
CONTEXT_LEN = 512
H_MAX = 48
HORIZONS = [12, 24, 48]
N_EVAL = 2_500
CHRONOS_BATCH = 64
CHRONOS_QS = [0.1, 0.2, 0.5, 0.8, 0.9]
PATCHTST_QS = [0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95]


def clean_tail(arr, length=SEQ_LEN):
    s = pd.Series(np.asarray(arr, dtype=np.float64))
    nan_before = int(s.isna().sum())
    if nan_before > 0:
        s = s.interpolate(method="linear", limit_direction="both")
    vals = s.to_numpy(dtype=np.float32)
    assert len(vals) >= length, f"Series too short: {len(vals)} < {length}"
    tail = vals[-length:].copy()
    assert np.isfinite(tail).all(), "Non-finite values remain after interpolation"
    return tail, nan_before


def load_six_domain_suite():
    suite = {}
    meta = {}

    # 1-2. ETT benchmarks (Energy / Power Transformer)
    for name, domain in [("ETTh1", "energy_hourly"), ("ETTm1", "energy_15min")]:
        url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        assert "OT" in df.columns, f"Missing OT column in {name}"
        vals, nb = clean_tail(df["OT"].to_numpy())
        suite[name] = vals
        meta[name] = {"domain": domain, "source": f"ETDataset/{name}", "raw_len": len(df), "raw_nans": nb}

    # 3. ERCOT (Regional Power Grid Load, Texas) - 2 distinct zones
    ds_ercot = load_dataset("autogluon/chronos_datasets", "ercot", split="train")
    for idx in [0, 1]:
        sid = str(ds_ercot[idx]["id"])
        vals, nb = clean_tail(ds_ercot[idx]["target"])
        key = f"ERCOT_{idx}_{sid}"
        suite[key] = vals
        meta[key] = {"domain": "grid_load_hourly", "source": f"chronos_datasets/ercot[{idx}]", "raw_len": len(ds_ercot[idx]["target"]), "raw_nans": nb}

    # 4. Electricity Hourly (Utility Multi-client) - 2 high-CV non-trivial series from first 60
    ds_elec = load_dataset("autogluon/chronos_datasets", "monash_electricity_hourly", split="train")
    scored = []
    for idx in range(min(60, len(ds_elec))):
        arr = np.asarray(ds_elec[idx]["target"], dtype=np.float64)[-SEQ_LEN:]
        mu, sd = float(np.mean(arr)), float(np.std(arr))
        if sd > 1.0 and abs(mu) > 1.0 and np.isfinite(arr).all():
            scored.append((sd / abs(mu), idx))
    scored.sort(reverse=True)
    for rank, (_, idx) in enumerate(scored[:2]):
        vals, nb = clean_tail(ds_elec[idx]["target"])
        key = f"Electricity_{rank}_id{ds_elec[idx]['id']}"
        suite[key] = vals
        meta[key] = {"domain": "utility_hourly", "source": f"chronos_datasets/monash_electricity_hourly[{idx}]", "raw_len": len(ds_elec[idx]["target"]), "raw_nans": nb}

    # 5. Pedestrian Counts (Urban Mobility / Traffic) - 2 longest sensors (zero NaNs)
    ds_ped = load_dataset("autogluon/chronos_datasets", "monash_pedestrian_counts", split="train")
    ped_cand = []
    for idx in range(len(ds_ped)):
        arr = np.asarray(ds_ped[idx]["target"], dtype=np.float64)
        if len(arr) >= 50_000 and int(np.isnan(arr).sum()) == 0:
            ped_cand.append((len(arr), float(np.std(arr[-SEQ_LEN:])), idx))
    ped_cand.sort(reverse=True)
    for rank, (_, _, idx) in enumerate(ped_cand[:2]):
        vals, nb = clean_tail(ds_ped[idx]["target"])
        key = f"Pedestrian_{rank}_id{ds_ped[idx]['id']}"
        suite[key] = vals
        meta[key] = {"domain": "urban_mobility_hourly", "source": f"chronos_datasets/monash_pedestrian_counts[{idx}]", "raw_len": len(ds_ped[idx]["target"]), "raw_nans": nb}

    # 6. Air Quality (KDD Cup 2018 Environmental) - 2 cleanest stations (<2% NaN, highest std)
    ds_kdd = load_dataset("autogluon/chronos_datasets", "monash_kdd_cup_2018", split="train")
    kdd_cand = []
    for idx in range(len(ds_kdd)):
        arr = np.asarray(ds_kdd[idx]["target"], dtype=np.float64)
        if len(arr) >= SEQ_LEN:
            tail_raw = arr[-SEQ_LEN:]
            nan_ratio = float(np.isnan(tail_raw).mean())
            if nan_ratio < 0.02:
                sd = float(np.nanstd(tail_raw))
                if sd > 5.0:
                    kdd_cand.append((nan_ratio, -sd, idx))
    kdd_cand.sort()
    for rank, (_, _, idx) in enumerate(kdd_cand[:2]):
        vals, nb = clean_tail(ds_kdd[idx]["target"])
        meas = str(ds_kdd[idx].get("measurement", "aq"))
        key = f"AirQuality_{rank}_{meas}_idx{idx}"
        suite[key] = vals
        meta[key] = {"domain": "air_quality_hourly", "source": f"chronos_datasets/monash_kdd_cup_2018[{idx}]", "raw_len": len(ds_kdd[idx]["target"]), "raw_nans": nb}

    return suite, meta


class QuantilePatchTST(nn.Module):
    """Lightweight RevIN + Patch Transformer predicting multi-horizon quantiles."""
    def __init__(self, context_len=512, h_max=48, n_quantiles=7, patch_len=16, stride=8, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.h_max = h_max
        self.n_quantiles = n_quantiles
        self.n_patches = (context_len - patch_len) // stride + 1
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(self.n_patches * d_model, h_max * n_quantiles)

    def forward(self, x):
        # RevIN normalization per window
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True).clamp(min=1e-5)
        xn = (x - mu) / sd
        patches = xn.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, P, patch_len)
        h = self.patch_proj(patches) + self.pos_emb
        h = self.encoder(h)
        out = self.head(h.reshape(x.size(0), -1)).view(x.size(0), self.h_max, self.n_quantiles)
        return out * sd.unsqueeze(-1) + mu.unsqueeze(-1)


def pinball_loss(preds, targets, qs_tensor):
    # preds: (B, H, Q), targets: (B, H)
    diff = targets.unsqueeze(-1) - preds
    loss = torch.maximum(qs_tensor * diff, (qs_tensor - 1.0) * diff)
    return loss.mean()


def run_patchtst_for_series(series, eval_start):
    # Strictly causal training split: indices [0, eval_start)
    train_arr = series[:eval_start]
    max_t_train = len(train_arr) - H_MAX
    # Build training windows (stride=2 for speed & lower autocorrelation)
    t_idx = np.arange(CONTEXT_LEN, max_t_train, 2)
    X_tr = np.stack([train_arr[t - CONTEXT_LEN : t] for t in t_idx])
    Y_tr = np.stack([train_arr[t : t + H_MAX] for t in t_idx])

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
    dl = DataLoader(ds, batch_size=128, shuffle=True, drop_last=False)

    torch.manual_seed(SEED)
    model = QuantilePatchTST(context_len=CONTEXT_LEN, h_max=H_MAX, n_quantiles=len(PATCHTST_QS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 15
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    qs_t = torch.tensor(PATCHTST_QS, dtype=torch.float32, device=DEVICE).view(1, 1, -1)

    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = pinball_loss(pred, yb, qs_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    # Batched eval on exact contiguous origins [eval_start, eval_start + N_EVAL)
    model.eval()
    eval_origins = np.arange(eval_start, eval_start + N_EVAL)
    X_ev = np.stack([series[t - CONTEXT_LEN : t] for t in eval_origins])
    preds_all = []
    with torch.no_grad():
        for i in range(0, len(X_ev), 128):
            xb = torch.from_numpy(X_ev[i : i + 128]).to(DEVICE)
            p = model(xb)
            p_sorted, _ = torch.sort(p, dim=-1)  # enforce quantile monotonicity
            preds_all.append(p_sorted.cpu().numpy())
    return np.concatenate(preds_all, axis=0)  # (N_EVAL, H_MAX, 7)


def run_chronos_for_series(pipe, series, eval_start):
    eval_origins = np.arange(eval_start, eval_start + N_EVAL)
    X_ev = np.stack([series[t - CONTEXT_LEN : t] for t in eval_origins])
    q_all, m_all = [], []
    for i in range(0, len(X_ev), CHRONOS_BATCH):
        xb = torch.from_numpy(X_ev[i : i + CHRONOS_BATCH])
        q, mean = pipe.predict_quantiles(xb, prediction_length=H_MAX, quantile_levels=CHRONOS_QS)
        q_all.append(q.cpu().numpy())
        m_all.append(mean.cpu().numpy())
    return np.concatenate(q_all, axis=0), np.concatenate(m_all, axis=0)


def build_long_df(series_name, domain, backbone, series, eval_start, q_arr, m_arr=None):
    rows = []
    eval_origins = np.arange(eval_start, eval_start + N_EVAL)
    ctx_last = np.array([series[t - 1] for t in eval_origins], dtype=np.float32)
    ctx_std = np.array([np.std(series[t - 96 : t]) for t in eval_origins], dtype=np.float32)

    for h in HORIZONS:
        h_idx = h - 1
        y_true = np.array([series[t + h_idx] for t in eval_origins], dtype=np.float32)
        if backbone == "chronos_bolt_base":
            # q_arr cols correspond to [0.1, 0.2, 0.5, 0.8, 0.9]; native clamping maps 0.05->0.1, 0.95->0.9
            q10, q20, q50, q80, q90 = [q_arr[:, h_idx, k] for k in range(5)]
            q05, q95 = q10.copy(), q90.copy()
            pmean = m_arr[:, h_idx]
        else:
            q05, q10, q20, q50, q80, q90, q95 = [q_arr[:, h_idx, k] for k in range(7)]
            pmean = q50.copy()
        df_h = pd.DataFrame({
            "series": series_name,
            "domain": domain,
            "backbone": backbone,
            "origin_step": np.arange(N_EVAL, dtype=np.int32),
            "abs_t": eval_origins.astype(np.int32),
            "horizon": np.int32(h),
            "y_true": y_true,
            "ctx_last": ctx_last,
            "ctx_std_96": ctx_std,
            "pred_mean": pmean.astype(np.float32),
            "q05": q05.astype(np.float32),
            "q10": q10.astype(np.float32),
            "q20": q20.astype(np.float32),
            "q50": q50.astype(np.float32),
            "q80": q80.astype(np.float32),
            "q90": q90.astype(np.float32),
            "q95": q95.astype(np.float32),
        })
        rows.append(df_h)
    return pd.concat(rows, ignore_index=True)


def main():
    t_total = time.perf_counter()
    print(f"=== PAPER 4 DUAL-BACKBONE CACHE GENERATOR | DEVICE={DEVICE} ===")
    suite, meta = load_six_domain_suite()
    print(f"Loaded {len(suite)} non-financial series across 6 domains:")
    for k, m in meta.items():
        print(f"  - {k:28s} | domain={m['domain']:22s} | raw_len={m['raw_len']:7d} | raw_nans={m['raw_nans']}")

    # Save cleaned 10,000-step series for local causal regime/drift detectors
    pd.DataFrame({k: v for k, v in suite.items()}).to_parquet(OUT_DIR / "series_clean.parquet", index=False)

    print("\nLoading amazon/chronos-bolt-base...")
    t_load = time.perf_counter()
    pipe = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-base",
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )
    print(f"Loaded ChronosBoltPipeline in {time.perf_counter() - t_load:.2f}s | chronos_config={getattr(pipe.model.config, 'chronos_config', 'N/A')}")

    eval_start = SEQ_LEN - H_MAX - N_EVAL  # 7452
    summary_rows = []
    all_dfs = []

    for s_name, series in suite.items():
        dom = meta[s_name]["domain"]
        t0 = time.perf_counter()
        q_cb, m_cb = run_chronos_for_series(pipe, series, eval_start)
        t_cb = time.perf_counter() - t0
        df_cb = build_long_df(s_name, dom, "chronos_bolt_base", series, eval_start, q_cb, m_cb)

        t1 = time.perf_counter()
        q_pt = run_patchtst_for_series(series, eval_start)
        t_pt = time.perf_counter() - t1
        df_pt = build_long_df(s_name, dom, "quantile_patchtst", series, eval_start, q_pt)

        # Save per-series parquet (crash-safe)
        df_pair = pd.concat([df_cb, df_pt], ignore_index=True)
        df_pair.to_parquet(OUT_DIR / f"{s_name}.parquet", index=False)
        all_dfs.append(df_pair)

        # Quick zero-shot/raw coverage sanity stats at H=24
        for bb, d in [("chronos_bolt_base", df_cb), ("quantile_patchtst", df_pt)]:
            d24 = d[d["horizon"] == 24]
            cov80 = float(((d24["y_true"] >= d24["q10"]) & (d24["y_true"] <= d24["q90"])).mean())
            cov90 = float(((d24["y_true"] >= d24["q05"]) & (d24["y_true"] <= d24["q95"])).mean())
            mae = float(np.abs(d24["y_true"] - d24["q50"]).mean())
            summary_rows.append({"series": s_name, "domain": dom, "backbone": bb, "cov80_H24": round(cov80, 4), "cov90_H24": round(cov90, 4), "mae_H24": round(mae, 4)})
        print(f"[OK] {s_name:28s} | Chronos={t_cb:5.1f}s | PatchTST={t_pt:4.1f}s | H24 raw cov80: CB={summary_rows[-2]['cov80_H24']:.3f}, PT={summary_rows[-1]['cov80_H24']:.3f} | raw cov90: CB={summary_rows[-2]['cov90_H24']:.3f}, PT={summary_rows[-1]['cov90_H24']:.3f}")

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(DEVICE),
        "torch_version": torch.__version__,
        "seq_len": SEQ_LEN,
        "context_len": CONTEXT_LEN,
        "eval_start": eval_start,
        "n_eval": N_EVAL,
        "horizons": HORIZONS,
        "total_seconds": round(time.perf_counter() - t_total, 2),
        "series_meta": meta,
        "h24_raw_sanity": summary_rows,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with tarfile.open(TAR_PATH, "w:gz") as tar:
        tar.add(OUT_DIR, arcname="p4_cache")

    print(f"\n=== DONE in {manifest['total_seconds']:.1f}s | Archive: {TAR_PATH} ({TAR_PATH.stat().st_size / 1e6:.2f} MB) ===")


if __name__ == "__main__":
    main()
