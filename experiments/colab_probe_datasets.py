import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "pyarrow"])
import numpy as np
from datasets import load_dataset

CANDIDATES = [
    "ercot",
    "monash_electricity_hourly",
    "monash_pedestrian_counts",
    "monash_kdd_cup_2018",
    "electricity_15min",
]
print("=== MULTI-DOMAIN NON-FINANCIAL DATASET SCHEMA PROBE ===")
for cfg in CANDIDATES:
    try:
        ds = load_dataset("autogluon/chronos_datasets", cfg, split="train")
        cols = ds.column_names
        n_series = len(ds)
        lengths = [len(ds[i]["target"]) for i in range(min(n_series, 50))]
        sample0 = np.asarray(ds[0]["target"], dtype=float)
        nans = int(np.isnan(sample0).sum())
        print(f"  {cfg}: series={n_series} | cols={cols} | len_min/med/max(first50)={min(lengths)}/{int(np.median(lengths))}/{max(lengths)} | s0_nans={nans}")
    except Exception as e:
        print(f"  {cfg}: FAILED ({type(e).__name__}: {e})")
