import inspect, subprocess, sys, time

pkgs = ["chronos-forecasting", "transformers", "huggingface_hub", "datasets", "pyarrow", "requests"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

import requests, torch
import chronos
from chronos import BaseChronosPipeline
from datasets import get_dataset_config_names

print("=== 1. COLAB GPU & TORCH ===")
print("Python:", sys.version.split()[0], "| Torch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | CC: {props.major}.{props.minor}")

print("\n=== 2. CHRONOS-BOLT-BASE API & T4 SPEED PROBE ===")
print("chronos version:", getattr(chronos, "__version__", "installed"))
t0 = time.perf_counter()
pipe = BaseChronosPipeline.from_pretrained(
    "amazon/chronos-bolt-base",
    device_map="cuda" if torch.cuda.is_available() else "cpu",
    torch_dtype=torch.float32,
)
print(f"Loaded {type(pipe).__name__} in {time.perf_counter() - t0:.2f}s")
for fn in ["predict_quantiles", "predict"]:
    if hasattr(pipe, fn):
        print(f"  {fn} sig:", inspect.signature(getattr(pipe, fn)))

x = torch.randn(64, 512, dtype=torch.float32)
t1 = time.perf_counter()
q, mean = pipe.predict_quantiles(x, prediction_length=48, quantile_levels=[0.05, 0.1, 0.5, 0.9, 0.95])
print(f"Smoke (B=64, L=512, H=48): {time.perf_counter()-t1:.2f}s | q={tuple(q.shape)} | mean={tuple(mean.shape)}")

print("\n=== 3. NON-FINANCIAL BENCHMARKS PROBE ===")
for name in ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]:
    r = requests.get(f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv", timeout=20)
    print(f"  ETT {name}: status={r.status_code} | rows={r.text.count(chr(10))-1:,}")

try:
    cfgs = get_dataset_config_names("autogluon/chronos_datasets")
    matched = [c for c in cfgs if any(k in c.lower() for k in ["weather", "elec", "traffic", "solar", "ercot", "monash"])]
    print(f"  autogluon/chronos_datasets: total={len(cfgs)} | matched={matched[:20]}")
except Exception as e:
    print("  HF chronos_datasets note:", type(e).__name__, e)
