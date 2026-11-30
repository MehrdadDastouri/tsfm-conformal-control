# RADC-PID: Regime-Aware Delay-Compensated Conformal Risk Control for Time-Series Foundation Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24699770.svg)](https://doi.org/10.5281/zenodo.24699770)

Official research codebase for the working paper:
> **Regime-Aware Delay-Compensated Conformal Risk Control for Time-Series Foundation Models Under Non-Stationary Distribution Shifts**  
> Mehrdad Dastouri (2026) | ORCID: [0009-0003-7959-770X](https://orcid.org/0009-0003-7959-770X) | Archive DOI: [10.5281/zenodo.24699770](https://doi.org/10.5281/zenodo.24699770)

*(Full working paper manuscript is pending formal preprint indexing and is available upon academic request.)*

## Overview
Implements **RADC-PID**, a strictly causal, model-agnostic online conformal risk controller for multi-horizon probabilistic forecasting (`H in {12, 24, 48}`) with pretrained Time-Series Foundation Models (`amazon/chronos-bolt-base`) and supervised deep quantile Transformers (`Quantile PatchTST` with RevIN) across **6 non-financial operational domains** (10 real-world series; 120 trajectories; 264,000 post-warmup intervals).

### Locked Empirical Highlights (Benchmark v3)
- **Theorem 1 (Dual Bias):** Linear KDE delay compensation incurs `+2.13%` overcoverage bias; plug-in ECDF differencing incurs `-1.83%` undercoverage bias.
- **Theorem 2 (Linear Telescoping):** Constant-gain telescoping drives signed bias to **`-0.02%`** (`CovErr = 0.0041`) with an exact `O(H/T)` distribution-free bound and improves Winkler over `Ablation-NoDC` on **100.0%** of trajectories (`p = 1.97e-21`).
- **6/6 Domain Leadership & H=48 Scaling:** Lowest `LCE-200 = 0.0367` across all 6 domains; cuts normalized Winkler by **22.1%** overall (`2.7621` vs `3.5479`) and **36.2%** at `H=48` (`3.2290` vs `5.0616`) versus Conformal PID.
- **Zero-Leakage Verification:** All 12 controllers pass bit-exact future-perturbation causality tests (`pytest`: 24/24 passed).

## Quick Reproduction
```bash
PYTHONPATH=src .venv/bin/pytest -q tests/test_conformal_causality.py
PYTHONPATH=src .venv/bin/python experiments/run_benchmark.py
PYTHONPATH=src .venv/bin/python experiments/generate_figures_and_tables.py
```

## Citation & License
Released under the MIT License (`LICENSE`). Please cite using the metadata in `CITATION.cff` or GitHub's **Cite this repository** button.
