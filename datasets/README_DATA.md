# Benchmark Datasets Documentation

This directory stores the eight binary classification CSV files used in **"Benchmarking Simulated Quantum Kernels and Auditing Evidence Claims in Quantum Machine Learning"**.

## Summary Characteristics (Manuscript Table 2)

| File | Task | Source Type | Samples (`n`) | Input Features | Positive Class |
|---|---|---|---:|---:|---:|
| `breast_cancer.csv` | Breast cancer | Measured | 240 | 30 | 62.9% |
| `wine_0_1.csv` | Wine 0 vs 1 | Measured | 130 | 13 | 54.6% |
| `iris_1_2.csv` | Iris 1 vs 2 | Measured | 100 | 4 | 50.0% |
| `digits_0_1.csv` | Digits 0 vs 1 | Measured | 240 | 64 | 50.4% |
| `digits_4_9.csv` | Digits 4 vs 9 | Measured | 240 | 64 | 50.0% |
| `moons_synthetic.csv` | Moons | Synthetic | 240 | 2 | 50.0% |
| `circles_synthetic.csv` | Circles | Synthetic | 240 | 2 | 50.0% |
| `imbalanced_tabular_synthetic.csv` | Imbalanced tabular | Synthetic | 240 | 12 | 31.7% |

## Provenance & Sampling Notes

- **Measured tasks (5):** Derived from standard public benchmark datasets distributed with `scikit-learn`:
  - Breast Cancer Wisconsin (Diagnostic)
  - Wine (restricted to classes `0` vs `1`)
  - Iris (restricted to classes `1` vs `2`)
  - Digits (restricted to classes `0` vs `1`, and classes `4` vs `9`)
- **Synthetic tasks (3):** Programmatically generated via `scikit-learn` with fixed random seeds (`moons`, `circles`, and an imbalanced tabular binary classification task).
- **Subsampling:** Datasets exceeding `240` observations were stratified-subsampled to `n = 240` with a fixed seed to keep exact CPU-statevector simulation feasible.
- **Generator parameters & split protocol:** See `../run_benchmark.py` and `../configs/benchmark_config.json`.
- **Privacy / proprietary notice:** No patient-level identifiers or proprietary hardware data are contained in any dataset.
