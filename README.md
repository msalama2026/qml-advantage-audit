# Benchmarking Simulated Quantum Kernels and Auditing Evidence Claims in Quantum Machine Learning

This repository accompanies the manuscript **"Benchmarking Simulated Quantum Kernels and Auditing Evidence Claims in Quantum Machine Learning"** by Amira Abdelwahab and Mohamed Salama.

It provides the benchmark script (`run_benchmark.py`), Python dependencies (`requirements.txt`), the eight binary classification dataset files (`datasets/`), summary benchmark output (`benchmark_summary_results.csv`), structured experiment configuration (`configs/benchmark_config.json`), dataset documentation (`datasets/README_DATA.md`), manuscript-reported summary tables (`results_summary/`), and the source-traceable evidence-audit records (`audit/`).

> **Provenance & Scope Note:**
> - Benchmark experiments reported in the manuscript were executed using exact CPU-statevector simulation (plus finite-shot and depolarizing noise sensitivity simulations on two synthetic tasks), **not** on a physical quantum processing unit (QPU).
> - The CSV files under `results_summary/` and `audit/` transcribe the tables reported in the manuscript (`Tables 1, 3, 5, 6, 7, and 8`) for convenient machine-readable inspection.
> - Raw per-split prediction matrices, full run logs, figure-generation notebooks, and an item-by-item REFORMS checklist are **not** bundled in this supplementary metadata pack; run `run_benchmark.py` locally to reproduce benchmark executions.

## Authors

1. **Amira Abdelwahab** (Corresponding Author: `a.ahmed@kfu.edu.sa`)  
   Department of Information Systems, College of Computer Science and Information Technology, King Faisal University, P.O. Box 400, Al-Ahsa 31982, Saudi Arabia.
2. **Mohamed Salama**  
   Department of Management Information Systems, Higher Institute for Specific Studies, Future Academy, Heliopolis, Cairo P.O. Box 11757, Egypt.

## Repository Structure

```text
.
├── LICENSE                                  # MIT License
├── README.md                                # Repository overview (this file)
├── README_Complete.md                       # Original package notes (from author archive)
├── CITATION.cff                             # Citation metadata (add Zenodo DOI after release)
├── .gitignore                               # Python / IDE ignore rules
├── requirements.txt                         # Python package dependencies
├── run_benchmark.py                         # Benchmark execution script
├── benchmark_summary_results.csv            # Original benchmark summary CSV
├── configs/
│   └── benchmark_config.json                # Experimental design parameters from Methods
├── datasets/
│   ├── README_DATA.md                       # Dataset characteristics (Table 2) & provenance
│   ├── breast_cancer.csv
│   ├── circles_synthetic.csv
│   ├── digits_0_1.csv
│   ├── digits_4_9.csv
│   ├── imbalanced_tabular_synthetic.csv
│   ├── iris_1_2.csv
│   ├── moons_synthetic.csv
│   └── wine_0_1.csv
├── audit/
│   ├── claim_evidence_framework_rubric.csv  # 8-dimension framework (Table 1) & 0-3 scale
│   ├── claim_types_table3.csv               # Three quantum-advantage claim tiers (Table 3)
│   └── bowles_et_al_audit_record.csv        # Worked audit of Bowles et al. (Table 8)
└── results_summary/
    ├── README_RESULTS.md                    # Notes on transcribed manuscript summary tables
    ├── table5_balanced_accuracy.csv         # Held-out balanced accuracy (Table 5)
    ├── table6_macro_metrics.csv             # Macro-averaged metrics (Table 6)
    └── table7_accuracy_f1.csv               # Accuracy & F1 by dataset (Table 7)
```

## Quick Start

Install dependencies and run the benchmark script:

```bash
pip install -r requirements.txt
python run_benchmark.py
```

For exact script options and environment notes, inspect `run_benchmark.py` and `README_Complete.md`.

## Summary of Manuscript Results

### Macro-Averaged Held-Out Metrics Across 8 Datasets (5 Outer Splits Each)

| Metric | Classical ML | Simulated QML | QML − Classical (pp) |
|---|---:|---:|---:|
| Accuracy | 0.9428 | 0.9317 | -1.11 |
| Balanced accuracy | 0.9358 | 0.9250 | -1.08 |
| F1-score | 0.9252 | 0.9143 | -1.09 |

Dataset-level balanced accuracy difference (QML − classical): `-1.08` percentage points (dataset-bootstrap 95% CI: `-2.71` to `+0.39` pp; exact two-sided Wilcoxon `p = 0.3125`, exploratory).

### Worked Evidence Audit (Bowles et al., arXiv:2403.07059v2, 14 March 2024)

- **Applicable dimensions:** 7 of 8 (`Hardware validation` marked `N/A` because no hardware-advantage claim is made).
- **Descriptive score:** `15 / 21` (single-assessor audit).
- **Provisional classification:** `Category B` (substantial evidence subject to natural-data realism, baseline breadth, independent replication, and external rubric validation limits).

See `audit/bowles_et_al_audit_record.csv` for criterion-level scores, primary-source locations, and justifications.

## Funding

This work was supported by the Deanship of Scientific Research, Vice Presidency for Graduate Studies and Scientific Research, King Faisal University, Saudi Arabia (**Grant No. 266565**).

## License

This project is released under the **MIT License**. See the [`LICENSE`](LICENSE) file for details.
