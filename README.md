<div align="center">

# 🌟 NawaCoreset (v2.1)

### Conformal Outlier-Robust Boundary-Aware Coreset Construction

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://en.cppreference.com/w/cpp/17)
[![OpenMP](https://img.shields.io/badge/Parallelism-OpenMP%20%2B%20SIMD-orange)](https://www.openmp.org/)
[![PyBind11](https://img.shields.io/badge/Bindings-PyBind11-green)](https://github.com/pybind/pybind11)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn Compatible](https://img.shields.io/badge/API-scikit--learn%20Compatible-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-24%20Passing-brightgreen)](tests/)

**High-speed C++17 / OpenMP coreset engine with a unified `scikit-learn`-compatible Python API and SHA-256 verified `.nawa` archives.**

[Overview](#-overview) · [Key Features](#-key-features) · [Architecture](#-architecture--algorithmic-pipeline) · [Installation](#-installation--build) · [Quickstart](#-quickstart-python-api) · [CLI](#-command-line-interface) · [Benchmarks](#-benchmarks--tests) · [Citation](#-citation)

</div>

---

<details>
<summary>🇸🇦 <b>نبذة بالعربية / Arabic Overview</b> (اضغط للتوسيع)</summary>

**NawaCoreset v2.1** (مستوحى من الكلمة العربية *"نواة"* — Coreset) هو محرك متوازٍ بلغة **C++17 / OpenMP** مع واجهة Python متوافقة مع `scikit-learn` (`nawacoreset`) لاختزال مجموعات البيانات الضخمة عالية الأبعاد وغير المتوازنة بنسبة ضغط **90%–99%**. تحمي الخوارزمية حدود القرار (`Decision Boundaries`) والفئات النادرة عبر التحجيم المطابق (`Conformal Boundary Scaling`)، المراسي الثابتة (`Fixed Anchors`)، التغطية المقاومة للشواذ (`95% Core`)، وتهذيب الأوزان التكيفي (`adaptive_log`)، مع دعم أرشيفات `.nawa` المحمولة والموثقة ببصمة `SHA-256`.

</details>

---

## 🔍 Overview

Training machine learning models on large, high-dimensional, and heavily imbalanced datasets (such as continuous biomedical EEG recordings, financial fraud transactions, or deep CNN embeddings) introduces two bottlenecks: prohibitive compute/RAM cost and majority-class dominance that blurs rare decision boundaries.

**NawaCoreset v2.1** (from the Arabic word *"نواة"* / *Nawa*, meaning *core* or *kernel*) compresses hundreds of thousands of samples into a compact **weighted coreset** (retaining only **1%–10%** of the data) while preserving fine-grained decision boundaries and extreme minority sub-clusters. Across multi-domain benchmarks, models trained on NawaCoreset achieve **10×–112× training speedups**, **84%–89% lower active RAM**, and can match or even exceed 100% full-data minority recall (**Super-Efficiency**).

---

## ✨ Key Features

- **Conformal Boundary Protection:** Dynamically shrinks ball radii near cross-class boundaries ($s_{\min} = 0.10$) while merging redundant interior points with wider radii ($s_i = 1.0$).
- **Non-Convex Geometry Support:** Multi-landmark Farthest-Point Sampling (`num_landmarks=16`) accurately estimates nearest-enemy margins $m_i$ on rings, crescents, and curved manifolds.
- **Zero Centroid Drift:** Fixed-anchor density-ranked covering prevents moving-average snowball drift into dense class interiors.
- **Outlier-Robust 95% Core Calibration:** Binary searches for the smallest conformal radius $\varepsilon^*$ covering 95% of core mass while isolating extreme 5% noise from distorting cluster centers, bounded by a per-ball capacity cap $C_{\max}$.
- **Sublinear Minority Protection:** Water-filling class budget allocation ($K_c \propto N_c^{0.72}$) preserves rare classes under extreme compression ratios (e.g., 577:1 fraud imbalance).
- **Dual Output Modes:**
  - `centroid`: Weighted cluster prototypes in original feature scale, with optional Theorem 1 `label_safe_radius` guaranteeing zero 1-NN boundary crossing.
  - `medoid`: Exact original rows returned via `anchor_indices_` (ideal for text/LLM dataset pruning, image indices, or strict provenance).
- **Portable `.nawa` Archives:** Self-contained, SHA-256 checksum-verified binary archives (`float32` or `float16`) with seamless CSV/Parquet export via CLI or Python.

---

## 🧠 Architecture & Algorithmic Pipeline

```mermaid
flowchart LR
    A["Input Data (X, y)"] --> B["1. Water-Filling Budget<br/>K_c ∝ N_c^0.72"]
    B --> C["2. Multi-Landmark Margin<br/>m_i (Farthest-Point + SIMD)"]
    C --> D["3. Conformal Scaling<br/>s_i ∈ [s_min, 1.0]"]
    D --> E["4. Power-Iteration Blocking<br/>& Post-Block Merge (N > 7500)"]
    E --> F["5. Binary-Search Anchored Cover<br/>D_conf ≤ ε* · min(s_i, s_j) | 95% Core"]
    F --> G["6. Output Prototypes<br/>Centroid (Theorem 1) / Medoid"]
    G --> H["7. Adaptive Log Weights<br/>& Portable .nawa Archive"]
```

### Mathematical Pillars

| Stage | Formulation | Implementation |
| :--- | :--- | :--- |
| **1. Sublinear Class Allocation** | $K_c \propto N_c^{\gamma},\; \gamma = 0.72,\; \sum_c K_c = \text{round}(\alpha N)$ via exact water-filling | [`nawacoreset/allocation.py`](nawacoreset/allocation.py) |
| **2. Nearest-Enemy Margin** | $m_i = \min_{x_j : y_j \neq y_i} \|x_i - x_j\|_2$ over multi-landmark boundary references | [`src/compressor.cpp`](src/compressor.cpp) |
| **3. Conformal Boundary Scale** | $s_i = \text{clip}\!\left(\left(\frac{m_i}{\text{median}(m_c)}\right)^p,\; s_{\min},\; 1.0\right),\; s_{\min}=0.10,\; p=2.0$ | [`src/compressor.cpp`](src/compressor.cpp) |
| **4. Asymmetric Cover & 95% Core** | $D_{\text{conf}}(i,j) = \frac{\|x_i - x_j\|_2}{\min(s_i, s_j)} \le \varepsilon^*,\; |B_k| < \max\!\left(4, \lfloor 3 N_c / K_c \rfloor\right)$ | [`src/compressor.cpp`](src/compressor.cpp) |
| **5. Budget-Adaptive Weights** | $\tilde{w}_k = 1.0 + \gamma(r)\ln\!\left(1 + \frac{w_k}{\text{median}(w_c)}\right),\; \gamma(r) = \gamma_0 \min\!\left(1, \frac{r}{r_0}\right)$ | [`nawacoreset/weights.py`](nawacoreset/weights.py) |

---

## 📊 Multi-Domain Benchmark Highlights

Evaluated across continuous biomedical signals, extreme financial imbalance, and deep vision embeddings against `Stratified Random Sampling`, `K-Means`, and `100% Full Data`:

| Domain / Dataset | Scale & Imbalance | Compression | Key Outcome |
| :--- | :--- | :--- | :--- |
| **CHB-MIT Raw Scalp EEG** | `248,364` train windows × `28` features | **95% (`5%` kept)** | `XGBoost` achieved **26.19% Seizure Recall** (`49.09% Macro-F1`) vs. `25.20%` (`47.42%`) on 100% full data, cutting Active RAM by **84.2%** (`819.7 MB → 129.3 MB`) and CPU time by **93.4%**. |
| **Kaggle ULB Credit Card Fraud** | `227,845` train txns (`577:1` ratio) | **90%–98%** | At **90%**, `RandomForest` & `XGBoost` reached **87.76% Fraud Recall** (beating 100% full data: `82.65%` / `78.57%`). At **98%**, `RandomForest` ran **112.7× faster** with `82.65%` recall vs. `53.88%` for Random. |
| **Fashion-MNIST & MNIST (2D-CNN)** | `64-D` continuous embeddings | **98%–98.5%** | Outperformed `Stratified Random` by **+11.20% to +47.72% Rare-Pattern Recall** across tested models on intra-class rare sub-clusters; **36.1×–46.7×** speedup on `Fashion-MNIST`. |

---

## ⚙️ Installation & Build

```bash
git clone https://github.com/ahmoeali/NawaCoreset.git
cd NawaCoreset
pip install -r requirements.txt
python build_engine.py
```

- **Windows (Python 3.13, 64-bit):** A pre-compiled binary (`fast_compressor_core.cp313-win_amd64.pyd`) and MinGW OpenMP runtime DLLs (`libgomp-1.dll`, `libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`) are included and verified automatically by [`build_engine.py`](build_engine.py).
- **Linux / macOS / Other Python Versions:** [`build_engine.py`](build_engine.py) automatically compiles [`src/`](src/) with `g++ -O3 -std=c++17 -fopenmp` (or via [`CMakeLists.txt`](CMakeLists.txt)). Pass `--force` to force recompilation.

---

## 🚀 Quickstart (Python API)

### 1. Direct Coreset Compression (`NawaCoresetV2`)

```python
from sklearn.ensemble import RandomForestClassifier
from nawacoreset import NawaCoresetV2

selector = NawaCoresetV2(
    target_ratio=0.10,          # Retain 10% of data (90% compression)
    weight_mode="adaptive_log", # Budget-adaptive log-tempered weights
    output="centroid",          # "centroid" or "medoid"
    random_state=42,
)
X_core, y_core = selector.fit_resample(X_train, y_train)
w_core = selector.sample_weight_

clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
clf.fit(X_core, y_core, sample_weight=w_core)
```

### 2. Drop-In `scikit-learn` Pipeline Wrapper (`CoresetClassifier`)

```python
from sklearn.linear_model import LogisticRegression
from nawacoreset import CoresetClassifier, NawaCoresetV2

model = CoresetClassifier(
    coreset=NawaCoresetV2(target_ratio=0.10),
    estimator=LogisticRegression(max_iter=1000),
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

### 3. Medoid Selection & Portable `.nawa` Archives

```python
from nawacoreset import NawaCoresetV2, load

sel = NawaCoresetV2(target_ratio=0.10, output="medoid").fit(X_train, y_train)
selected_rows = sel.anchor_indices_  # Exact original row indices in X_train

sel.save("dataset_10pct.nawa", float_dtype="float32", include_anchor_indices=True)

# Load anywhere with SHA-256 integrity verification
ds = load("dataset_10pct.nawa", verify_checksums=True)
X_core, y_core, w_core = ds.X, ds.y, ds.weights()
```

---

## 🖥️ Command-Line Interface

`nawacoreset` provides a built-in CLI (`python -m nawacoreset`) for standalone compression without writing code:

```bash
# Compress CSV, Parquet, or NPZ into a SHA-256 verified .nawa archive
python -m nawacoreset compress data.csv --target label --ratio 0.10 -o data_10pct.nawa

# Inspect archive metadata, compression stats, and provenance
python -m nawacoreset info data_10pct.nawa

# Cryptographically verify SHA-256 digests
python -m nawacoreset verify data_10pct.nawa

# Export coreset with `sample_weight` column to CSV or Parquet
python -m nawacoreset export data_10pct.nawa --format csv -o data_10pct.csv
```

---

## 🧪 Benchmarks & Tests

### Unit & Property Test Suite (24 Tests)

```bash
python -m pytest tests/ -v
```

### Resumable Multi-Domain Benchmark Runner

```bash
# Fast smoke verification
python -m benchmarks.run_suite --config benchmarks/configs/smoke.yaml

# Development validation splits
python -m benchmarks.run_suite --config benchmarks/configs/dev.yaml

# Full protocol benchmark (with CUDA GPU acceleration for XGBoost)
python -m benchmarks.run_suite --config benchmarks/configs/protocol_final.yaml --use-gpu
```

### Active RAM & CPU Resource Profiling

```bash
python real_world_benchmark.py --dataset chb_mit --alpha 0.10 --out-dir results/chb_mit_profile
python real_world_benchmark.py --dataset creditcard --alpha 0.10 --out-dir results/creditcard_profile
python real_world_benchmark.py --dataset fashion_cnn --alpha 0.10 --out-dir results/fashion_profile
```

---

## 📂 Repository Structure

```text
NawaCoreset/
├── src/
│   ├── compressor.hpp               # C++ data structures (CompressedPoint, CompressOptions) & FastCompressor
│   ├── compressor.cpp               # OpenMP + SIMD implementation (multi-landmark margins, D_conf, binary search)
│   └── bindings.cpp                 # PyBind11 NumPy zero-copy bindings with GIL release
├── nawacoreset/
│   ├── __init__.py                  # Unified package exports
│   ├── core.py                      # NawaCoresetV2 & CoresetClassifier (scikit-learn compatible)
│   ├── allocation.py                # Water-filling sublinear class budget allocator
│   ├── weights.py                   # Weight transforms (adaptive_log, log, raw, none)
│   ├── diagnostics.py               # Intrinsic coreset metrics (flip rate, coverage, MMD, loss error)
│   ├── io.py                        # .nawa archive format (SHA-256 verified) + CSV/Parquet export
│   ├── cli.py                       # CLI entry point (python -m nawacoreset)
│   └── _engine.py                   # C++ extension loader & Windows DLL path setup
├── tests/                           # Pytest suite (engine, API, I/O, properties, statistical analysis)
├── benchmarks/                      # Resumable experiment suite (E1–E8 & ablation) + YAML configs
├── analysis/                        # Statistical tests (Holm, Cliff's delta, Friedman/Nemenyi), tables & figures
├── experiments/                     # Domain loaders & multi-domain benchmark helpers
├── build_engine.py                  # Cross-platform C++ extension compiler & ABI verifier
├── CMakeLists.txt                   # CMake build configuration
├── real_world_benchmark.py          # Active RAM & CPU profiler
└── requirements.txt                 # Python dependencies
```

---

## 📖 Citation

If you use **NawaCoreset** in your research or projects, please cite:

```bibtex
@software{nawacoreset2026,
  title  = {NawaCoreset: Conformal Outlier-Robust Boundary-Aware Coreset Engine},
  author = {ahmoeali},
  year   = {2026},
  url    = {https://github.com/ahmoeali/NawaCoreset}
}
```
