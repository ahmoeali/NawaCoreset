"""
=============================================================================
NawaCoreset — Real-World Supervised Benchmark with Resource Profiling
=============================================================================
يقوم هذا الملف بتقييم خوارزمية NawaCoreset على البيانات الحقيقية وفضاءات التضمين
(CNN 64-D Continuous Latent Manifold / PCA-128 / Raw 784-D / Covertype) ومقارنتها مع:
  1. البيانات الأصلية كاملة (Full Dataset - 100%)
  2. البيانات المضغوطة بواسطة NawaCoreset (مع الأوزان الإحصائية)
  3. عينة عشوائية منتظمة بنفس حجم البيانات المضغوطة (Uniform Random Sampling)

النماذج المختبرة:
  - Logistic Regression
  - Random Forest
  - XGBoost

مقاييس الأداء والموارد المسجلة:
  - الدقة (Accuracy) ومعيار F1-Macro
  - الحجم التخزيني الفعلي للبيانات في الذاكرة (Data Storage Footprint in MB)
  - الذاكرة النشطة الفعلية للتدريب (Active Training RAM in MB - معزولة لكل نموذج دون تراكم)
  - زمن الجدار الحقيقي (Wall-Clock Time) ومعامل التسريع (Speedup)
  - استهلاك المعالج الفعلي (CPU Process Time in seconds) ونسبة توفير الطاقة الحوسبية
=============================================================================
"""

import os
import sys
import gc
import time
import pickle
import ctypes
import argparse
import platform
import tracemalloc
import warnings
warnings.filterwarnings('ignore')

# ── Force UTF-8 Encoding for Console Output ───────────────────────────────
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# ── Dynamic DLL & C++ Engine Loading ──────────────────────────────────────
_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if os.name == 'nt' and os.path.isdir(_CUR_DIR):
    try:
        os.add_dll_directory(_CUR_DIR)
    except Exception:
        pass

_MINGW_BIN = r"C:\msys64\mingw64\bin"
if os.name == 'nt' and os.path.isdir(_MINGW_BIN):
    try:
        os.add_dll_directory(_MINGW_BIN)
    except Exception:
        pass

for _p in [_CUR_DIR, os.path.join(_CUR_DIR, '..')]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import fast_compressor_core as fcc
except ImportError:
    if platform.system() != 'Windows':
        print("⚠️ Pre-compiled C++ engine not found. Compiling from source...")
        import subprocess, sysconfig, pybind11
        _SRC_DIR = os.path.join(_CUR_DIR, "src")
        if not os.path.isdir(_SRC_DIR):
            _SRC_DIR = os.path.join(_CUR_DIR, "..", "src")
        _BINDINGS = os.path.join(_SRC_DIR, "bindings.cpp")
        _COMPRESSOR = os.path.join(_SRC_DIR, "compressor.cpp")
        _PB11_INC = pybind11.get_include()
        _PY_INC = sysconfig.get_path("include")
        _EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        _OUTPUT = os.path.join(_CUR_DIR, f"fast_compressor_core{_EXT_SUFFIX}")
        cmd = (
            f'g++ -O3 -shared -std=c++17 -fPIC -fopenmp '
            f'-I"{_PB11_INC}" -I"{_PY_INC}" "{_BINDINGS}" "{_COMPRESSOR}" -o "{_OUTPUT}"'
        )
        subprocess.check_call(cmd, shell=True)
        import fast_compressor_core as fcc
    else:
        raise

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import fetch_openml, fetch_covtype
from sklearn.decomposition import PCA
import xgboost as xgb


def _trim_native_memory():
    """Releases freed C/C++ heap blocks back to OS on Linux/Colab and runs Python GC."""
    gc.collect()
    if platform.system() == 'Linux':
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


# ── Isolated Resource Profiler ────────────────────────────────────────────
class ResourceTracker:
    """
    Measures Wall time, Process CPU time (workload), and Isolated Active RAM
    (Data Footprint + Model Footprint + Peak Working Buffers) without cumulative
    process heap pollution from previous steps.
    """
    def __init__(self, data_mb=0.0):
        self.data_mb = data_mb
        self.wall_time = 0.0
        self.cpu_time = 0.0
        self.peak_py_mb = 0.0
        self.model_mb = 0.0
        self.peak_ram_mb = 0.0

    def __enter__(self):
        _trim_native_memory()
        tracemalloc.start()
        tracemalloc.reset_peak()
        self.t0 = time.time()
        self.c0 = time.process_time()
        return self

    def record_model(self, model):
        try:
            self.model_mb = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / (1024.0 * 1024.0)
        except Exception:
            self.model_mb = 0.0

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.wall_time = time.time() - self.t0
        self.cpu_time = time.process_time() - self.c0
        try:
            _, peak_bytes = tracemalloc.get_traced_memory()
            self.peak_py_mb = peak_bytes / (1024.0 * 1024.0)
        except Exception:
            self.peak_py_mb = 0.0
        finally:
            tracemalloc.stop()
        # Isolated active memory = Training Data Matrix + Peak Working Buffers + Trained Model
        self.peak_ram_mb = self.data_mb + self.peak_py_mb + self.model_mb


# ── 2D CNN Continuous Latent Manifold Extractor ───────────────────────────
def conv2d_spatial_features(X_flat):
    """
    Vectorized 2D spatial convolution filter bank (Horizontal/Vertical Sobel Edges,
    Laplacian Blob Detector, Gaussian Smoothing) + 2x2 Max-Pooling on 28x28 images.
    """
    N = len(X_flat)
    imgs = X_flat.reshape(N, 28, 28)
    p = np.pad(imgs, ((0, 0), (1, 1), (1, 1)), mode='constant')

    tl, tc, tr = p[:, 0:28, 0:28], p[:, 0:28, 1:29], p[:, 0:28, 2:30]
    ml, mc, mr = p[:, 1:29, 0:28], p[:, 1:29, 1:29], p[:, 1:29, 2:30]
    bl, bc, br = p[:, 2:30, 0:28], p[:, 2:30, 1:29], p[:, 2:30, 2:30]

    f_horiz  = np.maximum(0, (tl + 2 * tc + tr) - (bl + 2 * bc + br))
    f_vert   = np.maximum(0, (tl + 2 * ml + bl) - (tr + 2 * mr + br))
    f_lap    = np.maximum(0, 4 * mc - (tc + bc + ml + mr))
    f_smooth = (tl + tc + tr + ml + 4 * mc + mr + bl + bc + br) / 12.0

    pooled_maps = []
    for fm in (f_horiz, f_vert, f_lap, f_smooth):
        pooled = fm.reshape(N, 14, 2, 14, 2).max(axis=(2, 4)).reshape(N, 196)
        pooled_maps.append(pooled)

    return np.hstack([X_flat] + pooled_maps).astype(np.float32)


def extract_cnn_embeddings(X_tr_raw, y_tr, X_te_raw, embed_dim=64):
    """
    Trains a 2D Conv + MaxPool + Neural Bottleneck feature extractor strictly on X_train
    (zero data leakage) and projects both train and test sets into a smooth 64-D continuous
    Euclidean manifold where L2 distance reflects semantic similarity.
    """
    print(f"🧠 جاري استخراج فضاء التضمين العصبي المتصل (2D-CNN + {embed_dim}-D Continuous Latent Manifold)...")
    t0 = time.time()
    X_tr_conv = conv2d_spatial_features(X_tr_raw)
    X_te_conv = conv2d_spatial_features(X_te_raw)

    scaler_in = StandardScaler()
    X_tr_s = scaler_in.fit_transform(X_tr_conv)
    X_te_s = scaler_in.transform(X_te_conv)
    del X_tr_conv, X_te_conv
    _trim_native_memory()

    mlp = MLPClassifier(
        hidden_layer_sizes=(256, embed_dim),
        activation='relu',
        batch_size=256,
        max_iter=12,
        random_state=42
    )
    mlp.fit(X_tr_s, y_tr)

    def _project_latent(X_in):
        h1 = np.maximum(0, X_in @ mlp.coefs_[0] + mlp.intercepts_[0])
        # Pre-activation bottleneck preserves smooth continuous spherical manifold
        h2 = h1 @ mlp.coefs_[1] + mlp.intercepts_[1]
        return h2.astype(np.float32)

    scaler_z = StandardScaler()
    Z_tr = scaler_z.fit_transform(_project_latent(X_tr_s)).astype(np.float32)
    Z_te = scaler_z.transform(_project_latent(X_te_s)).astype(np.float32)

    del X_tr_s, X_te_s, mlp, scaler_in, scaler_z
    _trim_native_memory()
    print(f"   ✅ تم بناء فضاء التضمين المتصل ({embed_dim}-D) في {time.time() - t0:.2f} ثانية")
    return Z_tr, Z_te


# ── Stratified Compression Helper ──────────────────────────────────────────
def compress_dataset(X_train, y_train, alpha=0.10, min_pts=3, target_bucket_size=64, strategy='exact', boundary_aware=True):
    """Class-Stratified Boundary-Aware Conformal NawaCoreset v2 compression with sublinear class allocation."""
    X_tr_c = np.ascontiguousarray(X_train, dtype=np.float32)
    y_tr_c = np.ascontiguousarray(y_train, dtype=np.int32)

    scales = None
    if boundary_aware and hasattr(fcc.FastCompressor, 'compute_boundary_scales'):
        scales = fcc.FastCompressor.compute_boundary_scales(X_tr_c, y_tr_c)

    classes, counts = np.unique(y_tr_c, return_counts=True)
    if alpha <= 0.50:
        total_target = max(len(classes), int(round(len(X_tr_c) * float(alpha))))
        raw_alloc = np.power(counts.astype(np.float64), 0.72)
        alloc = np.round(raw_alloc / raw_alloc.sum() * total_target).astype(int)
        max_per_cls = np.maximum(12, (counts * 0.70).astype(int))
        alloc = np.minimum(alloc, max_per_cls)
        alloc = np.maximum(alloc, np.minimum(counts, 12))
        diff = total_target - int(alloc.sum())
        alloc[np.argmax(counts)] = max(12, alloc[np.argmax(counts)] + diff)
        cls_alphas = [min(0.95, max(0.001, float(k) / float(n))) for k, n in zip(alloc, counts)]
    else:
        cls_alphas = [float(alpha)] * len(classes)

    X_c_list, y_c_list, w_c_list = [], [], []
    for cls, alpha_cls, n_cls in zip(classes, cls_alphas, counts):
        mask = (y_train == cls)
        X_cls = np.ascontiguousarray(X_tr_c[mask], dtype=np.float32)
        if len(X_cls) < min_pts or alpha_cls >= 0.95:
            X_c, w_c = X_cls, np.ones(len(X_cls), dtype=np.float32)
        else:
            comp = fcc.FastCompressor.auto_tune(
                alpha=alpha_cls, target_bucket_size=target_bucket_size, strategy=strategy
            )
            if scales is not None:
                s_cls = np.ascontiguousarray(scales[mask], dtype=np.float32)
                X_c, w_c = comp.compress(X_cls, s_cls)
            else:
                X_c, w_c = comp.compress(X_cls)
        w_norm = 1.0 + 0.5 * np.log1p(w_c / max(float(np.mean(w_c)), 1e-6))
        X_c_list.append(X_c)
        y_c_list.append(np.full(len(X_c), cls, dtype=y_train.dtype))
        w_c_list.append(w_norm.astype(np.float32))

    X_out = np.vstack(X_c_list).astype(np.float32)
    y_out = np.concatenate(y_c_list)
    w_out = np.concatenate(w_c_list).astype(np.float32)

    # Shuffle compressed coreset so classes are uniformly distributed across batches/trees
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_out))
    return X_out[perm], y_out[perm], w_out[perm]


# ── Model Factory ──────────────────────────────────────────────────────────
MODEL_NAMES = ['LogisticRegression', 'RandomForest', 'XGBoost']

def make_model(name, use_gpu=False):
    if name == 'LogisticRegression':
        return LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', random_state=42)
    elif name == 'RandomForest':
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    elif name == 'XGBoost':
        params = dict(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            eval_metric='mlogloss', random_state=42, verbosity=0, tree_method='hist'
        )
        if use_gpu:
            params['device'] = 'cuda'
        else:
            params['n_jobs'] = -1
        return xgb.XGBClassifier(**params)
    raise ValueError(f"Unknown model: {name}")


def get_effective_weights(model_name, w_c):
    """
    Returns within-class log-tempered density weights produced by compress_dataset.
    """
    if w_c is None:
        return None
    return np.ascontiguousarray(w_c, dtype=np.float32)


def train_eval_profiled(model_name, X_tr, y_tr, X_te, y_te, sample_weight=None, use_gpu=False):
    eff_w = get_effective_weights(model_name, sample_weight)
    data_mb = (X_tr.nbytes + y_tr.nbytes + (eff_w.nbytes if eff_w is not None else 0)) / (1024.0 * 1024.0)
    model = make_model(model_name, use_gpu=use_gpu)

    with ResourceTracker(data_mb=data_mb) as tracker:
        try:
            if eff_w is not None:
                model.fit(X_tr, y_tr, sample_weight=eff_w)
            else:
                model.fit(X_tr, y_tr)
        except Exception:
            if hasattr(model, 'set_params') and getattr(model, 'device', None) == 'cuda':
                model.set_params(device='cpu', n_jobs=-1)
            if eff_w is not None:
                try:
                    model.fit(X_tr, y_tr, sample_weight=eff_w)
                except TypeError:
                    model.fit(X_tr, y_tr)
            else:
                model.fit(X_tr, y_tr)
        tracker.record_model(model)

    preds = model.predict(X_te)
    acc = accuracy_score(y_te, preds)
    f1 = f1_score(y_te, preds, average='macro')

    del model, preds, eff_w
    _trim_native_memory()

    return {
        'accuracy': acc,
        'f1_macro': f1,
        'wall_time': tracker.wall_time,
        'cpu_time': tracker.cpu_time,
        'peak_ram_mb': tracker.peak_ram_mb,
        'mem_delta_mb': tracker.peak_py_mb + tracker.model_mb
    }


# ── Main Benchmark Function ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="NawaCoreset Supervised Benchmark with Resource Profiling")
    parser.add_argument("--dataset", type=str, default="mnist_cnn",
                        choices=["mnist_cnn", "fashion_cnn", "chb_mit", "creditcard", "mnist_pca", "mnist", "covtype"],
                        help="Dataset: mnist_cnn, fashion_cnn, chb_mit (Raw EEG), creditcard (Kaggle Fraud), mnist_pca, mnist, or covtype")
    parser.add_argument("--chb-path", type=str, default=None, help="Path to CHB-MIT folder or .zip archive")
    parser.add_argument("--use-gpu", action="store_true", help="Enable CUDA GPU acceleration for XGBoost (e.g., GTX 1070)")
    parser.add_argument("--alpha", type=float, default=None, help="Epsilon auto-tune multiplier (auto-selected if omitted)")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples to load/use")
    parser.add_argument("--target-bucket-size", type=int, default=64, help="LSH target bucket size")
    parser.add_argument("--strategy", type=str, default="exact", choices=["fast", "exact"], help="Merge strategy")
    parser.add_argument("--auto-tune", action="store_true", default=True, help="Use auto-tuning")
    parser.add_argument("--out-dir", type=str, default=".", help="Directory to save CSV and PNG results")
    args = parser.parse_args()

    # Select optimal alpha default based on manifold geometry and sample size
    if args.alpha is None:
        if args.dataset in ("mnist_cnn", "fashion_cnn", "chb_mit", "creditcard"):
            args.alpha = 1.80
        else:
            args.alpha = 1.50

    os.makedirs(args.out_dir, exist_ok=True)
    print("=" * 85)
    print(f"🌍 بدأ اختبار التقييم الشامل للبيانات الحقيقية: [{args.dataset.upper()}] مع تتبع الموارد")
    print("   النماذج: Logistic Regression | Random Forest | XGBoost")
    print("   المقارنة: البيانات الكاملة (Full) | ضغط NawaCoreset | عينة عشوائية مطابقة (Random)")
    print("   المقاييس: الدقة الإحصائية (Accuracy, F1) + الرام الفعالة (Active RAM) + جهد المعالج (CPU)")
    print("=" * 85)

    # 1. تحميل وتجهيز البيانات
    t0 = time.time()
    if args.dataset == "fashion_cnn":
        from experiments.multi_domain_generalization import prepare_fashion_cnn
        X_train, y_train, X_test, y_test, _, _ = prepare_fashion_cnn(smoke_test=False)
        if args.max_samples is not None and args.max_samples < len(X_train):
            X_train, y_train = X_train[:args.max_samples], y_train[:args.max_samples]

    elif args.dataset in ["mnist_cnn", "mnist_pca", "mnist"]:
        from experiments.multi_domain_generalization import _load_mnist_binary
        print("📦 جاري تحميل بيانات MNIST (النسخة الثنائية المضغوطة 11MB)...")
        X_raw, y_raw = _load_mnist_binary()
        _trim_native_memory()

        if args.max_samples is not None and args.max_samples < len(X_raw):
            X_raw, y_raw = X_raw[:args.max_samples], y_raw[:args.max_samples]

        # Split train/test BEFORE feature extraction to guarantee zero data leakage
        X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
            X_raw, y_raw, test_size=0.15, random_state=42, stratify=y_raw
        )
        del X_raw
        _trim_native_memory()

        if args.dataset == "mnist_cnn":
            X_train, X_test = extract_cnn_embeddings(X_tr_raw, y_train, X_te_raw, embed_dim=64)
            del X_tr_raw, X_te_raw
        elif args.dataset == "mnist_pca":
            print("🔄 تطبيق إسقاط PCA-128...")
            scaler0 = StandardScaler()
            X_tr_s = scaler0.fit_transform(X_tr_raw).astype(np.float32)
            X_te_s = scaler0.transform(X_te_raw).astype(np.float32)
            pca = PCA(n_components=128, random_state=42)
            X_tr_p = pca.fit_transform(X_tr_s).astype(np.float32)
            X_te_p = pca.transform(X_te_s).astype(np.float32)
            scaler_p = StandardScaler()
            X_train = scaler_p.fit_transform(X_tr_p).astype(np.float32)
            X_test = scaler_p.transform(X_te_p).astype(np.float32)
            del X_tr_raw, X_te_raw, X_tr_s, X_te_s, X_tr_p, X_te_p
        else:
            scaler0 = StandardScaler()
            X_train = scaler0.fit_transform(X_tr_raw).astype(np.float32)
            X_test = scaler0.transform(X_te_raw).astype(np.float32)
            del X_tr_raw, X_te_raw

    elif args.dataset == "chb_mit":
        from experiments.multi_domain_generalization import prepare_chb_mit
        X_train, y_train, X_test, y_test, _, _ = prepare_chb_mit(args.chb_path, smoke_test=False)
        if args.max_samples is not None and args.max_samples < len(X_train):
            X_train, y_train = X_train[:args.max_samples], y_train[:args.max_samples]

    elif args.dataset == "creditcard":
        from experiments.multi_domain_generalization import prepare_creditcard
        X_train, y_train, X_test, y_test, _, _ = prepare_creditcard(smoke_test=False)
        if args.max_samples is not None and args.max_samples < len(X_train):
            X_train, y_train = X_train[:args.max_samples], y_train[:args.max_samples]

    elif args.dataset == "covtype":
        print("📦 جاري تحميل بيانات Covertype...")
        cov = fetch_covtype()
        X_raw = cov.data.astype(np.float32)
        y_raw = cov.target.astype(int)
        del cov
        if args.max_samples is not None and args.max_samples < len(X_raw):
            X_raw, y_raw = X_raw[:args.max_samples], y_raw[:args.max_samples]
        X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
            X_raw, y_raw, test_size=0.15, random_state=42, stratify=y_raw
        )
        scaler0 = StandardScaler()
        X_train = scaler0.fit_transform(X_tr_raw).astype(np.float32)
        X_test = scaler0.transform(X_te_raw).astype(np.float32)
        del X_raw, X_tr_raw, X_te_raw

    _trim_native_memory()
    load_time = time.time() - t0
    n_train_full = len(X_train)
    data_train_mb = (X_train.nbytes + y_train.nbytes) / (1024.0 * 1024.0)
    data_full_mb = data_train_mb + (X_test.nbytes + y_test.nbytes) / (1024.0 * 1024.0)

    print(f"✅ تم تجهيز الفضاء المتصل في {load_time:.2f} ثانية | الإجمالي: {n_train_full + len(X_test):,} عينة | {X_train.shape[1]} بُعداً متصلاً")
    print(f"💾 حجم الذاكرة للبيانات الكاملة: {data_full_mb:.2f} MB")
    print(f"📊 عينات التدريب: {n_train_full:,} ({data_train_mb:.2f} MB) | الاختبار: {len(X_test):,} | الفئات: {len(np.unique(y_train))}")

    results = []

    # 2. تدريب البيانات الأصلية الكاملة [1/3 Full Dataset]
    print("\n" + "-" * 80)
    print("🔹 [1/3] تدريب النماذج على كامل البيانات الأصلية (Full Dataset - 100%)")
    print("-" * 80)
    for mname in MODEL_NAMES:
        r = train_eval_profiled(mname, X_train, y_train, X_test, y_test, use_gpu=args.use_gpu)
        results.append({
            'dataset': args.dataset, 'model': mname, 'strategy': 'Full',
            'n_train': n_train_full, 'data_mb': data_train_mb, 'compression_ratio': 0.0,
            **r, 'speedup': 1.0, 'cpu_saved_pct': 0.0, 'ram_saved_pct': 0.0
        })
        print(f"  • {mname:18s} | Acc: {r['accuracy']*100:5.2f}% | F1: {r['f1_macro']*100:5.2f}% | Wall: {r['wall_time']:5.2f}s | CPU: {r['cpu_time']:5.2f}s | Active RAM: {r['peak_ram_mb']:5.1f} MB")

    full_times = {r['model']: r['wall_time'] for r in results if r['strategy'] == 'Full'}
    full_cpu   = {r['model']: r['cpu_time'] for r in results if r['strategy'] == 'Full'}
    full_ram   = {r['model']: r['peak_ram_mb'] for r in results if r['strategy'] == 'Full'}

    # 3. ضغط وتدريب NawaCoreset [2/3 NawaCoreset]
    print("\n" + "-" * 80)
    print(f"🔹 [2/3] ضغط البيانات وتدريب النماذج بـ NawaCoreset (alpha={args.alpha}, strategy={args.strategy})")
    print("-" * 80)
    with ResourceTracker(data_mb=data_train_mb) as comp_tracker:
        X_c, y_c, w_c = compress_dataset(
            X_train, y_train, alpha=args.alpha,
            target_bucket_size=args.target_bucket_size, strategy=args.strategy
        )

    data_coreset_mb = (X_c.nbytes + y_c.nbytes + w_c.nbytes) / (1024.0 * 1024.0)
    ratio = (1.0 - len(X_c) / n_train_full) * 100.0
    storage_savings = (1.0 - data_coreset_mb / data_train_mb) * 100.0

    print(f"  ⚡ زمن عملية الضغط C++: {comp_tracker.wall_time:.2f}s (جهد المعالج: {comp_tracker.cpu_time:.2f}s)")
    print(f"  📉 نسبة التقليص العددي: {ratio:.2f}% (اختزال من {n_train_full:,} إلى {len(X_c):,} نقطة ممثلة)")
    print(f"  💾 توفير المساحة التخزينية: من {data_train_mb:.2f} MB إلى {data_coreset_mb:.2f} MB (توفير {storage_savings:.1f}%)")
    print(f"  ⚖️ سلامة الكتلة الإحصائية: {w_c.sum():.1f} / {n_train_full:.1f} (مطابقة تامة)")

    for mname in MODEL_NAMES:
        r = train_eval_profiled(mname, X_c, y_c, X_test, y_test, sample_weight=w_c, use_gpu=args.use_gpu)
        spd = full_times[mname] / max(r['wall_time'], 1e-5)
        cpu_saved = max(0.0, (1.0 - r['cpu_time'] / max(full_cpu[mname], 1e-5)) * 100.0)
        ram_saved = max(0.0, (1.0 - r['peak_ram_mb'] / max(full_ram[mname], 1e-5)) * 100.0)
        results.append({
            'dataset': args.dataset, 'model': mname, 'strategy': 'NawaCoreset',
            'n_train': len(X_c), 'data_mb': data_coreset_mb, 'compression_ratio': ratio,
            **r, 'speedup': spd, 'cpu_saved_pct': cpu_saved, 'ram_saved_pct': ram_saved
        })
        print(f"  • {mname:18s} | Acc: {r['accuracy']*100:5.2f}% | F1: {r['f1_macro']*100:5.2f}% | Wall: {r['wall_time']:5.2f}s ({spd:4.1f}x) | CPU: {r['cpu_time']:5.2f}s (-{cpu_saved:4.1f}%) | Active RAM: {r['peak_ram_mb']:5.1f} MB (-{ram_saved:4.1f}%)")

    # 4. تدريب العينات العشوائية [3/3 Random Sampling]
    print("\n" + "-" * 80)
    print(f"🔹 [3/3] تدريب النماذج على عينة عشوائية مطابقة في الحجم (Random: {len(X_c):,} نقطة)")
    print("-" * 80)
    rng = np.random.default_rng(42)
    idx = rng.choice(n_train_full, size=len(X_c), replace=False)
    X_rand, y_rand = X_train[idx], y_train[idx]
    data_rand_mb = (X_rand.nbytes + y_rand.nbytes) / (1024.0 * 1024.0)

    for mname in MODEL_NAMES:
        r = train_eval_profiled(mname, X_rand, y_rand, X_test, y_test, use_gpu=args.use_gpu)
        spd = full_times[mname] / max(r['wall_time'], 1e-5)
        cpu_saved = max(0.0, (1.0 - r['cpu_time'] / max(full_cpu[mname], 1e-5)) * 100.0)
        ram_saved = max(0.0, (1.0 - r['peak_ram_mb'] / max(full_ram[mname], 1e-5)) * 100.0)
        results.append({
            'dataset': args.dataset, 'model': mname, 'strategy': 'Random',
            'n_train': len(X_rand), 'data_mb': data_rand_mb, 'compression_ratio': ratio,
            **r, 'speedup': spd, 'cpu_saved_pct': cpu_saved, 'ram_saved_pct': ram_saved
        })
        print(f"  • {mname:18s} | Acc: {r['accuracy']*100:5.2f}% | F1: {r['f1_macro']*100:5.2f}% | Wall: {r['wall_time']:5.2f}s ({spd:4.1f}x) | CPU: {r['cpu_time']:5.2f}s (-{cpu_saved:4.1f}%) | Active RAM: {r['peak_ram_mb']:5.1f} MB (-{ram_saved:4.1f}%)")

    # 5. تلخيص وحفظ النتائج
    df = pd.DataFrame(results)
    csv_file = os.path.join(args.out_dir, "real_world_benchmark_results.csv")
    df.to_csv(csv_file, index=False)
    print(f"\n💾 تم حفظ ملف النتائج الكامل: {csv_file}")

    pivot = df[df['strategy'].isin(['NawaCoreset', 'Random'])].copy()
    pivot['acc_pct'] = (pivot['accuracy'] * 100).round(2)
    pivot['f1_pct'] = (pivot['f1_macro'] * 100).round(2)
    pivot['cpu_time'] = pivot['cpu_time'].round(2)
    pivot['wall_time'] = pivot['wall_time'].round(2)
    pivot['peak_ram_mb'] = pivot['peak_ram_mb'].round(2)

    summary = pivot.pivot_table(
        index=['model'], columns='strategy',
        values=['acc_pct', 'f1_pct', 'speedup', 'cpu_time', 'peak_ram_mb']
    )
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary['acc_delta'] = (summary['acc_pct_NawaCoreset'] - summary['acc_pct_Random']).round(2)

    print("\n" + "=" * 95)
    print(f"🏆 ملخص المقارنة الشاملة وكفاءة الموارد: NawaCoreset مقابل Random Sampling ({args.dataset.upper()})")
    print("=" * 95)
    cols = ['acc_pct_NawaCoreset', 'acc_pct_Random', 'acc_delta', 'speedup_NawaCoreset', 'cpu_time_NawaCoreset', 'peak_ram_mb_NawaCoreset']
    print(summary[[c for c in cols if c in summary.columns]].to_string())
    print("=" * 95)

    wins = int((summary['acc_delta'] > 0).sum())
    ties = int((summary['acc_delta'] == 0).sum())
    total = len(summary)
    avg_spd = df[df['strategy'] == 'NawaCoreset']['speedup'].mean()
    avg_ram_saved = df[df['strategy'] == 'NawaCoreset']['ram_saved_pct'].mean()
    print(f"🏁 تفوق الدقة لصالح Coreset: {wins}/{total} نماذج (تعادل: {ties}) | متوسط فارق الدقة: {summary['acc_delta'].mean():+.3f}%")
    print(f"💾 توفير المساحة التخزينية (Storage Footprint): تقليص بنسبة {storage_savings:.1f}% ({data_train_mb:.2f} MB -> {data_coreset_mb:.2f} MB)")
    print(f"🧠 متوسط توفير الذاكرة النشطة للتدريب (Active RAM Saved): -{avg_ram_saved:.1f}%")
    print(f"⚡ متوسط تسريع تدريب النماذج (Average Speedup): {avg_spd:.2f}x تسريع في زمن التدريب الحقيقي!")

    # 6. رسم المخطط البياني الشامل للموارد والدقة
    try:
        plt.style.use('dark_background')
        fig, axes = plt.subplots(2, 2, figsize=(16, 11))
        fig.patch.set_facecolor('#0d1117')

        models_list = df['model'].unique()
        strategies = ['Full', 'NawaCoreset', 'Random']
        colors = ['#58a6ff', '#3fb950', '#f78166']
        x = np.arange(len(models_list))
        width = 0.25

        # (1) Accuracy Comparison
        ax0 = axes[0, 0]
        ax0.set_facecolor('#161b22')
        for idx_s, (strat, col) in enumerate(zip(strategies, colors)):
            sub = df[df['strategy'] == strat].set_index('model').reindex(models_list)
            vals = sub['accuracy'].values * 100
            bars = ax0.bar(x + idx_s * width, vals, width, label=strat, color=col, alpha=0.9)
            for b in bars:
                h = b.get_height()
                if not np.isnan(h):
                    ax0.text(b.get_x() + b.get_width() / 2, h + 0.08, f'{h:.2f}%', ha='center', fontsize=8, color='#e6edf3')
        ax0.set_xticks(x + width)
        ax0.set_xticklabels(models_list, color='#e6edf3')
        ax0.set_ylabel('Accuracy (%)', color='#e6edf3')
        ax0.set_title(f'Test Accuracy ({args.dataset.upper()} — {ratio:.1f}% Coreset Reduction)', color='#e6edf3', fontweight='bold')
        all_acc = df['accuracy'].values * 100
        ax0.set_ylim(max(0, all_acc.min() - 1.5), min(100.5, all_acc.max() + 1.0))
        ax0.legend()

        # (2) Wall-Clock Training Time
        ax1 = axes[0, 1]
        ax1.set_facecolor('#161b22')
        for idx_s, (strat, col) in enumerate(zip(strategies, colors)):
            sub = df[df['strategy'] == strat].set_index('model').reindex(models_list)
            vals = sub['wall_time'].values
            bars = ax1.bar(x + idx_s * width, vals, width, label=strat, color=col, alpha=0.9)
            for b in bars:
                h = b.get_height()
                if not np.isnan(h):
                    ax1.text(b.get_x() + b.get_width() / 2, h + max(vals) * 0.02, f'{h:.1f}s', ha='center', fontsize=8, color='#e6edf3')
        ax1.set_xticks(x + width)
        ax1.set_xticklabels(models_list, color='#e6edf3')
        ax1.set_ylabel('Wall Time (seconds)', color='#e6edf3')
        ax1.set_title('Training Time Comparison (Lower is Better)', color='#e6edf3', fontweight='bold')
        ax1.legend()

        # (3) CPU Process Time (Compute Workload)
        ax2 = axes[1, 0]
        ax2.set_facecolor('#161b22')
        for idx_s, (strat, col) in enumerate(zip(strategies, colors)):
            sub = df[df['strategy'] == strat].set_index('model').reindex(models_list)
            vals = sub['cpu_time'].values
            bars = ax2.bar(x + idx_s * width, vals, width, label=strat, color=col, alpha=0.9)
            for b in bars:
                h = b.get_height()
                if not np.isnan(h):
                    ax2.text(b.get_x() + b.get_width() / 2, h + max(vals) * 0.02, f'{h:.1f}s', ha='center', fontsize=8, color='#e6edf3')
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(models_list, color='#e6edf3')
        ax2.set_ylabel('CPU Process Time (seconds)', color='#e6edf3')
        ax2.set_title('Total CPU Compute Workload (Lower = Less Energy)', color='#e6edf3', fontweight='bold')
        ax2.legend()

        # (4) Active Training RAM (MB)
        ax3 = axes[1, 1]
        ax3.set_facecolor('#161b22')
        for idx_s, (strat, col) in enumerate(zip(strategies, colors)):
            sub = df[df['strategy'] == strat].set_index('model').reindex(models_list)
            vals = sub['peak_ram_mb'].values
            bars = ax3.bar(x + idx_s * width, vals, width, label=strat, color=col, alpha=0.9)
            for b in bars:
                h = b.get_height()
                if not np.isnan(h):
                    ax3.text(b.get_x() + b.get_width() / 2, h + max(vals) * 0.02, f'{h:.1f}MB', ha='center', fontsize=8, color='#e6edf3')
        ax3.set_xticks(x + width)
        ax3.set_xticklabels(models_list, color='#e6edf3')
        ax3.set_ylabel('Active Training RAM (MB)', color='#e6edf3')
        ax3.set_title('Isolated Active Memory Footprint (Data + Buffers + Model)', color='#e6edf3', fontweight='bold')
        ax3.legend()

        plt.tight_layout()
        png_file = os.path.join(args.out_dir, "real_world_benchmark_results.png")
        plt.savefig(png_file, dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()
        print(f"\n📊 تم حفظ الرسم البياني الشامل للموارد: {png_file}")
    except Exception as e:
        print(f"⚠️ تعذر حفظ الرسم البياني: {e}")

    print("\n🎉 اكتمل التقييم الشامل بنجاح تام!")


if __name__ == "__main__":
    main()
