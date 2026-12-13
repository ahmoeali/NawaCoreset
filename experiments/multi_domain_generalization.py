"""
=============================================================================
NawaCoreset v2 — Multi-Domain Generalization Benchmark
=============================================================================
يثبت هذا السكربت تعميم خوارزمية NawaCoreset v2 (Conformal Boundary-Aware Coreset)
عبر 3 مجالات علمية حقيقية ومختلفة جذرياً:

1. المجال الطبي الحيوي (Biomedical Time-Series):
   - CHB-MIT Scalp EEG Database (إشارات دماغية خام متعددة القنوات لاكتشاف نوبات الصرع)
2. مجال الأمن السيبراني والمعاملات المالية (Financial Fraud Detection):
   - Kaggle / ULB Credit Card Fraud Detection (284,807 معاملة، عدم توازن شديد 577:1)
3. مجال الرؤية الحاسوبية والتعلم العميق (Computer Vision Deep Embeddings):
   - Fashion-MNIST 2D-CNN (70,000 صورة مضمنة في فضاء متصل 64-D)

يدعم السكربت:
  • استئناف التحميل التلقائي الذكي (HTTP 206 Byte-Range Resume) لمنع خطأ IncompleteRead نهائياً.
  • الحفظ التدريجي التلقائي للنتائج بعد كل مجموعة بيانات وميزانية ضغط.
  • تسريع البطاقة الرسومية (GPU / CUDA) لنموذج XGBoost عبر الخيار --use-gpu.
=============================================================================
"""

import os
import sys
import gzip
import time
import struct
import zipfile
import argparse
import warnings
import urllib.request
from http.client import IncompleteRead

warnings.filterwarnings('ignore')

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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_MINGW_BIN = r"C:\msys64\mingw64\bin"
if os.name == 'nt':
    for _d in (ROOT, _MINGW_BIN):
        if os.path.isdir(_d):
            try:
                os.add_dll_directory(_d)
            except Exception:
                pass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
import xgboost as xgb

from real_world_benchmark import (
    fcc,
    extract_cnn_embeddings,
    _trim_native_memory
)
from experiments.chb_raw_loader import load_chb_mit_raw


# ── Resumable HTTP 206 Downloader (Immune to IncompleteRead) ───────────────
def download_with_resume(url, dest_path, desc="ملف البيانات", max_retries=25):
    """
    يحمل الملف مع دعم استئناف التحميل (HTTP Range: bytes=offset-) بحيث إذا انقطع
    الاتصال (IncompleteRead / Timeout) يكمل من آخر بايت وصل إليه دون إعادة التحميل من الصفر.
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0:
        return dest_path

    part_path = dest_path + ".part"
    total_size = None

    for attempt in range(1, max_retries + 1):
        downloaded = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        if downloaded > 0:
            headers['Range'] = f'bytes={downloaded}-'

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = getattr(resp, 'status', 200)
                if status == 200 and downloaded > 0:
                    # الخادم لا يدعم Range، نبدأ من الصفر
                    downloaded = 0
                    mode = 'wb'
                else:
                    mode = 'ab' if downloaded > 0 else 'wb'

                if total_size is None:
                    cr = resp.headers.get('Content-Range')
                    cl = resp.headers.get('Content-Length')
                    if cr and '/' in cr:
                        try:
                            total_size = int(cr.split('/')[-1])
                        except ValueError:
                            pass
                    elif cl:
                        try:
                            total_size = downloaded + int(cl)
                        except ValueError:
                            pass

                last_print_pct = -10
                with open(part_path, mode) as f:
                    while True:
                        chunk = resp.read(512 * 1024)  # 512 KB chunks
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size and total_size > 0:
                            pct = int(downloaded * 100 // total_size)
                            if pct >= last_print_pct + 20:
                                last_print_pct = pct
                                print(f"   ⬇️ جاري تحميل {desc}: {pct}% ({downloaded / (1024*1024):.1f} / {total_size / (1024*1024):.1f} MB)")

            if total_size is None or downloaded >= total_size:
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                os.replace(part_path, dest_path)
                print(f"   ✅ اكتمل تحميل {desc} بنجاح ({downloaded / (1024*1024):.2f} MB)")
                return dest_path

        except (IncompleteRead, TimeoutError, ConnectionError, OSError, urllib.error.URLError) as e:
            cur_mb = (os.path.getsize(part_path) if os.path.isfile(part_path) else 0) / (1024 * 1024)
            print(f"   🔄 انقطاع مؤقت أثناء تحميل {desc} عند {cur_mb:.1f} MB (محاولة {attempt}/{max_retries}) — جاري الاستئناف التلقائي من نفس النقطة...")
            time.sleep(min(2 * attempt, 10))

    raise RuntimeError(f"تعذر استكمال تحميل {desc} من {url} بعد {max_retries} محاولة استئناف.")


# ── Model Factory ──────────────────────────────────────────────────────────
def make_domain_model(name, use_gpu=False, smoke_test=False):
    n_est = 15 if smoke_test else 100
    if name == 'LogisticRegression':
        return LogisticRegression(max_iter=300 if smoke_test else 1000, C=1.0, solver='lbfgs', random_state=42)
    elif name == 'RandomForest':
        return RandomForestClassifier(n_estimators=n_est, random_state=42, n_jobs=-1)
    elif name == 'XGBoost':
        params = dict(
            n_estimators=n_est, max_depth=5, learning_rate=0.1,
            eval_metric='mlogloss', random_state=42, verbosity=0, tree_method='hist'
        )
        if use_gpu:
            params['device'] = 'cuda'
        else:
            params['n_jobs'] = -1
        return xgb.XGBClassifier(**params)
    elif name == 'RBF-SVM':
        return SVC(C=2.0, kernel='rbf', random_state=42)
    elif name == 'k-NN':
        return KNeighborsClassifier(n_neighbors=3 if smoke_test else 5, n_jobs=-1)
    raise ValueError(f"Unknown model: {name}")


def fit_safe(model, X_tr, y_tr, sample_weight=None):
    try:
        if sample_weight is not None:
            model.fit(X_tr, y_tr, sample_weight=sample_weight)
        else:
            model.fit(X_tr, y_tr)
    except Exception:
        if hasattr(model, 'set_params') and getattr(model, 'device', None) == 'cuda':
            model.set_params(device='cpu', n_jobs=-1)
            if sample_weight is not None:
                model.fit(X_tr, y_tr, sample_weight=sample_weight)
            else:
                model.fit(X_tr, y_tr)
        else:
            model.fit(X_tr, y_tr)


# ── Conformal Boundary-Aware Coreset with Sublinear Class Allocation ──────
def compress_v2_stratified(X_tr, y_tr, keep_budget, scales=None, allocation_power=0.72):
    """
    يضغط البيانات إلى حجم إجمالي يطابق keep_budget * len(X_tr) تماماً،
    مع تخصيص الميزانية عبر الفئات وفق قانون العدد الفعال للعينات (N_c^0.72)
    وتطبيع الأوزان لوغاريتمياً داخل كل فئة لحماية الفئات النادرة على حدود القرار.
    """
    X_tr_c = np.ascontiguousarray(X_tr, dtype=np.float32)
    y_tr_c = np.ascontiguousarray(y_tr, dtype=np.int32)
    if scales is None:
        scales = fcc.FastCompressor.compute_boundary_scales(X_tr_c, y_tr_c, min_scale=0.10, max_ref_points=6000)

    classes, counts = np.unique(y_tr_c, return_counts=True)
    total_target = max(len(classes), int(round(len(X_tr_c) * float(keep_budget))))

    # تخصيص الميزانية شبه الخطي (Sublinear Effective Sample Allocation)
    raw_alloc = np.power(counts.astype(np.float64), allocation_power)
    alloc = np.round(raw_alloc / raw_alloc.sum() * total_target).astype(int)
    max_per_cls = np.maximum(12, (counts * 0.70).astype(int))
    alloc = np.minimum(alloc, max_per_cls)
    alloc = np.maximum(alloc, np.minimum(counts, 12))
    diff = total_target - int(alloc.sum())
    alloc[np.argmax(counts)] = max(12, alloc[np.argmax(counts)] + diff)

    X_c_list, y_c_list, w_c_list = [], [], []
    for cls, k_target, n_cls in zip(classes, alloc, counts):
        mask = (y_tr_c == cls)
        X_cls = np.ascontiguousarray(X_tr_c[mask], dtype=np.float32)
        s_cls = np.ascontiguousarray(scales[mask], dtype=np.float32)
        if len(X_cls) <= 12 or k_target >= len(X_cls):
            X_c, w_c = X_cls, np.ones(len(X_cls), dtype=np.float32)
        else:
            alpha_cls = min(0.95, max(0.001, float(k_target) / float(n_cls)))
            comp = fcc.FastCompressor.auto_tune(alpha=alpha_cls, target_bucket_size=64, strategy='exact')
            X_c, w_c = comp.compress(X_cls, s_cls)

        # أوزان لوغاريتمية متوازنة داخل الفئة (تحافظ على الدقة الكلية Acc وتزيد Macro-F1 و Recall)
        w_norm = 1.0 + 0.5 * np.log1p(w_c / max(float(np.mean(w_c)), 1e-6))
        X_c_list.append(X_c)
        y_c_list.append(np.full(len(X_c), cls, dtype=np.int32))
        w_c_list.append(w_norm.astype(np.float32))

    X_out = np.vstack(X_c_list).astype(np.float32)
    y_out = np.concatenate(y_c_list).astype(np.int32)
    w_out = np.concatenate(w_c_list).astype(np.float32)
    perm = np.random.default_rng(42).permutation(len(X_out))
    return X_out[perm], y_out[perm], w_out[perm]


def random_sample_matched(X_tr, y_tr, total_k, seed=0):
    """عينة عشوائية مطابقة تماماً في الحجم الإجمالي (total_k) مع ضمان وجود فئة واحدة على الأقل لكل فئة."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y_tr)
    chosen = []
    for c in classes:
        idx_c = np.flatnonzero(y_tr == c)
        if len(idx_c) > 0:
            chosen.append(int(rng.choice(idx_c)))
    chosen_set = set(chosen)
    rem_pool = np.array([i for i in range(len(X_tr)) if i not in chosen_set], dtype=np.int64)
    need = max(0, min(len(rem_pool), int(total_k) - len(chosen)))
    if need > 0:
        extra = rng.choice(rem_pool, size=need, replace=False)
        all_idx = np.concatenate([np.array(chosen, dtype=np.int64), extra])
    else:
        all_idx = np.array(chosen, dtype=np.int64)
    perm = rng.permutation(len(all_idx))
    sel = all_idx[perm]
    return X_tr[sel].astype(np.float32), y_tr[sel].astype(np.int32)


# ── Dataset Loaders ────────────────────────────────────────────────────────
def prepare_chb_mit(chb_path=None, smoke_test=False):
    cache_file = os.path.join(ROOT, 'experiments', 'cache', 'chb_mit_raw28.npz')
    if not smoke_test and os.path.exists(cache_file):
        print(f"📦 تحميل ميزات CHB-MIT الخام المخزنة مؤقتاً: {cache_file}")
        z = np.load(cache_file, allow_pickle=True)
        return z['X_tr'], z['y_tr'], z['X_te'], z['y_te'], "Seizure Recall (Ictal)", 2

    candidates = [
        chb_path,
        os.path.join(ROOT, "chb-mit-scalp-eeg-database-1.0.0.zip"),
        os.path.join(ROOT, "dataset", "chb-mit-scalp-eeg-database-1.0.0.zip"),
        r"D:\datasets\chb-mit-scalp-eeg-database-1.0.0.zip",
        r"C:\datasets\chb-mit-scalp-eeg-database-1.0.0.zip",
        os.path.join(ROOT, "dataset"),
    ]
    src = next((p for p in candidates if p and os.path.exists(p)), None)
    if src is None:
        raise FileNotFoundError(
            "لم يتم العثور على بيانات CHB-MIT! ضع الملف chb-mit-scalp-eeg-database-1.0.0.zip داخل مجلد المشروع أو في D:\\datasets\\ أو مرر مساره عبر --chb-path"
        )

    X_raw, y_raw, pids, pnames = load_chb_mit_raw(src, smoke_test=smoke_test)
    print(f"   ✅ تم استخراج {len(X_raw):,} نافذة زمنية متصلة (28-D) من {len(pnames)} مريض(ة) | الفئات: {dict(zip(*np.unique(y_raw, return_counts=True)))}")

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_raw, y_raw, test_size=0.20, random_state=42, stratify=y_raw
    )
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_te = scaler.transform(X_te_raw).astype(np.float32)

    if not smoke_test and len(X_raw) > 10000:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        np.savez_compressed(cache_file, X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te)

    return X_tr, y_tr, X_te, y_te, "Seizure Recall (Ictal)", 2


def _load_creditcard_df():
    """يبحث عن ملف creditcard.csv محلياً أو يحمله مع خاصية الاستئناف التلقائي من Google Cloud CDN."""
    cache_dir = os.path.join(ROOT, 'experiments', 'cache')
    local_candidates = [
        os.path.join(cache_dir, 'creditcard.csv'),
        os.path.join(ROOT, 'creditcard.csv'),
        os.path.join(ROOT, 'dataset', 'creditcard.csv'),
        r"D:\datasets\creditcard.csv",
        r"D:\datasets\creditcard.csv.zip",
        r"D:\datasets\creditcardfraud.zip",
        os.path.join(ROOT, 'creditcard.csv.zip'),
        os.path.join(ROOT, 'creditcardfraud.zip'),
    ]
    for p in local_candidates:
        if os.path.isfile(p):
            if p.lower().endswith('.zip'):
                print(f"📂 قراءة بيانات Credit Card Fraud مباشرة من الأرشيف المضغوط: {p}")
                with zipfile.ZipFile(p, 'r') as zf:
                    csv_names = [n for n in zf.namelist() if n.lower().endswith('.csv')]
                    with zf.open(csv_names[0]) as f:
                        return pd.read_csv(f)
            else:
                print(f"📂 قراءة بيانات Credit Card Fraud من الملف المحلي: {p}")
                return pd.read_csv(p)

    # التحميل الذكي القابل للاستئناف من Google Cloud Storage CDN
    csv_dest = os.path.join(cache_dir, 'creditcard.csv')
    gcs_url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
    print("🌐 جاري تحميل بيانات Kaggle ULB Credit Card Fraud عبر Google Cloud CDN (مع دعم الاستئناف التلقائي)...")
    download_with_resume(gcs_url, csv_dest, desc="CreditCard Fraud CSV")
    return pd.read_csv(csv_dest)


def prepare_creditcard(smoke_test=False):
    cache_file = os.path.join(ROOT, 'experiments', 'cache', 'creditcard_29d.npz')
    if not smoke_test and os.path.exists(cache_file):
        print(f"📦 تحميل بيانات Kaggle Credit Card Fraud المخزنة مؤقتاً: {cache_file}")
        z = np.load(cache_file)
        return z['X_tr'], z['y_tr'], z['X_te'], z['y_te'], "Fraud Recall (Class 1)", 1

    if smoke_test:
        rng = np.random.default_rng(42)
        X_norm = rng.normal(0.0, 1.0, size=(1200, 29)).astype(np.float32)
        X_fraud = rng.normal(1.8, 0.8, size=(40, 29)).astype(np.float32)
        X_all = np.vstack([X_norm, X_fraud])
        y_all = np.array([0] * 1200 + [1] * 40, dtype=np.int32)
    else:
        df = _load_creditcard_df()
        # استبعاد عمود Time واستخدام 29 ميزة متصلة (V1..V28 + Amount)
        feat_cols = [c for c in df.columns if c.lower() not in ('class', 'time')]
        X_all = np.nan_to_num(df[feat_cols].values.astype(np.float32), nan=0.0)
        y_col = [c for c in df.columns if c.lower() == 'class'][0]
        y_all = df[y_col].values.astype(np.int32)
        del df
        _trim_native_memory()

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=0.20, random_state=42, stratify=y_all
    )
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_te = scaler.transform(X_te_raw).astype(np.float32)

    if not smoke_test:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        np.savez_compressed(cache_file, X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te)

    return X_tr, y_tr, X_te, y_te, "Fraud Recall (Class 1)", 1


def _load_idx_binary_dataset(base_url, cache_subdir, dataset_label):
    """يحمل ملفات IDX الثنائية المضغوطة (11-30 MB فقط بدلاً من 150 MB في OpenML) مع دعم الاستئناف."""
    cache_dir = os.path.join(ROOT, 'experiments', 'cache', cache_subdir)
    files = {
        'tr_img': 'train-images-idx3-ubyte.gz',
        'tr_lbl': 'train-labels-idx1-ubyte.gz',
        'te_img': 't10k-images-idx3-ubyte.gz',
        'te_lbl': 't10k-labels-idx1-ubyte.gz',
    }
    paths = {}
    for k, fn in files.items():
        dest = os.path.join(cache_dir, fn)
        download_with_resume(base_url + fn, dest, desc=f"{dataset_label} ({fn})")
        paths[k] = dest

    def read_images(p):
        with gzip.open(p, 'rb') as f:
            _, n, rows, cols = struct.unpack(">IIII", f.read(16))
            buf = f.read(n * rows * cols)
            return np.frombuffer(buf, dtype=np.uint8).reshape(n, rows * cols).astype(np.float32) / 255.0

    def read_labels(p):
        with gzip.open(p, 'rb') as f:
            _, n = struct.unpack(">II", f.read(8))
            buf = f.read(n)
            return np.frombuffer(buf, dtype=np.uint8).astype(np.int32)

    X_all = np.vstack([read_images(paths['tr_img']), read_images(paths['te_img'])])
    y_all = np.concatenate([read_labels(paths['tr_lbl']), read_labels(paths['te_lbl'])])
    return X_all, y_all


def _load_fashion_mnist_binary():
    return _load_idx_binary_dataset(
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
        "fmnist_raw",
        "Fashion-MNIST"
    )


def _load_mnist_binary():
    return _load_idx_binary_dataset(
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "mnist_raw",
        "MNIST"
    )


def prepare_fashion_cnn(smoke_test=False):
    cache_file = os.path.join(ROOT, 'experiments', 'cache', 'fashion_cnn64.npz')
    if not smoke_test and os.path.exists(cache_file):
        print(f"📦 تحميل تضمينات Fashion-MNIST CNN-64D المخزنة مؤقتاً: {cache_file}")
        z = np.load(cache_file)
        return z['X_tr'], z['y_tr'], z['X_te'], z['y_te'], "Worst-Class Recall", -1

    if smoke_test:
        rng = np.random.default_rng(42)
        X_tr = rng.normal(0.0, 1.0, size=(1000, 64)).astype(np.float32)
        y_tr = np.repeat(np.arange(10, dtype=np.int32), 100)
        X_te = rng.normal(0.0, 1.0, size=(250, 64)).astype(np.float32)
        y_te = np.repeat(np.arange(10, dtype=np.int32), 25)
        return X_tr, y_tr, X_te, y_te, "Worst-Class Recall", -1

    print("📦 جاري تحميل بيانات Fashion-MNIST (70,000 صورة - النسخة الثنائية المضغوطة 30MB) وبناء فضاء التضمين (64-D)...")
    X_raw, y_raw = _load_fashion_mnist_binary()

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_raw, y_raw, test_size=0.15, random_state=42, stratify=y_raw
    )
    del X_raw
    X_tr, X_te = extract_cnn_embeddings(X_tr_raw, y_tr, X_te_raw, embed_dim=64)
    del X_tr_raw, X_te_raw
    _trim_native_memory()

    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    np.savez_compressed(cache_file, X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te)
    return X_tr, y_tr, X_te, y_te, "Worst-Class Recall", -1


def compute_target_metric(y_true, y_pred, target_cls):
    recalls = recall_score(y_true, y_pred, average=None, zero_division=0)
    if target_cls >= 0 and target_cls < len(recalls):
        return float(recalls[target_cls]) * 100.0
    return float(np.min(recalls)) * 100.0


def save_checkpoints_and_plots(all_rows, out_dir, smoke_test=False):
    if not all_rows:
        return
    df_out = pd.DataFrame(all_rows)
    csv_name = "multi_domain_smoke_results.csv" if smoke_test else "multi_domain_generalization.csv"
    csv_path = os.path.join(out_dir, csv_name)
    df_out.to_csv(csv_path, index=False)

    # حفظ نسخة إضافية بالاسم المختصر للتوافق
    if not smoke_test:
        df_out.to_csv(os.path.join(out_dir, "multi_domain_results.csv"), index=False)

    df_comp = df_out[df_out['method'] == 'NawaCoreset_v2'].copy()
    if len(df_comp) == 0:
        return

    summary_cols = [
        'dataset', 'budget', 'compression_pct', 'model',
        'accuracy', 'random_acc_mean', 'delta_acc',
        'macro_f1', 'random_f1_mean', 'delta_f1',
        'target_recall', 'random_recall_mean', 'delta_recall',
        'time_sec', 'speedup'
    ]
    df_sum = df_comp[[c for c in summary_cols if c in df_comp.columns]].round(2)
    sum_path = os.path.join(out_dir, "multi_domain_summary.csv")
    df_sum.to_csv(sum_path, index=False)

    # رسم الشكل المجمع للورقة البحثية (300 DPI)
    try:
        datasets = list(df_comp['dataset'].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 5.2), dpi=300)
        if len(datasets) == 1:
            axes = [axes]

        for ax, ds in zip(axes, datasets):
            sub = df_comp[df_comp['dataset'] == ds]
            grp = sub.groupby('budget')[['macro_f1', 'random_f1_mean', 'target_recall', 'random_recall_mean']].mean().reset_index()
            grp['comp_label'] = grp['budget'].apply(lambda b: f"{(1.0 - b)*100:.0f}% Comp\n({b*100:.0f}% Kept)")
            x = np.arange(len(grp))
            w = 0.20

            ax.bar(x - 1.5*w, grp['macro_f1'], width=w, color='#1b9e77', label='NawaCoreset v2 (Macro-F1)')
            ax.bar(x - 0.5*w, grp['random_f1_mean'], width=w, color='#a6dba0', label='Random (Macro-F1)')
            ax.bar(x + 0.5*w, grp['target_recall'], width=w, color='#d95f02', label='NawaCoreset v2 (Target Recall)')
            ax.bar(x + 1.5*w, grp['random_recall_mean'], width=w, color='#fdb863', label='Random (Target Recall)')

            ax.set_xticks(x)
            ax.set_xticklabels(grp['comp_label'], fontsize=9)
            ax.set_title(f"Domain: {ds.upper()}", fontsize=11, fontweight='bold')
            ax.set_ylabel("Score (%)", fontsize=10)
            ax.grid(axis='y', linestyle='--', alpha=0.4)
            ax.legend(fontsize=7.5, loc='lower right')

        plt.suptitle("NawaCoreset v2 vs. Random Sampling Across Scientific Domains", fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        fig_path = os.path.join(out_dir, "fig5_multi_domain_generalization.png")
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="NawaCoreset v2 Multi-Domain Generalization Benchmark")
    parser.add_argument("--datasets", nargs="+", default=["chb_mit", "creditcard", "fashion_cnn"],
                        choices=["chb_mit", "creditcard", "fashion_cnn"],
                        help="قائمة مجموعات البيانات المراد اختبارها")
    parser.add_argument("--chb-path", type=str, default=None,
                        help="مسار مجلد CHB-MIT أو ملف chb-mit-scalp-eeg-database-1.0.0.zip")
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.10, 0.05, 0.02],
                        help="ميزانيات الاحتفاظ بالبيانات (افتراضياً: 0.10=ضغط90%, 0.05=ضغط95%, 0.02=ضغط98%)")
    parser.add_argument("--use-gpu", action="store_true", help="تفعيل تسريع البطاقة الرسومية CUDA (مثل GTX 1070)")
    parser.add_argument("--smoke-test", action="store_true", help="فحص سريع وخفيف جداً للتحقق من سلامة الكود في ثوانٍ")
    parser.add_argument("--out-dir", type=str, default=os.path.join(ROOT, "results"),
                        help="مجلد حفظ الجداول والرسوم البيانية")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    budgets = [0.10] if args.smoke_test else args.budgets
    seeds = [0, 1] if args.smoke_test else [0, 1, 2, 3, 4]
    model_names = ['LogisticRegression', 'RandomForest', 'XGBoost'] if args.smoke_test else ['LogisticRegression', 'RandomForest', 'XGBoost', 'RBF-SVM', 'k-NN']

    print("=" * 95)
    print("🌍 NawaCoreset v2 — اختبار التعميم العابر للمجالات (Multi-Domain Generalization Benchmark)")
    print(f"   • المجالات المختبرة : {args.datasets}")
    print(f"   • ميزانيات الضغط    : {[f'{(1-b)*100:.0f}%' for b in budgets]}")
    print(f"   • تسريع GPU (CUDA)  : {'مفعّل (GTX 1070 / CUDA)' if args.use_gpu else 'معالج مركزي متوازي (OpenMP / Multi-Core CPU)'}")
    if args.smoke_test:
        print("   • وضع التشغيل       : ⚡ SMOKE TEST (فحص سريع وخفيف بدون تدريب ثقيل)")
    print("=" * 95)

    all_rows = []

    for ds_name in args.datasets:
        print("\n" + "#" * 95)
        print(f"🔬 المجال الحالي: [{ds_name.upper()}]")
        print("#" * 95)

        if ds_name == "chb_mit":
            X_tr, y_tr, X_te, y_te, metric_label, target_cls = prepare_chb_mit(args.chb_path, smoke_test=args.smoke_test)
        elif ds_name == "creditcard":
            X_tr, y_tr, X_te, y_te, metric_label, target_cls = prepare_creditcard(smoke_test=args.smoke_test)
        elif ds_name == "fashion_cnn":
            X_tr, y_tr, X_te, y_te, metric_label, target_cls = prepare_fashion_cnn(smoke_test=args.smoke_test)
        else:
            continue

        print(f"📊 حجم التدريب: {len(X_tr):,} عينة × {X_tr.shape[1]} ميزة متصلة | الاختبار: {len(X_te):,} عينة")

        # 1. حساب معاملات حماية الحدود مرة واحدة للمجموعة عبر C++ OpenMP
        t_sc0 = time.time()
        scales = fcc.FastCompressor.compute_boundary_scales(
            np.ascontiguousarray(X_tr, dtype=np.float32),
            np.ascontiguousarray(y_tr, dtype=np.int32),
            min_scale=0.10, max_ref_points=2000 if args.smoke_test else 6000
        )
        t_scales = time.time() - t_sc0
        print(f"⚡ زمن حساب هوامش الحدود (C++ OpenMP Boundary Scales): {t_scales:.2f}s | min={scales.min():.2f}, mean={scales.mean():.2f}")

        # 2. المرجع الكامل (Full 100%)
        full_times = {}
        print("\n🔹 [مرجع البيانات الكاملة 100%]")
        for mname in model_names:
            if mname == 'RBF-SVM' and len(X_tr) > 90000:
                full_times[mname] = np.nan
                continue
            model = make_domain_model(mname, use_gpu=args.use_gpu, smoke_test=args.smoke_test)
            tm0 = time.time()
            fit_safe(model, X_tr, y_tr)
            preds = model.predict(X_te)
            t_full = time.time() - tm0
            full_times[mname] = t_full
            acc = accuracy_score(y_te, preds) * 100.0
            f1 = f1_score(y_te, preds, average='macro', zero_division=0) * 100.0
            rec = compute_target_metric(y_te, preds, target_cls)
            print(f"  • {mname:18s} | Acc: {acc:6.2f}% | Macro-F1: {f1:6.2f}% | {metric_label}: {rec:6.2f}% | Time: {t_full:5.2f}s")
            all_rows.append({
                'dataset': ds_name, 'budget': 1.0, 'compression_pct': 0.0,
                'method': 'Full', 'model': mname, 'accuracy': acc, 'macro_f1': f1,
                'target_recall': rec, 'time_sec': t_full, 'speedup': 1.0
            })

        # 3. التقييم عبر ميزانيات الضغط الفائق
        for budget in budgets:
            tc0 = time.time()
            X_c, y_c, w_c = compress_v2_stratified(X_tr, y_tr, budget, scales=scales)
            t_comp = time.time() - tc0
            comp_pct = (1.0 - len(X_c) / len(X_tr)) * 100.0

            print(f"\n--- ضغط {comp_pct:.1f}% (الميزانية {budget*100:.0f}%: اختزال {len(X_tr):,} -> {len(X_c):,} نقطة في {t_comp:.2f}s) ---")

            for mname in model_names:
                model_c = make_domain_model(mname, use_gpu=args.use_gpu, smoke_test=args.smoke_test)
                tm0 = time.time()
                if mname != 'k-NN':
                    fit_safe(model_c, X_c, y_c, sample_weight=w_c)
                else:
                    fit_safe(model_c, X_c, y_c)
                preds_c = model_c.predict(X_te)
                t_c_train = time.time() - tm0

                acc_c = accuracy_score(y_te, preds_c) * 100.0
                f1_c = f1_score(y_te, preds_c, average='macro', zero_division=0) * 100.0
                rec_c = compute_target_metric(y_te, preds_c, target_cls)
                spd = full_times.get(mname, np.nan) / max(t_c_train, 1e-5) if not np.isnan(full_times.get(mname, np.nan)) else np.nan

                # تقييم Random Sampling المطابق في الحجم عبر عدة بذور عشوائية
                r_accs, r_f1s, r_recs = [], [], []
                for sd in seeds:
                    X_r, y_r = random_sample_matched(X_tr, y_tr, len(X_c), seed=sd)
                    model_r = make_domain_model(mname, use_gpu=args.use_gpu, smoke_test=args.smoke_test)
                    fit_safe(model_r, X_r, y_r)
                    preds_r = model_r.predict(X_te)
                    r_accs.append(accuracy_score(y_te, preds_r) * 100.0)
                    r_f1s.append(f1_score(y_te, preds_r, average='macro', zero_division=0) * 100.0)
                    r_recs.append(compute_target_metric(y_te, preds_r, target_cls))

                acc_r_m, acc_r_s = float(np.mean(r_accs)), float(np.std(r_accs))
                f1_r_m = float(np.mean(r_f1s))
                rec_r_m, rec_r_s = float(np.mean(r_recs)), float(np.std(r_recs))

                d_acc = acc_c - acc_r_m
                d_f1 = f1_c - f1_r_m
                d_rec = rec_c - rec_r_m
                spd_str = f" | Speedup: {spd:4.1f}x" if not np.isnan(spd) else ""

                print(
                    f"  • {mname:18s} | Acc: {acc_c:6.2f}% vs {acc_r_m:6.2f}% ({d_acc:+5.2f}%) "
                    f"| F1: {f1_c:6.2f}% vs {f1_r_m:6.2f}% ({d_f1:+5.2f}%) "
                    f"| {metric_label}: {rec_c:6.2f}% vs {rec_r_m:6.2f}% ({d_rec:+5.2f}%){spd_str}"
                )

                all_rows.append({
                    'dataset': ds_name, 'budget': budget, 'compression_pct': comp_pct,
                    'method': 'NawaCoreset_v2', 'model': mname,
                    'accuracy': acc_c, 'macro_f1': f1_c, 'target_recall': rec_c,
                    'random_acc_mean': acc_r_m, 'random_acc_std': acc_r_s,
                    'random_f1_mean': f1_r_m,
                    'random_recall_mean': rec_r_m, 'random_recall_std': rec_r_s,
                    'delta_acc': d_acc, 'delta_f1': d_f1, 'delta_recall': d_rec,
                    'time_sec': t_c_train, 'speedup': spd
                })

            # حفظ تدريجي فوري بعد كل ميزانية لضمان عدم ضياع أي نتائج
            save_checkpoints_and_plots(all_rows, args.out_dir, smoke_test=args.smoke_test)

        _trim_native_memory()

    save_checkpoints_and_plots(all_rows, args.out_dir, smoke_test=args.smoke_test)
    print("\n" + "=" * 95)
    print(f"✅ اكتمل التقييم وتم حفظ الجداول والرسوم البيانية في: {args.out_dir}")
    print(f"   📄 {os.path.join(args.out_dir, 'multi_domain_generalization.csv')}")
    print(f"   📄 {os.path.join(args.out_dir, 'multi_domain_summary.csv')}")
    print(f"   🖼️ {os.path.join(args.out_dir, 'fig5_multi_domain_generalization.png')}")
    print("=" * 95)


if __name__ == "__main__":
    main()
