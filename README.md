# 🌟 NawaCoreset v2.1: Conformal Outlier-Robust Boundary-Aware Coreset Engine

[![C++17](https://img.shields.io/badge/C++-17-blue.svg)](https://en.cppreference.com/w/cpp/17)
[![OpenMP](https://img.shields.io/badge/Parallelism-OpenMP-orange.svg)](https://www.openmp.org/)
[![PyBind11](https://img.shields.io/badge/Python-PyBind11-green.svg)](https://github.com/pybind/pybind11)
[![scikit-learn](https://img.shields.io/badge/API-scikit--learn%20Compatible-yellow.svg)](https://scikit-learn.org/)

**NawaCoreset v2.1** (مستوحى من الكلمة العربية *"نواة"* — Coreset) هو محرك حاسوبي متوازٍ مكتوب بلغة **C++17 / OpenMP** ومغلف بحزمة Python موحدة متوافقة مع `scikit-learn` (`nawacoreset`)، ومخصص لضغط وتكميم البيانات عالية الأبعاد وغير المتوازنة (**Conformal Outlier-Robust Boundary-Aware Coreset Construction**) مع دعم أرشيفات **`.nawa`** المحمولة والموثقة ببصمة `SHA-256`.

يقوم المحرك باختزال مجموعات البيانات الضخمة إلى **نواة مصغرة موزونة (Weighted Coreset)** بنسبة ضغط تتراوح بين **90% و99%** مع حماية عالية الدقة لحدود القرار (`Decision Boundaries`) والأنماط النادرة الحرجة (`Rare Sub-Clusters & Extreme Minority Classes`)، مما يتيح تدريب نماذج التعلم الآلي (`RandomForest`, `XGBoost`, `RBF-SVM`, `k-NN`, `LogisticRegression`) بسرعة تفوق البيانات الكاملة بـ **10x إلى 112x** وخفض استهلاك الذاكرة النشطة (`Active RAM`) بنسبة **84%–89%**.

---

## 📐 الركائز الرياضية والهندسية لـ NawaCoreset v2.1

1. **التخصيص الطبقي شبه الخطي بآلية Water-Filling ([`nawacoreset/allocation.py`](nawacoreset/allocation.py)):**
   $$K_c \propto N_c^{\gamma}, \quad \gamma = 0.72, \quad \sum_{c=1}^{C} K_c = K = \text{round}(\alpha N)$$
   يمنع تلاشي الفئات النادرة عند نسب الضغط العالية مع احترام قيود الحد الأدنى (`min_per_class`) وإجمالي الميزانية الصارم.
2. **استشعار الحدود عبر المعالم المتعددة (`Multi-Landmark Farthest-Point` في [`src/compressor.cpp`](src/compressor.cpp)):**
   اختيار $M$ معلماً لكل فئة (`num_landmarks = 16`) بطريقة أبعد نقطة (`Farthest-Point Sampling`) لتمثيل الأشكال غير المحدبة (كالحلقات والأهلة)، ثم حساب هامش أقرب عدو $m_i = \min_{x_j : y_j \neq y_i} \|x_i - x_j\|_2$ بالتوازي عبر OpenMP + SIMD.
3. **معامل التحجيم المطابق الواعي بالحدود (`Conformal Boundary Scaling`):**
   $$s_i = \text{clip}\left(\left(\frac{m_i}{\text{median}(m_c)}\right)^p, \, s_{\min}, \, 1.0\right), \quad s_{\min} = 0.10, \; p = 2.0$$
   يفرض كرات مجهرية دقيقة (`0.10×`) على حدود القرار وكرات ضغط واسعة (`1.0×`) في القلب الآمن، مع قاعدة تغطية غير متماثلة $\frac{\|x_i - a_k\|_2}{\min(s_i, s_k)} \le \varepsilon^*$.
4. **تقسيم الفئات الضخمة عبر المحور الرئيسي وتوحيد الكتل (`Principal Axis Blocking & Consolidation`):**
   عند تجاوز عدد نقاط الفئة `7500` نقطة، يتم إسقاطها على المحور الرئيسي الأول عبر **Power Iteration** بتعقيد $O(N \cdot D)$، وتُضغط الكتل ثم تُدمج حوافها (`post_block_merge`) لمطابقة الحصة المطلوبة بدقة.
5. **التغطية المثبتة والمقاومة للشواذ (`95% Core Coverage + Capacity Cap`):**
   تثبيت المراسي (`Fixed Anchors`) لمنع انجراف المتوسط المتحرك (`Snowball Centroid Drift`)، ومعايرة $\varepsilon^*$ عبر 18 خطوة بحث ثنائي لتغطية `95%` من قلب الفئة مع عزل الـ `5%` الشاذة وسقف سعة $C_{\max} = \max(4, \lfloor 3 N_c / K_c \rfloor)$.
6. **وضعا المخرجات وحفظ التسمية (`centroid` و `medoid`):**
   - **`centroid`:** متوسطات موزونة داخل قلب الكرة مع خيار قيد المبرهنة 1 (`label_safe_radius`، مثل `0.45`) لمنع عبور حدود القرار (`zero 1-NN flip`).
   - **`medoid`:** إرجاع صفوف البيانات الأصلية حرفياً عبر `anchor_indices_` (مثالي للنصوص والصور والبيانات الحساسة للتركيب الأصلي).
7. **تهذيب الأوزان التكيفي مع الميزانية (`adaptive_log` في [`nawacoreset/weights.py`](nawacoreset/weights.py)):**
   $$\tilde{w}_k = 1.0 + \gamma(r) \cdot \ln\left(1 + \frac{w_k}{\text{median}(w_c)}\right), \quad \gamma(r) = \gamma_0 \cdot \min\left(1, \frac{r}{r_0}\right)$$
   يمنع طغيان الكرات الداخلية الضخمة على نقاط الحدود عند نسب الضغط الشديدة ($r < r_0 = 0.05$).

---

## 📂 هيكل المشروع الحالي (Repository Structure)

```text
NawaCoreset/
├── src/
│   ├── compressor.hpp               # تعريف البنى (CompressedPoint, CompressOptions) ومحرك FastCompressor
│   ├── compressor.cpp               # التنفيذ المتوازي لـ NawaCoreset V2.1 بلغة C++17 / OpenMP / SIMD
│   └── bindings.cpp                 # ربط PyBind11 مع NumPy (Zero-Copy مع تحرير GIL)
├── nawacoreset/
│   ├── __init__.py                  # الواجهة الموحدة للحزمة
│   ├── core.py                      # فئة NawaCoresetV2 و CoresetClassifier المتوافقة مع scikit-learn
│   ├── allocation.py                # التخصيص شبه الخطي Water-Filling
│   ├── weights.py                   # أوضاع الأوزان: adaptive_log, log, raw, none
│   ├── diagnostics.py               # مقاييس الجودة الجوهرية (Flip Rate, Coverage, MMD, Loss Error)
│   ├── io.py                        # حفظ/تحميل/تحقق أرشيفات .nawa المحمولة + التصدير لـ CSV/Parquet
│   ├── cli.py                       # واجهة سطر الأوامر (python -m nawacoreset ...)
│   └── _engine.py                   # الجسر البرمجي لمحرك C++ وإدارة مسارات DLL على Windows
├── tests/                           # اختبارات Pytest الشاملة (24 اختباراً للخصائص والـ API و I/O)
├── benchmarks/
│   ├── run_suite.py                 # مشغّل التجارب الموحد القابل للاستئناف (E1–E8 & Ablation)
│   ├── datasets.py                  # تحميل وتقسيم البيانات بدون تسريب (CHB-MIT, CreditCard, Fashion-MNIST...)
│   ├── baselines.py                 # طرق المقارنة المرجعية (Random, K-Means, V2.0, V2.1...)
│   ├── models.py                    # تغليف النماذج (LogisticRegression, RF, XGBoost, RBF-SVM, k-NN)
│   ├── metrics.py                   # مقاييس الدقة والاستدعاء والتخزين
│   └── configs/                     # ملفات الإعداد: smoke.yaml, dev.yaml, protocol_final.yaml
├── analysis/                        # سكربتات التحليل الإحصائي (Holm, Cliff's Delta, Friedman/Nemenyi, الجداول والرسوم)
├── experiments/
│   ├── chb_raw_loader.py            # القارئ التدفقي لبيانات CHB-MIT Scalp EEG من الأرشيف المضغوط
│   └── multi_domain_generalization.py
├── build_engine.py                  # سكربت البناء والتحقق التلقائي لمحرك C++ (Windows / Linux)
├── CMakeLists.txt                   # إعدادات CMake البديلة لبناء fast_compressor_core
├── real_world_benchmark.py          # أداة قياس استهلاك الذاكرة (Active RAM) وزمن المعالج
└── requirements.txt                 # المكتبات المطلوبة
```

---

## ⚙️ التثبيت وبناء المحرك (Installation & Build)

1. **تثبيت الاعتماديات:**
   ```bash
   pip install -r requirements.txt
   ```
2. **التحقق من محرك C++ أو بناؤه تلقائياً:**
   ```bash
   python build_engine.py
   ```
   - على **Windows + Python 3.13 (64-bit)**: يتوفر الملف المترجم الجاهز `fast_compressor_core.cp313-win_amd64.pyd` مع ملفات تشغيل MinGW (`libgomp-1.dll`, `libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`) ويعمل فوراً.
   - على **Linux أو إصدارات Python الأخرى**: يقوم `build_engine.py` بتجميع ملفات `src/` عبر `g++` تلقائياً (استخدم `--force` لإعادة البناء القسري).

---

## 💻 الاستخدام المباشر في Python (`nawacoreset` V2.1 API)

### 1. ضغط البيانات وتمرير الأوزان لنموذج تعلم آلي
```python
from sklearn.ensemble import RandomForestClassifier
from nawacoreset import NawaCoresetV2

selector = NawaCoresetV2(
    target_ratio=0.10,          # الاحتفاظ بـ 10% (ضغط 90%)
    weight_mode="adaptive_log", # تهذيب الأوزان التكيفي
    output="centroid",          # "centroid" أو "medoid" للعينات الأصلية حرفياً
    random_state=42,
)
X_core, y_core = selector.fit_resample(X_train, y_train)
w_core = selector.sample_weight_

clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
clf.fit(X_core, y_core, sample_weight=w_core)
```

### 2. الدمج المباشر داخل أنبوب `scikit-learn` عبر `CoresetClassifier`
```python
from sklearn.linear_model import LogisticRegression
from nawacoreset import CoresetClassifier, NawaCoresetV2

model = CoresetClassifier(
    coreset=NawaCoresetV2(target_ratio=0.10),
    estimator=LogisticRegression(max_iter=1000),
)
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

### 3. حفظ واستعادة أرشيف `.nawa` المحمول
```python
from nawacoreset import NawaCoresetV2, load

sel = NawaCoresetV2(target_ratio=0.10, output="medoid").fit(X_train, y_train)
print("Selected row indices:", sel.anchor_indices_)
sel.save("dataset_10pct.nawa", include_anchor_indices=True)

ds = load("dataset_10pct.nawa", verify_checksums=True)
X_core, y_core, w_core = ds.X, ds.y, ds.weights()
```

---

## 🖥️ واجهة سطر الأوامر (`python -m nawacoreset`)

```bash
# ضغط ملف CSV أو Parquet أو NPZ إلى أرشيف .nawa موثق بـ SHA-256
python -m nawacoreset compress data.csv --target label --ratio 0.10 -o data_10pct.nawa

# عرض معلومات وبيانات الأرشيف
python -m nawacoreset info data_10pct.nawa

# التحقق التشفيري من سلامة الأرشيف (SHA-256)
python -m nawacoreset verify data_10pct.nawa

# تصدير النواة المضغوطة مع عمود sample_weight إلى CSV أو Parquet
python -m nawacoreset export data_10pct.nawa --format csv -o data_10pct.csv
```

---

## 🧪 الاختبارات والتجارب المعيارية (Tests & Benchmarks)

### 1. تشغيل اختبارات الوحدة والخصائص الرياضية (`24` اختباراً)
```bash
python -m pytest tests/ -v
```

### 2. تشغيل منظومة التجارب الموحدة ([`benchmarks/run_suite.py`](benchmarks/run_suite.py))
```bash
# اختبار سريع (Smoke Test)
python -m benchmarks.run_suite --config benchmarks/configs/smoke.yaml

# تجارب التطوير (Validation Splits)
python -m benchmarks.run_suite --config benchmarks/configs/dev.yaml

# البروتوكول البحثي الكامل (مع تسريع GPU لـ XGBoost عند توفر CUDA)
python -m benchmarks.run_suite --config benchmarks/configs/protocol_final.yaml --use-gpu
```

### 3. قياس استهلاك الذاكرة (`Active RAM`) وزمن المعالج
```bash
python real_world_benchmark.py --dataset chb_mit --alpha 0.10 --out-dir results/chb_mit_profile
python real_world_benchmark.py --dataset creditcard --alpha 0.10 --out-dir results/creditcard_profile
python real_world_benchmark.py --dataset fashion_cnn --alpha 0.10 --out-dir results/fashion_profile
```

---

## 📌 أبرز النتائج المرجعية المسجلة في التعميم العابر للمجالات

- **المجال الطبي العصبي (`CHB-MIT Raw Scalp EEG`, `248,364` نافذة تدريب × `28` ميزة):** عند ضغط **95%** (`5%` فقط من البيانات)، حقق `XGBoost` استدعاء نوبات صرع `26.19%` و`Macro-F1 = 49.09%` متفوقاً على التدريب على البيانات الكاملة `100%` (`25.20%` Recall و`47.42%` F1)، مع خفض الذاكرة النشطة `Active RAM` بنسبة **84.2%** (`819.7 MB -> 129.3 MB`) وزمن المعالج بنسبة **93.4%**.
- **المجال المالي (`Kaggle ULB Credit Card Fraud`, `227,845` معاملة تدريب، عدم توازن `577:1`):** عند ضغط **90%**، حققت `NawaCoreset` استدعاء احتيال `87.76%` في كل من `RandomForest` و`XGBoost` مقابل `82.65%` و`78.57%` للبيانات الكاملة `100%`، وعند ضغط **98%** حقق `RandomForest` تسريعاً قدره **112.7x** مع استدعاء `82.65%`.
- **الرؤية الحاسوبية (`Fashion-MNIST` & `MNIST` 64-D CNN Embeddings):** عند ضغط **98.5%** لحماية الأنماط النادرة داخل الفئة الواحدة، تفوقت على `Stratified Random` بفارق **`+11.20%` إلى `+47.72%`** في `Rare-Pattern Recall` عبر النماذج المختبرة.
