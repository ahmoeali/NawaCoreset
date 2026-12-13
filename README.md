# 🌟 NawaCoreset v2: Conformal Outlier-Robust Boundary-Aware Coreset Engine

[![C++17](https://img.shields.io/badge/C++-17-blue.svg)](https://en.cppreference.com/w/cpp/17)
[![OpenMP](https://img.shields.io/badge/Parallelism-OpenMP-orange.svg)](https://www.openmp.org/)
[![PyBind11](https://img.shields.io/badge/Python-PyBind11-green.svg)](https://github.com/pybind/pybind11)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**NawaCoreset** (مستوحى من الكلمة العربية *"نواة"* — Coreset) هو محرك حاسوبي فائق السرعة وموازي مكتوب بلغة **C++17 / OpenMP** مخصص لضغط وتكميم البيانات عالية الأبعاد وغير المتوازنة (**Conformal Boundary-Aware High-Compression Coreset Construction**).

يقوم المحرك باختزال مئات آلاف النقاط البياناتية إلى **نواة مصغرة موزونة (Weighted Coreset)** بنسبة ضغط تتراوح بين **90% و99%** مع حماية عالية الدقة لحدود القرار الفاصلة (`Decision Boundaries`) والأنماط النادرة الحرجة (`Rare Sub-Clusters & Extreme Minority Classes`)، مما يسمح بتدريب نماذج التعلم الآلي (`RandomForest`, `XGBoost`, `RBF-SVM`, `k-NN`, `LogisticRegression`) بسرعة تفوق البيانات الكاملة بـ **10x إلى 112x** وخفض استهلاك الذاكرة النشطة (`Active RAM`) بنسبة **84%–89%**، بل والتفوق على تدريب البيانات الكاملة (`100% Full Data`) في استدعاء الحالات الحرجة النادرة (**Super-Efficiency**).

---

## 🎬 الوسائط التعليمية والمحاكي التفاعلي (Educational Explainer & Simulator)

لتوضيح آلية عمل **NawaCoreset v2** خطوة بخطوة (بأسلوب `3Blue1Brown` المرئي):
- 🎥 **الفيديو التعليمي الكامل (`HD 1280×720 MP4`):** [`results/NawaCoreset_V2_Educational_Explainer.mp4`](results/NawaCoreset_V2_Educational_Explainer.mp4)
- 🖼️ **العرض المتحرك السريع (`GIF`):** [`results/NawaCoreset_V2_Educational_Explainer.gif`](results/NawaCoreset_V2_Educational_Explainer.gif)
- 🌐 **المحاكي التفاعلي في المتصفح (`HTML5 Canvas`):** [`results/NawaCoreset_V2_Interactive_Player.html`](results/NawaCoreset_V2_Interactive_Player.html)

![مراحل عمل خوارزمية NawaCoreset v2](reports/V04/fig1_algorithm_pipeline_steps.png)

---

## 📌 أبرز نتائج التعميم العابر للمجالات (Multi-Domain Generalization Highlights — V04)

تم تقييم **NawaCoreset v2** عبر **4 مجالات حقيقية متصلة** أمام `Stratified Random Sampling` و`K-Means` وبيانات التدريب الكاملة `100% Full Data`:

### 1️⃣ المجال الطبي العصبي: `CHB-MIT Raw Scalp EEG` (`248,364` نافذة تدريب × `28` ميزة طيفية وزمنية متصلة)
- **تفوق كاسح 15/15 (`100%`):** تفوقت `NawaCoreset v2` على `Random Sampling` في جميع النماذج الـ 5 وجميع ميزانيات الضغط (`90%`, `95%`, `98%`) في كل من `Macro-F1` و`Seizure Recall (Ictal)`.
- **الكفاءة الفائقة (`Super-Efficiency`):** عند ضغط **95%** (`5%` فقط من البيانات = `12,427` نقطة)، حقق `XGBoost` على نواة `NawaCoreset v2` استدعاء نوبات صرع **`26.19%`** و`Macro-F1 = 49.09%`، متفوقاً على التدريب على البيانات الكاملة `100%` (`25.20%` Recall و`47.42%` F1) ومتفوقاً على العشوائي بـ **`+16.24%`**!
- **توفير الموارد العتادية:** خفض الذاكرة النشطة `Active RAM` بنسبة **84.2%** (`819.7 MB -> 129.3 MB`) وزمن المعالج بنسبة **93.4%** (`216.1s -> 14.3s`).

### 2️⃣ المجال المالي والأمن السيبراني: `Kaggle ULB Credit Card Fraud` (`227,845` معاملة تدريب، عدم توازن `577:1`)
- **تفوق كاسح 15/15 (`100%`):** تفوقت `NawaCoreset v2` على `Random Sampling` في جميع الـ 15 تجربة في كشف الاحتيال المالي (`Fraud Recall`) بفارق يتراوح بين **`+11.63%`** و**`+51.63%`**.
- **الكفاءة الفائقة (`Super-Efficiency`):** عند ضغط **90%** (`10%` من البيانات)، تفوقت النماذج المدربة على `NawaCoreset v2` على **100% من البيانات الكاملة** في كشف الاحتيال:
  - `RandomForest`: **`87.76%`** مقابل `82.65%` للبيانات الكاملة (`+5.11%`) ومقابل `75.51%` للعشوائي (`+12.24%`).
  - `XGBoost`: **`87.76%`** مقابل `78.57%` للبيانات الكاملة (`+9.19%`) ومقابل `75.31%` للعشوائي (`+12.45%`).
- **عند الضغط الفائق 98% (`2%` فقط):** حقق `RandomForest` تسريعاً قدره **`112.7x`** مع الحفاظ على استدعاء احتيال **`82.65%`** مقابل `53.88%` للعشوائي (**`+28.78%`**).

### 3️⃣ الرؤية الحاسوبية العميقة: `Fashion-MNIST` & `MNIST` (`2D-CNN 64-D Embeddings`)
- **حماية الأنماط النادرة داخل الفئة الواحدة (`Intra-Class Rare Sub-Clusters @ 98.5% Compression`):** تفوقت `NawaCoreset v2` على `Stratified Random` بفارق **`+11.20%` إلى `+47.72%`** في استدعاء الأنماط الفرعية النادرة (`Rare-Pattern Recall`) عبر جميع النماذج.
- **عند الضغط الفائق 98% على `Fashion-MNIST`:** تفوقت على العشوائي في 4 من 5 نماذج (`k-NN +1.72% Acc / +3.09% Worst-Class Recall` بتسريع `36.1x`، و`RandomForest +1.16% Acc` بتسريع `46.7x`).

---

## 📐 الركائز الرياضية الخمس لخوارزمية NawaCoreset v2

1. **التخصيص الطبقي شبه الخطي للميزانية (`Sublinear Effective Sample Class Allocation`):**
   $$K_c \propto N_c^{\gamma}, \quad \gamma = 0.72, \quad \sum_{c=1}^{C} K_c = \alpha N$$
   يمنع تلاشي الفئات الحرجة النادرة عند نسب الضغط العالية (`90%–98%`) مع الحفاظ الصارم على إجمالي ميزانية الضغط $\alpha N$.
2. **معامل التحجيم المطابق الواعي بالحدود (`Conformal Boundary Scaling`):**
   $$s_i = \text{clip}\left(\frac{m_i}{\text{median}(m_c)}, \, s_{\min}, \, 1.0\right), \quad s_{\min} = 0.10$$
   حيث $m_i = \|x_i - \text{NN}_{\text{enemy}}(x_i)\|_2$ مسافة أقرب نقطة من فئة معاكسة؛ مما يفرض كرات عالية الدقة (`0.10×`) على الحدود وكرات ضغط واسعة (`1.0×`) في قلب الفئة الآمن.
3. **الفهرسة المكانية بـ LSH وتثبيت المراكز (`Fixed-Anchor Ball Covering`):**
   ترتيب النقاط تنازلياً حسب كثافة دلاء `LSH` وتثبيت مراكز الكرات $a_k$ لمنع انحراف المتوسط المتحرك (`Snowball Centroid Drift`).
4. **معايرة نصف القطر بالبحث الثنائي لتغطية 95% (`Outlier-Robust 95% Core Calibration`):**
   البحث الثنائي عن أصغر نصف قطر $\varepsilon^*$ يغطي `95%` من قلب الفئة مع عزل الـ `5%` الشاذة وسقف سعة قصوى للكرة الواحدة $C_{\max} = \max(2, \lceil 3.5 N_c / K_c \rceil)$.
5. **تهذيب الأوزان اللوغاريتمي داخل الفئة (`Within-Class Log-Tempered Weights`):**
   $$\tilde{w}_k = 1.0 + 0.5 \ln\left(1 + \frac{w_k}{\bar{w}_c}\right)$$
   يمنع النقاط الداخلية ذات الأوزان الضخمة من طمس نقاط الحدود الدقيقة أثناء بناء أشجار القرار وحساب دالة الخسارة.

---

## 📂 هيكل المشروع والملفات المرجعية (Repository Structure)

```text
NawaCoreset/
├── CMakeLists.txt                                 # إعدادات بناء محرك C++17 / OpenMP / PyBind11
├── real_world_benchmark.py                        # القياس المعياري الشامل واستهلاك الذاكرة (RAM & CPU)
├── evaluate.py                                    # القياس المعياري للبيانات الافتراضية
├── src/
│   ├── compressor.hpp                             # تعريف محرك FastCompressor (v1 & v2)
│   ├── compressor.cpp                             # التنفيذ المتوازي لـ NawaCoreset v2 بـ C++17 و OpenMP
│   └── bindings.cpp                               # ربط PyBind11 مع Python
├── experiments/
│   ├── multi_domain_generalization.py             # اختبار التعميم العابر للمجالات (EEG, Fraud, CNN)
│   ├── killer_regimes_benchmark.py                # تجارب الأنظمة الحرجة والأنماط الفرعية النادرة
│   ├── boundary_aware_ablation.py                 # دراسة الاستئصال (Ablation Study: V1 vs V2 vs KMeans vs Random)
│   ├── generate_v04_report_charts.py              # توليد الرسوم البيانية البحثية بدقة 300 DPI
│   └── generate_educational_video.py              # توليد الفيديو التعليمي (.mp4 / .gif) بدعم العربية
├── results/
│   ├── NawaCoreset_V2_Educational_Explainer.mp4   # الفيديو التعليمي الكامل (HD 720p)
│   ├── NawaCoreset_V2_Educational_Explainer.gif   # النسخة المتحركة السريعة (GIF)
│   ├── NawaCoreset_V2_Interactive_Player.html     # المحاكي التفاعلي في المتصفح (HTML5)
│   └── multi_domain_generalization.csv            # البيانات الجدولية الكاملة للتجارب
└── reports/
    └── V04/
        ├── NawaCoreset_V2_MultiDomain_Final_Report.md   # التقرير المرجعي الشامل لكافة النتائج
        ├── NawaCoreset_V2_IEEE_Paper.tex                # مسودة الورقة البحثية بصيغة IEEEtran LaTeX
        ├── NawaCoreset_V2_Paper_Manuscript_AR_EN.md     # المخطوطة ثنائية اللغة + دليل الرد على المحكّمين
        ├── fig1_algorithm_pipeline_steps.png            # الشكل 1: مراحل الخوارزمية الأربع
        ├── fig5_multi_domain_generalization.png         # الشكل 5: التعميم العابر للمجالات
        ├── fig6_killer_regimes_and_ablation.png         # الشكل 6: الأنماط النادرة ودراسة الاستئصال
        └── fig7_super_efficiency_vs_full100.png         # الشكل 7: الكفاءة الفائقة مقابل 100% من البيانات
```

---

## 💻 الاستخدام المباشر في Python (`NawaCoreset v2`)

```python
import numpy as np
import fast_compressor_core as fcc
from sklearn.ensemble import RandomForestClassifier

# 1. حساب معامل التحجيم المطابق الواعي بحدود القرار (C++ OpenMP)
scales = fcc.FastCompressor.compute_boundary_scales(
    X_train, y_train, min_scale=0.10, max_ref_per_class=4000
)

# 2. استخراج نواة NawaCoreset v2 بميزانية 10% (ضغط 90%) لكل فئة
coreset_X, coreset_y, coreset_w = [], [], []
for cls in np.unique(y_train):
    mask = (y_train == cls)
    X_c, s_c = X_train[mask], scales[mask]
    target_k = max(5, int(0.10 * len(X_c)))

    c_X, c_w = fcc.FastCompressor.compress_budget_v2(
        X_c, s_c, target_m=target_k, num_bands=12, min_scale=0.10
    )
    # تهذيب الأوزان اللوغاريتمي داخل الفئة
    c_w = 1.0 + 0.5 * np.log1p(c_w / max(float(np.mean(c_w)), 1e-6))

    coreset_X.append(c_X)
    coreset_y.append(np.full(len(c_X), cls, dtype=y_train.dtype))
    coreset_w.append(c_w)

X_core = np.vstack(coreset_X)
y_core = np.concatenate(coreset_y)
w_core = np.concatenate(coreset_w)

# 3. تدريب النموذج بسرعة فائقة مع تمرير الأوزان (sample_weight)
clf = RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", n_jobs=-1)
clf.fit(X_core, y_core, sample_weight=w_core)
```

---

## 🚀 أوامر تشغيل التجارب المعيارية (CLI Benchmarks)

```bash
# 1. تشغيل اختبار التعميم العابر للمجالات (CHB-MIT EEG + CreditCard Fraud + Fashion-MNIST CNN)
python experiments/multi_domain_generalization.py --use-gpu

# 2. تشغيل تجارب الأنظمة الحرجة والأنماط الفرعية النادرة (MNIST CNN-64D + Rare Sub-Clusters)
python experiments/killer_regimes_benchmark.py

# 3. تشغيل قياس استهلاك الذاكرة النشطة (RAM) وزمن المعالج (CPU) لكل مجال
python real_world_benchmark.py --dataset chb_mit --output-dir results/chb_mit_profile
python real_world_benchmark.py --dataset creditcard --output-dir results/creditcard_profile
python real_world_benchmark.py --dataset fashion_mnist --output-dir results/fashion_profile

# 4. إعادة توليد الفيديو التعليمي (.mp4 / .gif) والرسوم البيانية البحثية (300 DPI)
python experiments/generate_educational_video.py
python experiments/generate_v04_report_charts.py
```

---

## 📜 الترخيص (License)
هذا المشروع مرخص تحت رخصة **MIT** — راجع ملف [LICENSE](LICENSE) للمزيد من التفاصيل.
