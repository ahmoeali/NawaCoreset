#ifndef COMPRESSOR_HPP
#define COMPRESSOR_HPP

#include <vector>
#include <unordered_map>
#include <utility>
#include <cstddef>
#include <cstdint>

// هيكل النقطة المضغوطة الممثلة مع المركز الثابت (Anchor) والأوزان المحدثة وفهرس الأصل
struct CompressedPoint {
    std::vector<float> features;   // المتوسط الموزون للنقاط المدمجة (Weighted Centroid)
    std::vector<float> anchor;     // الإحداثي المرجعي الثابت لمنع انجراف المركز (Fixed Anchor)
    float weight;                  // الوزن الإحصائي التراكمي الخام (Count)
    float scale;                   // معامل القرب من حدود الفصل بين الفئات s_i in [min_scale, 1.0]
    size_t anchor_index;           // الفهرس الأصلي للنقطة المرجعية في مصفوفة الإدخال (لدعم Medoid والتتبع)
    float quant_error_sum = 0.0f;  // مجموع أخطاء التكميم الإقليدية للأعضاء sum_{j in k} ||x_j - mu_k|| (المبرهنة 2)
};

// مخرجات حساب الهوامش ومعاملات حماية الحدود
struct BoundaryScaleResult {
    std::vector<float> scales;     // معاملات التحجيم s_i
    std::vector<float> margins;    // المسافات الإقليدية لأقرب عدو m_i
};

// خيارات متقدمة لضغط البيانات (القيم الافتراضية تعيد سلوك V2.0 حرفياً)
struct CompressOptions {
    float label_safe_radius = 0.0f;      // > 0 يفعل قيد المبرهنة 1: r_i <= c * m_i (مثلاً c = 0.45)
    bool principal_projection = false;   // true = إسقاط المحور الرئيسي عبر Power Iteration بدل المتجه الثابت
    bool post_block_merge = false;       // true = تمريرة دمج نهائية عبر حواف الكتل المكانية
    bool anchor_only_scale = false;      // false = min(s_i, s_j) الحامي للحدود، true = قسمة على s_i فقط (للاستئصال)
    size_t explicit_target_k = 0;        // > 0 يحدد العدد المستهدف بدقة دون المرور بمنحنى alpha القديم
    uint32_t random_seed = 42;           // بذرة الحتمية الكاملة
};

class FastCompressor {
private:
    float epsilon;              // أقصى مسافة إقليدية أساسية مسموحة لدمج النقاط
    int num_bands;              // عدد بتات تقسيم الفضاء LSH
    bool auto_tune_enabled;     // هل يتم ضبط المعاملات تلقائياً من البيانات
    float alpha;                // معامل تكبير وسيط المسافات أو نسبة الاحتفاظ المستهدفة
    int target_bucket_size;     // الحجم المستهدف لكل دلو LSH (لحساب bands التلقائي)
    bool use_best_match;        // true = التغطية التطابقية المثبتة بالمركز (exact), false = LSH السريع

    std::vector<std::vector<float>> projection_matrix;

    void build_projection_matrix(int bands, int max_dims, uint32_t seed = 42);
    void auto_tune_params(const float* data, size_t rows, size_t cols, uint32_t seed = 42);
    int compute_lsh_hash(const float* point_ptr, size_t cols) const;
    static float compute_euclidean_distance(const float* a, const float* b, size_t cols);

    // حساب محور التباين الرئيسي الأول بسرعة O(N*d) عبر Power Iteration
    static std::vector<float> compute_principal_axis(
        const float* data, size_t rows, size_t cols, uint32_t seed = 42, int iters = 5
    );

    // دمج نقطة (ذات وزن src_weight) في نقطة تمثيلية موجودة مع بقاء الـ anchor ثابتاً
    inline void merge_into(CompressedPoint& rep, const float* src, float src_weight, size_t cols) const {
        float new_weight = rep.weight + src_weight;
        for (size_t c = 0; c < cols; ++c) {
            rep.features[c] = (rep.features[c] * rep.weight + src[c] * src_weight) / new_weight;
        }
        rep.weight = new_weight;
    }

public:
    // المُنشئ اليدوي: المستخدم يحدد epsilon و bands بنفسه
    FastCompressor(float eps, int bands, int mapped_dim = 128, bool best_match = false);

    // المُنشئ التلقائي: المحرك يحسب epsilon و bands من البيانات عند الضغط
    FastCompressor(float alpha, int target_bucket_size, bool auto_tune_tag, bool best_match);

    // دوال الوصول للمعاملات
    float get_epsilon() const { return epsilon; }
    int get_num_bands() const { return num_bands; }
    bool get_best_match() const { return use_best_match; }

    // ضغط البيانات (متوافق 100% مع V2.0 عند استخدام الخيارات الافتراضية، ويدعم ميزات V2.1)
    std::vector<CompressedPoint> compress_data(
        const float* input_data,
        size_t rows,
        size_t cols,
        const float* point_scales = nullptr,
        const float* point_margins = nullptr,
        const CompressOptions& opts = CompressOptions{}
    );

    // حساب الهوامش m_i ومعاملات الحدود s_i مع دعم المعالم المتعددة (Multi-Landmark) وأس التحجيم
    static BoundaryScaleResult compute_boundary_scales_ex(
        const float* data,
        const int* labels,
        size_t rows,
        size_t cols,
        float min_scale = 0.1f,
        size_t max_ref_points = 4096,
        size_t num_landmarks = 1,
        float scale_power = 2.0f,
        uint32_t seed = 42
    );

    // الواجهة الأصلية المتوافقة مع V2.0 حرفياً
    static std::vector<float> compute_boundary_scales(
        const float* data,
        const int* labels,
        size_t rows,
        size_t cols,
        float min_scale = 0.1f,
        size_t max_ref_points = 4096
    );
};

#endif
