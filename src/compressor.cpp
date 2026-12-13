#include "compressor.hpp"
#include <cmath>
#include <limits>
#include <iostream>
#include <random>
#include <algorithm>
#include <numeric>
#include <omp.h>

// المُنشئ اليدوي: المستخدم يحدد المعاملات بنفسه
FastCompressor::FastCompressor(float eps, int bands, int mapped_dim, bool best_match)
    : epsilon(eps), num_bands(bands), auto_tune_enabled(false), alpha(0.0f),
      target_bucket_size(0), use_best_match(best_match) {
    build_projection_matrix(bands, mapped_dim, 42);
}

// المُنشئ التلقائي: المعاملات تُحسب لاحقاً من البيانات عند استدعاء compress_data
FastCompressor::FastCompressor(float a, int bucket_size, bool auto_tune_tag, bool best_match)
    : epsilon(0.0f), num_bands(0), auto_tune_enabled(true), alpha(a),
      target_bucket_size(bucket_size), use_best_match(best_match) {
}

// بناء مصفوفة الإسقاط العشوائية لـ LSH ببذرة حتمية قابلة للتحكم
void FastCompressor::build_projection_matrix(int bands, int max_dims, uint32_t seed) {
    bands    = std::max(bands, 1);
    max_dims = std::max(max_dims, 1);

    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    int actual_max_dims = std::max(max_dims, 2048);
    projection_matrix.clear();
    projection_matrix.resize(bands, std::vector<float>(actual_max_dims));
    for (int b = 0; b < bands; ++b) {
        for (int d = 0; d < actual_max_dims; ++d) {
            projection_matrix[b][d] = dist(gen);
        }
    }
}

// تحويل معامل alpha إلى نسبة الاحتفاظ المستهدفة (Target Retention Fraction)
static float alpha_to_target_fraction(float alpha) {
    if (alpha <= 0.0f) return 0.38f;
    // إذا مرر المستخدم كسراً مباشراً أقل من 0.5 (مثل 0.05 للاحتفاظ بـ 5% أي ضغط 95%)
    if (alpha < 0.5f) {
        return std::max(0.001f, std::min(0.499f, alpha));
    }
    // منحنى تحويل سلس ومتصل لقيم alpha القياسية (> 0.5) للتوافق الخلفي مع V2.0
    float x = alpha - 0.50f;
    float frac = 0.85f * std::exp(-1.42f * std::pow(x, 1.35f));
    return std::max(0.005f, std::min(0.95f, frac));
}

// ضبط المعاملات تلقائياً من خصائص البيانات الإحصائية
void FastCompressor::auto_tune_params(const float* data, size_t rows, size_t cols, uint32_t seed) {
    int safe_bucket_size = std::max(target_bucket_size, 1);
    double ratio = static_cast<double>(rows) / static_cast<double>(safe_bucket_size);
    num_bands = static_cast<int>(std::ceil(std::log2(std::max(ratio, 1.0))));
    num_bands = std::max(4, std::min(num_bands, 16));

    build_projection_matrix(num_bands, static_cast<int>(cols), seed);

    size_t pilot_size = std::min(static_cast<size_t>(500), rows);
    if (pilot_size < 2) {
        epsilon = 1.0f;
        return;
    }

    size_t stride = std::max(static_cast<size_t>(1), rows / pilot_size);
    std::vector<size_t> pilot_indices(pilot_size);
    for (size_t i = 0; i < pilot_size; ++i) {
        pilot_indices[i] = std::min(i * stride, rows - 1);
    }

    std::vector<float> nn_distances(pilot_size);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(pilot_size); ++i) {
        const float* pi = data + pilot_indices[i] * cols;
        float min_dist = std::numeric_limits<float>::max();
        for (size_t j = 0; j < pilot_size; ++j) {
            if (static_cast<size_t>(i) == j) continue;
            const float* pj = data + pilot_indices[j] * cols;
            float d = compute_euclidean_distance(pi, pj, cols);
            if (d < min_dist) min_dist = d;
        }
        nn_distances[i] = min_dist;
    }

    std::sort(nn_distances.begin(), nn_distances.end());
    float median_dist = nn_distances[pilot_size / 2];
    epsilon = alpha * median_dist;
}

int FastCompressor::compute_lsh_hash(const float* point_ptr, size_t cols) const {
    int hash_code = 0;
    for (int b = 0; b < num_bands; ++b) {
        float dot_product = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            dot_product += point_ptr[c] * projection_matrix[b][c];
        }
        if (dot_product >= 0.0f) {
            hash_code |= (1 << b);
        }
    }
    return hash_code;
}

float FastCompressor::compute_euclidean_distance(const float* a, const float* b, size_t cols) {
    float sum = 0.0f;
    #pragma omp simd reduction(+:sum)
    for (size_t i = 0; i < cols; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

// حساب محور التباين الرئيسي الأول عبر Power Iteration بتعقيد O(N*d)
std::vector<float> FastCompressor::compute_principal_axis(
    const float* data, size_t rows, size_t cols, uint32_t seed, int iters
) {
    std::vector<float> v(cols, 0.0f);
    if (rows == 0 || cols == 0) return v;

    // أخذ عينة منتظمة بحد أقصى 8192 نقطة لضمان سرعة فائقة
    size_t sample_n = std::min<size_t>(rows, 8192);
    size_t stride = std::max<size_t>(1, rows / sample_n);

    std::vector<float> mean(cols, 0.0f);
    for (size_t s = 0; s < sample_n; ++s) {
        const float* p = data + std::min(s * stride, rows - 1) * cols;
        for (size_t c = 0; c < cols; ++c) mean[c] += p[c];
    }
    float inv_n = 1.0f / static_cast<float>(sample_n);
    for (size_t c = 0; c < cols; ++c) mean[c] *= inv_n;

    std::mt19937 gen(seed);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    float norm = 0.0f;
    for (size_t c = 0; c < cols; ++c) {
        v[c] = ndist(gen);
        norm += v[c] * v[c];
    }
    norm = std::sqrt(std::max(norm, 1e-12f));
    for (size_t c = 0; c < cols; ++c) v[c] /= norm;

    for (int it = 0; it < iters; ++it) {
        std::vector<float> next_v(cols, 0.0f);
        for (size_t s = 0; s < sample_n; ++s) {
            const float* p = data + std::min(s * stride, rows - 1) * cols;
            float dot = 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                dot += (p[c] - mean[c]) * v[c];
            }
            for (size_t c = 0; c < cols; ++c) {
                next_v[c] += dot * (p[c] - mean[c]);
            }
        }
        float n2 = 0.0f;
        for (size_t c = 0; c < cols; ++c) n2 += next_v[c] * next_v[c];
        if (n2 <= 1e-16f) break;
        float inv_n2 = 1.0f / std::sqrt(n2);
        for (size_t c = 0; c < cols; ++c) v[c] = next_v[c] * inv_n2;
    }
    return v;
}

// حساب الهوامش m_i ومعاملات حماية الحدود s_i مع دعم المعالم المتعددة (Multi-Landmark Farthest-Point)
BoundaryScaleResult FastCompressor::compute_boundary_scales_ex(
    const float* data,
    const int* labels,
    size_t rows,
    size_t cols,
    float min_scale,
    size_t max_ref_points,
    size_t num_landmarks,
    float scale_power,
    uint32_t /*seed*/
) {
    BoundaryScaleResult out;
    out.scales.assign(rows, 1.0f);
    out.margins.assign(rows, 1.0f);
    if (rows < 2 || cols == 0 || data == nullptr || labels == nullptr) {
        return out;
    }

    std::unordered_map<int, std::vector<size_t>> class_indices;
    for (size_t i = 0; i < rows; ++i) {
        class_indices[labels[i]].push_back(i);
    }
    const size_t n_classes = class_indices.size();
    if (n_classes < 2) return out;

    // ترتيب الفئات تصاعدياً لضمان الحتمية التامة بغض النظر عن ترتيب unordered_map
    std::vector<int> cls_ids;
    cls_ids.reserve(n_classes);
    for (const auto& kv : class_indices) cls_ids.push_back(kv.first);
    std::sort(cls_ids.begin(), cls_ids.end());

    // 1. بناء المعالم التمثيلية لكل فئة:
    //    إذا num_landmarks <= 1: مركز الثقل الوحيد (متوافق 100% مع V2.0).
    //    إذا num_landmarks > 1: اختيار M معلم بطريقة أبعد نقطة (Farthest-Point Sampling) لالتقاط الحلقات والأهلة غير المحدبة.
    size_t eff_landmarks = std::max<size_t>(1, num_landmarks);
    std::vector<std::vector<std::vector<float>>> class_landmarks(n_classes);

    for (size_t ci = 0; ci < n_classes; ++ci) {
        const auto& idxs = class_indices[cls_ids[ci]];
        std::vector<float> cent(cols, 0.0f);
        for (size_t idx : idxs) {
            const float* p = data + idx * cols;
            for (size_t c = 0; c < cols; ++c) cent[c] += p[c];
        }
        float inv = 1.0f / static_cast<float>(std::max<size_t>(1, idxs.size()));
        for (size_t c = 0; c < cols; ++c) cent[c] *= inv;

        if (eff_landmarks == 1 || idxs.size() <= 2) {
            class_landmarks[ci].push_back(std::move(cent));
        } else {
            size_t m_goal = std::min(eff_landmarks, idxs.size());
            class_landmarks[ci].reserve(m_goal);

            // المعلم الأول: أبعد نقطة عن مركز ثقل الفئة (يقع على المحيط الهندسي للحلقة/الهلال)
            size_t first_idx = idxs[0];
            float max_d = -1.0f;
            for (size_t idx : idxs) {
                float d = compute_euclidean_distance(data + idx * cols, cent.data(), cols);
                if (d > max_d) {
                    max_d = d;
                    first_idx = idx;
                }
            }
            class_landmarks[ci].emplace_back(data + first_idx * cols, data + (first_idx + 1) * cols);

            std::vector<float> min_dist_to_lm(idxs.size(), std::numeric_limits<float>::max());
            for (size_t lm = 1; lm < m_goal; ++lm) {
                const float* prev_lm = class_landmarks[ci].back().data();
                size_t best_k = 0;
                float best_val = -1.0f;
                for (size_t k = 0; k < idxs.size(); ++k) {
                    float d = compute_euclidean_distance(data + idxs[k] * cols, prev_lm, cols);
                    if (d < min_dist_to_lm[k]) min_dist_to_lm[k] = d;
                    if (min_dist_to_lm[k] > best_val) {
                        best_val = min_dist_to_lm[k];
                        best_k = k;
                    }
                }
                size_t chosen = idxs[best_k];
                class_landmarks[ci].emplace_back(data + chosen * cols, data + (chosen + 1) * cols);
            }
        }
    }

    // 2. اختيار النقاط المرجعية المرشحة للحواف لكل فئة
    size_t per_class_ref = std::max<size_t>(200, max_ref_points / n_classes);
    std::vector<size_t> ref_indices;
    ref_indices.reserve(per_class_ref * n_classes);

    for (size_t ci = 0; ci < n_classes; ++ci) {
        const auto& idxs = class_indices[cls_ids[ci]];
        if (idxs.size() <= per_class_ref) {
            ref_indices.insert(ref_indices.end(), idxs.begin(), idxs.end());
            continue;
        }
        std::vector<std::pair<float, size_t>> dist_to_other_lm(idxs.size());
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < static_cast<int>(idxs.size()); ++k) {
            size_t idx = idxs[k];
            const float* p = data + idx * cols;
            float best_c = std::numeric_limits<float>::max();
            for (size_t cj = 0; cj < n_classes; ++cj) {
                if (ci == cj) continue;
                for (const auto& lm_vec : class_landmarks[cj]) {
                    float d = compute_euclidean_distance(p, lm_vec.data(), cols);
                    if (d < best_c) best_c = d;
                }
            }
            dist_to_other_lm[k] = {best_c, idx};
        }
        size_t n_border = (per_class_ref * 3) / 4;
        std::partial_sort(dist_to_other_lm.begin(),
                          dist_to_other_lm.begin() + n_border,
                          dist_to_other_lm.end());
        for (size_t k = 0; k < n_border; ++k) {
            ref_indices.push_back(dist_to_other_lm[k].second);
        }
        size_t n_rem = per_class_ref - n_border;
        size_t stride = std::max<size_t>(1, (idxs.size() - n_border) / std::max<size_t>(1, n_rem));
        for (size_t k = n_border; k < idxs.size() && n_rem > 0; k += stride, --n_rem) {
            ref_indices.push_back(dist_to_other_lm[k].second);
        }
    }

    // 3. حساب المسافة الإقليدية لأقرب نقطة معادية مرجعية m_i بالتوازي عبر OpenMP + SIMD
    const size_t ref_count = ref_indices.size();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(rows); ++i) {
        const float* pi = data + static_cast<size_t>(i) * cols;
        int yi = labels[i];
        float best_d2 = std::numeric_limits<float>::max();
        for (size_t r = 0; r < ref_count; ++r) {
            size_t j = ref_indices[r];
            if (labels[j] == yi) continue;
            const float* pj = data + j * cols;
            float sum = 0.0f;
            #pragma omp simd reduction(+:sum)
            for (size_t c = 0; c < cols; ++c) {
                float diff = pi[c] - pj[c];
                sum += diff * diff;
            }
            if (sum < best_d2) best_d2 = sum;
        }
        out.margins[i] = (best_d2 < std::numeric_limits<float>::max()) ? std::sqrt(best_d2) : 1.0f;
    }

    // 4. تطبيع الهوامش داخل كل فئة وتحويلها إلى معاملات التحجيم s_i بأس scale_power
    float eff_power = (scale_power > 0.0f) ? scale_power : 2.0f;
    for (int cls : cls_ids) {
        const auto& idxs = class_indices[cls];
        if (idxs.empty()) continue;
        std::vector<float> cls_margins;
        cls_margins.reserve(idxs.size());
        for (size_t idx : idxs) {
            cls_margins.push_back(out.margins[idx]);
        }
        std::sort(cls_margins.begin(), cls_margins.end());
        float med = cls_margins[cls_margins.size() / 2];
        if (med <= 1e-8f) med = 1.0f;

        for (size_t idx : idxs) {
            float ratio = out.margins[idx] / med;
            float curved = (std::abs(eff_power - 2.0f) < 1e-6f)
                               ? (ratio * ratio)
                               : std::pow(std::max(0.0f, ratio), eff_power);
            out.scales[idx] = std::max(min_scale, std::min(1.0f, curved));
        }
    }

    return out;
}

std::vector<float> FastCompressor::compute_boundary_scales(
    const float* data,
    const int* labels,
    size_t rows,
    size_t cols,
    float min_scale,
    size_t max_ref_points
) {
    auto res = compute_boundary_scales_ex(
        data, labels, rows, cols, min_scale, max_ref_points, 1, 2.0f, 42
    );
    return res.scales;
}

// تنفيذ التغطية الموزونة المثبتة بالمركز والمقيدة بالسعة (Capacitated Density-First Anchored Conformal Cover)
static size_t run_anchored_cover(
    const std::vector<float>& D_conf,
    size_t n,
    float eps,
    size_t target_k,
    size_t max_cap = 0,
    std::vector<size_t>* out_anchors = nullptr,
    std::vector<std::vector<size_t>>* out_members = nullptr
) {
    std::vector<int> deg(n, 0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(n); ++i) {
        const float* row = D_conf.data() + static_cast<size_t>(i) * n;
        int cnt = 0;
        for (size_t j = 0; j < n; ++j) {
            if (row[j] <= eps) cnt++;
        }
        deg[i] = cnt;
    }

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return deg[a] > deg[b];
    });

    std::vector<uint8_t> assigned(n, 0);
    size_t covered = 0;
    if (out_anchors) out_anchors->clear();
    if (out_members) out_members->clear();

    std::vector<size_t> cand;
    cand.reserve(n);

    size_t k_count = 0;
    for (size_t idx : order) {
        if (assigned[idx]) continue;
        if (k_count >= target_k) break;
        k_count++;

        const float* row = D_conf.data() + idx * n;
        cand.clear();
        for (size_t j = 0; j < n; ++j) {
            if (!assigned[j] && row[j] <= eps) {
                cand.push_back(j);
            }
        }
        if (max_cap > 0 && cand.size() > max_cap) {
            std::nth_element(cand.begin(), cand.begin() + max_cap, cand.end(), [&](size_t a, size_t b) {
                return row[a] < row[b];
            });
            cand.resize(max_cap);
        }
        for (size_t j : cand) {
            assigned[j] = 1;
        }
        covered += cand.size();
        if (out_anchors && out_members) {
            out_anchors->push_back(idx);
            out_members->push_back(cand);
        }
    }

    // في التمريرة النهائية: إلحاق أي نقاط طرفية متبقية بأقرب مركز ارتكاز لحفظ الكتلة الإحصائية 100%
    if (out_anchors && out_members && !out_anchors->empty() && covered < n) {
        for (size_t j = 0; j < n; ++j) {
            if (assigned[j]) continue;
            size_t best_g = 0;
            float best_d = std::numeric_limits<float>::max();
            for (size_t g = 0; g < out_anchors->size(); ++g) {
                size_t a_idx = (*out_anchors)[g];
                float d = D_conf[a_idx * n + j];
                if (d < best_d) {
                    best_d = d;
                    best_g = g;
                }
            }
            (*out_members)[best_g].push_back(j);
            assigned[j] = 1;
            covered++;
        }
    }

    return covered;
}

// تمريرة الدمج العابر للكتل (Post-Block Conformal Consolidation) لإزالة تكرارات حواف الكتل وضبط الميزانية
static std::vector<CompressedPoint> consolidate_block_representatives(
    std::vector<CompressedPoint> reps,
    size_t target_k,
    size_t cols,
    float label_safe_radius,
    const float* orig_margins,
    size_t orig_rows
) {
    size_t m = reps.size();
    if (m <= target_k || target_k == 0) return reps;

    // مصفوفة المسافات التطابقية بين مراكز الكتل
    std::vector<float> D_conf(m * m, 0.0f);
    float max_d = 0.0f;
    #pragma omp parallel for schedule(dynamic, 16) reduction(max:max_d)
    for (int i = 0; i < static_cast<int>(m); ++i) {
        float si = reps[i].scale;
        for (size_t j = static_cast<size_t>(i) + 1; j < m; ++j) {
            float sj = reps[j].scale;
            float denom = std::max(1e-5f, std::min(si, sj));
            float sum = 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                float diff = reps[i].anchor[c] - reps[j].anchor[c];
                sum += diff * diff;
            }
            float d = std::sqrt(sum) / denom;
            D_conf[static_cast<size_t>(i) * m + j] = d;
            D_conf[j * m + static_cast<size_t>(i)] = d;
            if (d > max_d) max_d = d;
        }
    }

    // بحث ثنائي سريع عن نصف قطر الدمج العابر للكتل للوصول إلى target_k بالضبط
    auto count_merged = [&](float eps_try) -> size_t {
        std::vector<size_t> ord(m);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
            if (reps[a].weight != reps[b].weight) return reps[a].weight > reps[b].weight;
            return reps[a].scale > reps[b].scale;
        });
        std::vector<uint8_t> used(m, 0);
        size_t cnt = 0;
        for (size_t idx : ord) {
            if (used[idx]) continue;
            cnt++;
            used[idx] = 1;
            const float* row = D_conf.data() + idx * m;
            for (size_t j = 0; j < m; ++j) {
                if (!used[j] && row[j] <= eps_try) {
                    used[j] = 1;
                }
            }
        }
        return cnt;
    };

    float lo = 0.0f, hi = max_d + 1e-4f, best_eps = 0.0f;
    size_t best_gap = m + 1;
    for (int it = 0; it < 20; ++it) {
        float mid = 0.5f * (lo + hi);
        size_t c_out = count_merged(mid);
        size_t gap = (c_out > target_k) ? (c_out - target_k) : (target_k - c_out);
        if (gap < best_gap) {
            best_gap = gap;
            best_eps = mid;
        }
        if (c_out > target_k) lo = mid;
        else hi = mid;
    }

    std::vector<size_t> ord(m);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        if (reps[a].weight != reps[b].weight) return reps[a].weight > reps[b].weight;
        return reps[a].scale > reps[b].scale;
    });

    std::vector<uint8_t> used(m, 0);
    std::vector<CompressedPoint> out;
    out.reserve(target_k + 8);

    for (size_t idx : ord) {
        if (used[idx]) continue;
        used[idx] = 1;
        CompressedPoint acc = reps[idx];
        float total_w = acc.weight;
        float core_w = acc.weight;
        float q_sum = acc.quant_error_sum;
        std::vector<float> old_acc_feat = acc.features;
        std::vector<float> weighted_sum(cols);
        for (size_t c = 0; c < cols; ++c) weighted_sum[c] = acc.features[c] * acc.weight;

        float safe_lim = std::numeric_limits<float>::max();
        if (label_safe_radius > 0.0f && orig_margins != nullptr && acc.anchor_index < orig_rows) {
            safe_lim = label_safe_radius * orig_margins[acc.anchor_index];
        }

        std::vector<size_t> merged_js;
        const float* row = D_conf.data() + idx * m;
        for (size_t j = 0; j < m; ++j) {
            if (used[j] || row[j] > best_eps) continue;
            used[j] = 1;
            total_w += reps[j].weight;
            q_sum += reps[j].quant_error_sum;
            merged_js.push_back(j);

            // التحقق من قيد المبرهنة 1 قبل تحريك المتوسط نحو ممثل آخر
            float euclid_to_anc = 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                float df = reps[j].features[c] - acc.anchor[c];
                euclid_to_anc += df * df;
            }
            euclid_to_anc = std::sqrt(euclid_to_anc);

            if (euclid_to_anc <= safe_lim) {
                for (size_t c = 0; c < cols; ++c) {
                    weighted_sum[c] += reps[j].features[c] * reps[j].weight;
                }
                core_w += reps[j].weight;
            }
        }
        float inv_cw = 1.0f / std::max(1e-6f, core_w);
        for (size_t c = 0; c < cols; ++c) acc.features[c] = weighted_sum[c] * inv_cw;

        // تحديث حد خطأ التكميم التراكمي عند تحرك المركز
        if (!merged_js.empty()) {
            float shift_acc = 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                float df = old_acc_feat[c] - acc.features[c];
                shift_acc += df * df;
            }
            q_sum += reps[idx].weight * std::sqrt(shift_acc);
            for (size_t j : merged_js) {
                float shift_j = 0.0f;
                for (size_t c = 0; c < cols; ++c) {
                    float df = reps[j].features[c] - acc.features[c];
                    shift_j += df * df;
                }
                q_sum += reps[j].weight * std::sqrt(shift_j);
            }
        }
        acc.weight = total_w;
        acc.quant_error_sum = q_sum;
        out.push_back(std::move(acc));
    }

    return out;
}

std::vector<CompressedPoint> FastCompressor::compress_data(
    const float* input_data,
    size_t rows,
    size_t cols,
    const float* point_scales,
    const float* point_margins,
    const CompressOptions& opts
) {
    if (rows == 0 || cols == 0) return {};

    // المسار الدقيق المتوازي (Conformal Boundary-Aware Anchored Coreset v2 / v2.1)
    if (use_best_match && auto_tune_enabled) {
        const size_t MAX_BLOCK_ROWS = 7500;
        if (rows > MAX_BLOCK_ROWS) {
            std::vector<float> proj(rows, 0.0f);
            if (opts.principal_projection) {
                // V2.1: إسقاط المحور الرئيسي الأول الحتمي (Principal Axis Projection)
                std::vector<float> axis = compute_principal_axis(
                    input_data, rows, cols, opts.random_seed, 5
                );
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < static_cast<int>(rows); ++i) {
                    const float* pi = input_data + static_cast<size_t>(i) * cols;
                    float s = 0.0f;
                    for (size_t c = 0; c < cols; ++c) s += pi[c] * axis[c];
                    proj[i] = s;
                }
            } else {
                // V2.0: الإسقاط التتابعي الأصلي للتوافق الخلفي الحرفي
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < static_cast<int>(rows); ++i) {
                    const float* pi = input_data + static_cast<size_t>(i) * cols;
                    float s = 0.0f;
                    for (size_t c = 0; c < cols; ++c) {
                        float w = (c % 2 == 0) ? 1.0f : -0.70710678f;
                        s += pi[c] * w;
                    }
                    proj[i] = s;
                }
            }

            std::vector<size_t> sorted_idx(rows);
            std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
            std::sort(sorted_idx.begin(), sorted_idx.end(), [&](size_t a, size_t b) {
                return proj[a] < proj[b];
            });

            size_t total_target_k = (opts.explicit_target_k > 0)
                ? std::min(rows, opts.explicit_target_k)
                : std::max(
                      static_cast<size_t>(1),
                      static_cast<size_t>(std::llround(alpha_to_target_fraction(alpha) * static_cast<double>(rows)))
                  );

            // في حال تفعيل post_block_merge نمنح كل كتلة هامش 12% إضافي ثم ندمج الحواف للوصول للعدد الدقيق
            float orig_alpha = alpha;
            if (opts.post_block_merge && opts.explicit_target_k == 0 && alpha < 0.5f) {
                alpha = std::min(0.495f, orig_alpha * 1.12f);
            }

            size_t num_blocks = (rows + MAX_BLOCK_ROWS - 1) / MAX_BLOCK_ROWS;
            std::vector<CompressedPoint> all_results;
            CompressOptions sub_opts = opts;
            sub_opts.post_block_merge = false;

            for (size_t b = 0; b < num_blocks; ++b) {
                size_t start = (b * rows) / num_blocks;
                size_t end   = ((b + 1) * rows) / num_blocks;
                size_t b_rows = end - start;
                if (opts.explicit_target_k > 0) {
                    size_t base_bk = std::max(
                        static_cast<size_t>(1),
                        static_cast<size_t>(std::llround(
                            static_cast<double>(total_target_k) * static_cast<double>(b_rows) / static_cast<double>(rows)
                        ))
                    );
                    if (opts.post_block_merge) {
                        base_bk = std::min(b_rows, static_cast<size_t>(std::ceil(static_cast<double>(base_bk) * 1.12)));
                    }
                    sub_opts.explicit_target_k = base_bk;
                }
                std::vector<float> b_data(b_rows * cols);
                std::vector<float> b_scales(b_rows, 1.0f);
                std::vector<float> b_margins(b_rows, 1.0f);
                for (size_t r = 0; r < b_rows; ++r) {
                    size_t orig_i = sorted_idx[start + r];
                    const float* src_ptr = input_data + orig_i * cols;
                    std::copy(src_ptr, src_ptr + cols, b_data.data() + r * cols);
                    if (point_scales) b_scales[r] = point_scales[orig_i];
                    if (point_margins) b_margins[r] = point_margins[orig_i];
                }
                auto block_res = compress_data(
                    b_data.data(),
                    b_rows,
                    cols,
                    point_scales ? b_scales.data() : nullptr,
                    point_margins ? b_margins.data() : nullptr,
                    sub_opts
                );
                // إعادة ربط anchor_index بالفهرس الأصلي في مصفوفة الإدخال الكاملة
                for (auto& pt : block_res) {
                    if (pt.anchor_index < b_rows) {
                        pt.anchor_index = sorted_idx[start + pt.anchor_index];
                    }
                }
                all_results.insert(
                    all_results.end(),
                    std::make_move_iterator(block_res.begin()),
                    std::make_move_iterator(block_res.end())
                );
            }
            alpha = orig_alpha;

            if (opts.post_block_merge && all_results.size() > total_target_k && all_results.size() <= 9000) {
                all_results = consolidate_block_representatives(
                    std::move(all_results), total_target_k, cols,
                    opts.label_safe_radius, point_margins, rows
                );
            }
            return all_results;
        }

        size_t target_k = (opts.explicit_target_k > 0)
            ? std::min(rows, opts.explicit_target_k)
            : std::max(
                  static_cast<size_t>(1),
                  static_cast<size_t>(std::llround(alpha_to_target_fraction(alpha) * static_cast<double>(rows)))
              );
        if (target_k >= rows) {
            std::vector<CompressedPoint> full_out(rows);
            for (size_t i = 0; i < rows; ++i) {
                std::vector<float> feat(input_data + i * cols, input_data + (i + 1) * cols);
                float sc = point_scales ? point_scales[i] : 1.0f;
                full_out[i] = {feat, feat, 1.0f, sc, i, 0.0f};
            }
            return full_out;
        }

        // 1. بناء مصفوفة المسافات الامتثالية: D_conf(i,j) = ||x_i - x_j|| / min(s_i, s_j) (أو s_i في وضع الاستئصال)
        std::vector<float> D_conf(rows * rows, 0.0f);
        float max_d = 0.0f;

        if (!opts.anchor_only_scale) {
            #pragma omp parallel for schedule(dynamic, 16) reduction(max:max_d)
            for (int i = 0; i < static_cast<int>(rows); ++i) {
                const float* pi = input_data + static_cast<size_t>(i) * cols;
                float si = point_scales ? point_scales[i] : 1.0f;
                D_conf[static_cast<size_t>(i) * rows + i] = 0.0f;
                for (size_t j = static_cast<size_t>(i) + 1; j < rows; ++j) {
                    const float* pj = input_data + j * cols;
                    float sj = point_scales ? point_scales[j] : 1.0f;
                    float denom = std::max(1e-5f, std::min(si, sj));
                    float d = compute_euclidean_distance(pi, pj, cols) / denom;
                    D_conf[static_cast<size_t>(i) * rows + j] = d;
                    D_conf[j * rows + static_cast<size_t>(i)] = d;
                    if (d > max_d) max_d = d;
                }
            }
        } else {
            #pragma omp parallel for schedule(dynamic, 16) reduction(max:max_d)
            for (int i = 0; i < static_cast<int>(rows); ++i) {
                const float* pi = input_data + static_cast<size_t>(i) * cols;
                float si = std::max(1e-5f, point_scales ? point_scales[i] : 1.0f);
                D_conf[static_cast<size_t>(i) * rows + i] = 0.0f;
                for (size_t j = static_cast<size_t>(i) + 1; j < rows; ++j) {
                    const float* pj = input_data + j * cols;
                    float sj = std::max(1e-5f, point_scales ? point_scales[j] : 1.0f);
                    float raw = compute_euclidean_distance(pi, pj, cols);
                    float d_ij = raw / si;
                    float d_ji = raw / sj;
                    D_conf[static_cast<size_t>(i) * rows + j] = d_ij;
                    D_conf[j * rows + static_cast<size_t>(i)] = d_ji;
                    float mx = std::max(d_ij, d_ji);
                    if (mx > max_d) max_d = mx;
                }
            }
        }

        // 2. معايرة نصف القطر الامتثالي epsilon عبر البحث الثنائي
        size_t max_cap = std::max(static_cast<size_t>(4), (3 * rows) / std::max(static_cast<size_t>(1), target_k));
        size_t target_cov = std::max(target_k, static_cast<size_t>(0.95 * static_cast<double>(rows)));
        float lo = 0.0f, hi = max_d + 1e-3f;
        float best_eps = hi;
        size_t best_gap = rows + 1;

        for (int iter = 0; iter < 18; ++iter) {
            float mid = 0.5f * (lo + hi);
            size_t cov = run_anchored_cover(D_conf, rows, mid, target_k, max_cap);
            size_t gap = (cov > target_cov) ? (cov - target_cov) : (target_cov - cov);
            if (gap < best_gap) {
                best_gap = gap;
                best_eps = mid;
            }
            if (cov < target_cov) {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        epsilon = best_eps;
        std::vector<size_t> anchors;
        std::vector<std::vector<size_t>> members;
        run_anchored_cover(D_conf, rows, best_eps, target_k, max_cap, &anchors, &members);

        // 3. حساب المراكز الموزونة مع تطبيق قيد حفظ التسمية (المبرهنة 1) إن كان مفعلاً
        std::vector<CompressedPoint> result(anchors.size());
        const bool use_safe_cap = (opts.label_safe_radius > 0.0f && point_margins != nullptr);

        #pragma omp parallel for schedule(static)
        for (int g = 0; g < static_cast<int>(anchors.size()); ++g) {
            size_t a_idx = anchors[g];
            const auto& mem = members[g];
            const float* pa = input_data + a_idx * cols;
            float safe_euclid_cap = use_safe_cap
                                        ? (opts.label_safe_radius * point_margins[a_idx])
                                        : std::numeric_limits<float>::max();

            std::vector<float> mean_feat(cols, 0.0f);
            size_t core_cnt = 0;
            for (size_t m_idx : mem) {
                bool in_conf_core = (D_conf[a_idx * rows + m_idx] <= best_eps * 1.25f || m_idx == a_idx);
                if (!in_conf_core) continue;

                if (use_safe_cap && m_idx != a_idx) {
                    float d_euclid = compute_euclidean_distance(pa, input_data + m_idx * cols, cols);
                    if (d_euclid > safe_euclid_cap) continue;
                }

                const float* pm = input_data + m_idx * cols;
                for (size_t c = 0; c < cols; ++c) {
                    mean_feat[c] += pm[c];
                }
                core_cnt++;
            }
            if (core_cnt == 0) {
                for (size_t c = 0; c < cols; ++c) mean_feat[c] = pa[c];
                core_cnt = 1;
            } else {
                float inv_w = 1.0f / static_cast<float>(core_cnt);
                for (size_t c = 0; c < cols; ++c) {
                    mean_feat[c] *= inv_w;
                }
            }
            float q_err_sum = 0.0f;
            for (size_t m_idx : mem) {
                q_err_sum += compute_euclidean_distance(input_data + m_idx * cols, mean_feat.data(), cols);
            }
            std::vector<float> anc_feat(pa, pa + cols);
            float sc = point_scales ? point_scales[a_idx] : 1.0f;
            result[g] = {
                std::move(mean_feat), std::move(anc_feat),
                static_cast<float>(mem.size()), sc, a_idx, q_err_sum
            };
        }

        return result;
    }

    // المسار السريع المعتمد على دلاء LSH للبيانات العملاقة جداً (strategy='fast')
    int total_threads = omp_get_max_threads();
    if (auto_tune_enabled) {
        auto_tune_params(input_data, rows, cols, opts.random_seed);
    }

    std::vector<int> point_hashes(rows);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(rows); ++i) {
        const float* point_ptr = input_data + (static_cast<size_t>(i) * cols);
        point_hashes[i] = compute_lsh_hash(point_ptr, cols);
    }

    std::unordered_map<int, std::vector<size_t>> buckets;
    buckets.reserve(rows / 2);
    for (size_t i = 0; i < rows; ++i) {
        buckets[point_hashes[i]].push_back(i);
    }

    std::vector<std::pair<int, std::vector<size_t>>> sorted_buckets;
    sorted_buckets.reserve(buckets.size());
    for (auto& kv : buckets) {
        sorted_buckets.emplace_back(kv.first, std::move(kv.second));
    }
    std::sort(sorted_buckets.begin(), sorted_buckets.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    std::vector<std::vector<CompressedPoint>> bucket_outputs(sorted_buckets.size());

    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < static_cast<int>(sorted_buckets.size()); ++b) {
        const auto& point_indices = sorted_buckets[b].second;
        std::vector<CompressedPoint> bucket_reps;

        for (size_t idx : point_indices) {
            const float* current_point = input_data + (idx * cols);
            float s_cur = point_scales ? point_scales[idx] : 1.0f;
            bool merged = false;

            for (auto& rep : bucket_reps) {
                float eff_eps = epsilon * std::min(s_cur, rep.scale);
                if (opts.label_safe_radius > 0.0f && point_margins != nullptr) {
                    eff_eps = std::min(eff_eps, opts.label_safe_radius * point_margins[rep.anchor_index]);
                }
                float dist = compute_euclidean_distance(current_point, rep.anchor.data(), cols);
                if (dist <= eff_eps) {
                    merge_into(rep, current_point, 1.0f, cols);
                    merged = true;
                    break;
                }
            }

            if (!merged) {
                std::vector<float> feat(current_point, current_point + cols);
                bucket_reps.push_back({feat, feat, 1.0f, s_cur, idx});
            }
        }
        bucket_outputs[b] = std::move(bucket_reps);
    }

    (void)total_threads;
    std::vector<CompressedPoint> compressed_dataset;
    compressed_dataset.reserve(rows / 4);
    for (auto& local_list : bucket_outputs) {
        for (auto& pt : local_list) {
            compressed_dataset.push_back(std::move(pt));
        }
    }

    std::stable_sort(compressed_dataset.begin(), compressed_dataset.end(),
                     [](const CompressedPoint& a, const CompressedPoint& b) {
                         if (a.weight != b.weight) return a.weight > b.weight;
                         return a.scale > b.scale;
                     });

    {
        std::vector<CompressedPoint> merged_dataset;
        merged_dataset.reserve(compressed_dataset.size());
        std::vector<bool> consumed(compressed_dataset.size(), false);

        for (size_t i = 0; i < compressed_dataset.size(); ++i) {
            if (consumed[i]) continue;
            CompressedPoint representative = std::move(compressed_dataset[i]);

            for (size_t j = i + 1; j < compressed_dataset.size(); ++j) {
                if (consumed[j]) continue;
                float eff_eps = epsilon * std::min(representative.scale, compressed_dataset[j].scale);
                if (opts.label_safe_radius > 0.0f && point_margins != nullptr) {
                    eff_eps = std::min(eff_eps, opts.label_safe_radius * point_margins[representative.anchor_index]);
                }
                float dist = compute_euclidean_distance(
                    representative.anchor.data(),
                    compressed_dataset[j].anchor.data(),
                    cols
                );
                if (dist <= eff_eps) {
                    merge_into(representative, compressed_dataset[j].features.data(),
                               compressed_dataset[j].weight, cols);
                    consumed[j] = true;
                }
            }
            merged_dataset.push_back(std::move(representative));
        }
        compressed_dataset = std::move(merged_dataset);
    }

    return compressed_dataset;
}
