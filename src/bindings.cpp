#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "compressor.hpp"

namespace py = pybind11;

PYBIND11_MODULE(fast_compressor_core, m) {
    m.doc() = "High-Performance Data Compression Engine (NawaCoreset V2.1) built in C++ using Conformal Anchored Coresets, Multi-Landmark Boundary Margins, and LSH";
    m.attr("__version__") = "2.1.0";

    py::class_<FastCompressor>(m, "FastCompressor")
        .def(py::init([](float epsilon, int bands, int mapped_dim, const std::string& strategy) {
            if (epsilon <= 0.0f)
                throw std::invalid_argument("epsilon must be positive (got " + std::to_string(epsilon) + ")");
            if (bands <= 0)
                throw std::invalid_argument("bands must be positive (got " + std::to_string(bands) + ")");
            if (mapped_dim <= 0)
                throw std::invalid_argument("mapped_dim must be positive (got " + std::to_string(mapped_dim) + ")");
            if (strategy != "fast" && strategy != "exact")
                throw std::invalid_argument("strategy must be 'fast' or 'exact' (got '" + strategy + "')");
            bool best_match = (strategy == "exact");
            return new FastCompressor(epsilon, bands, mapped_dim, best_match);
        }),
             py::arg("epsilon"),
             py::arg("bands"),
             py::arg("mapped_dim") = 256,
             py::arg("strategy") = "fast")
        .def_static("auto_tune", [](float alpha, int target_bucket_size, const std::string& strategy) {
            if (alpha <= 0.0f)
                throw std::invalid_argument("alpha must be positive (got " + std::to_string(alpha) + ")");
            if (target_bucket_size <= 0)
                throw std::invalid_argument("target_bucket_size must be positive (got " + std::to_string(target_bucket_size) + ")");
            if (strategy != "fast" && strategy != "exact")
                throw std::invalid_argument("strategy must be 'fast' or 'exact' (got '" + strategy + "')");
            bool best_match = (strategy == "exact");
            return FastCompressor(alpha, target_bucket_size, true, best_match);
        }, py::arg("alpha") = 1.5f, py::arg("target_bucket_size") = 64,
           py::arg("strategy") = "exact",
           "Create an auto-tuning compressor. strategy='fast' (First-Match LSH) or 'exact' (Conformal Anchored Cover)")
        .def_static("compute_boundary_scales", [](
            py::array_t<float, py::array::c_style | py::array::forcecast> data,
            py::array_t<int, py::array::c_style | py::array::forcecast> labels,
            float min_scale,
            size_t max_ref_points
        ) {
            auto d_buf = data.request();
            auto l_buf = labels.request();
            if (d_buf.ndim != 2) {
                throw std::runtime_error("data must be a 2D NumPy array!");
            }
            if (l_buf.ndim != 1 || l_buf.shape[0] != d_buf.shape[0]) {
                throw std::runtime_error("labels must be a 1D array matching data rows!");
            }
            size_t rows = static_cast<size_t>(d_buf.shape[0]);
            size_t cols = static_cast<size_t>(d_buf.shape[1]);
            const float* d_ptr = static_cast<const float*>(d_buf.ptr);
            const int* l_ptr = static_cast<const int*>(l_buf.ptr);

            std::vector<float> scales;
            {
                py::gil_scoped_release release;
                scales = FastCompressor::compute_boundary_scales(
                    d_ptr, l_ptr, rows, cols, min_scale, max_ref_points
                );
            }
            py::array_t<float> out_scales({static_cast<py::ssize_t>(rows)});
            auto s_buf = out_scales.mutable_unchecked<1>();
            for (size_t i = 0; i < rows; ++i) {
                s_buf(i) = scales[i];
            }
            return out_scales;
        }, py::arg("data"), py::arg("labels"),
           py::arg("min_scale") = 0.1f, py::arg("max_ref_points") = 4096,
           "V2.0-compatible boundary protection scales s_i in [min_scale, 1.0] using OpenMP")
        .def_static("compute_boundary_scales_ex", [](
            py::array_t<float, py::array::c_style | py::array::forcecast> data,
            py::array_t<int, py::array::c_style | py::array::forcecast> labels,
            float min_scale,
            size_t max_ref_points,
            size_t num_landmarks,
            float scale_power,
            uint32_t seed
        ) {
            auto d_buf = data.request();
            auto l_buf = labels.request();
            if (d_buf.ndim != 2) {
                throw std::runtime_error("data must be a 2D NumPy array!");
            }
            if (l_buf.ndim != 1 || l_buf.shape[0] != d_buf.shape[0]) {
                throw std::runtime_error("labels must be a 1D array matching data rows!");
            }
            size_t rows = static_cast<size_t>(d_buf.shape[0]);
            size_t cols = static_cast<size_t>(d_buf.shape[1]);
            const float* d_ptr = static_cast<const float*>(d_buf.ptr);
            const int* l_ptr = static_cast<const int*>(l_buf.ptr);

            BoundaryScaleResult res;
            {
                py::gil_scoped_release release;
                res = FastCompressor::compute_boundary_scales_ex(
                    d_ptr, l_ptr, rows, cols, min_scale, max_ref_points,
                    num_landmarks, scale_power, seed
                );
            }
            py::array_t<float> out_scales({static_cast<py::ssize_t>(rows)});
            py::array_t<float> out_margins({static_cast<py::ssize_t>(rows)});
            auto s_buf = out_scales.mutable_unchecked<1>();
            auto m_buf = out_margins.mutable_unchecked<1>();
            for (size_t i = 0; i < rows; ++i) {
                s_buf(i) = res.scales[i];
                m_buf(i) = res.margins[i];
            }
            return py::make_tuple(out_scales, out_margins);
        }, py::arg("data"), py::arg("labels"),
           py::arg("min_scale") = 0.1f,
           py::arg("max_ref_points") = 4096,
           py::arg("num_landmarks") = 16,
           py::arg("scale_power") = 2.0f,
           py::arg("seed") = 42,
           "Compute (scales, margins) using Multi-Landmark Farthest-Point Sampling and configurable scale_power")
        .def_property_readonly("tuned_epsilon", &FastCompressor::get_epsilon,
            "Current epsilon value (computed automatically in auto-tune mode)")
        .def_property_readonly("tuned_bands", &FastCompressor::get_num_bands,
            "Current number of LSH bands (computed automatically in auto-tune mode)")
        .def_property_readonly("strategy", [](const FastCompressor& self) {
            return self.get_best_match() ? "exact" : "fast";
        }, "Current merging strategy: 'fast' (First-Match) or 'exact' (Best-Match)")
        .def("compress", [](
            FastCompressor &self,
            py::array_t<float, py::array::c_style | py::array::forcecast> input,
            py::object scales_obj
        ) {
            auto buf = input.request();
            if (buf.ndim != 2) {
                throw std::runtime_error("Input array must be a 2D NumPy array!");
            }

            size_t rows = static_cast<size_t>(buf.shape[0]);
            size_t cols = static_cast<size_t>(buf.shape[1]);

            if (rows == 0 || cols == 0) {
                py::array_t<float> empty_features(std::vector<ssize_t>{0, static_cast<ssize_t>(cols)});
                py::array_t<float> empty_weights(std::vector<ssize_t>{0});
                return py::make_tuple(empty_features, empty_weights);
            }

            const float* ptr = static_cast<const float*>(buf.ptr);
            const float* scales_ptr = nullptr;
            py::array_t<float, py::array::c_style | py::array::forcecast> scales_arr;

            if (!scales_obj.is_none()) {
                scales_arr = scales_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
                auto s_buf = scales_arr.request();
                if (s_buf.ndim != 1 || static_cast<size_t>(s_buf.shape[0]) != rows) {
                    throw std::runtime_error("scales must be a 1D array of length equal to input rows!");
                }
                scales_ptr = static_cast<const float*>(s_buf.ptr);
            }

            std::vector<CompressedPoint> result;
            {
                py::gil_scoped_release release;
                result = self.compress_data(ptr, rows, cols, scales_ptr);
            }

            size_t num_out_points = result.size();
            size_t out_dim = result.empty() ? cols : result[0].features.size();

            py::array_t<float> features_array({static_cast<py::ssize_t>(num_out_points), static_cast<py::ssize_t>(out_dim)});
            py::array_t<float> weights_array({static_cast<py::ssize_t>(num_out_points)});

            auto feat_buf = features_array.mutable_unchecked<2>();
            auto weight_buf = weights_array.mutable_unchecked<1>();

            for (size_t i = 0; i < num_out_points; ++i) {
                weight_buf(i) = result[i].weight;
                for (size_t d = 0; d < out_dim; ++d) {
                    feat_buf(i, d) = result[i].features[d];
                }
            }

            return py::make_tuple(features_array, weights_array);
        }, py::arg("input"), py::arg("scales") = py::none(),
           "V2.0-compatible compress returning (compressed_features, weights)")
        .def("compress_detailed", [](
            FastCompressor &self,
            py::array_t<float, py::array::c_style | py::array::forcecast> input,
            py::object scales_obj,
            py::object margins_obj,
            float label_safe_radius,
            bool principal_projection,
            bool post_block_merge,
            bool anchor_only_scale,
            size_t target_k,
            uint32_t seed
        ) {
            auto buf = input.request();
            if (buf.ndim != 2) {
                throw std::runtime_error("Input array must be a 2D NumPy array!");
            }

            size_t rows = static_cast<size_t>(buf.shape[0]);
            size_t cols = static_cast<size_t>(buf.shape[1]);

            if (rows == 0 || cols == 0) {
                py::dict out;
                out["centroids"] = py::array_t<float>(std::vector<ssize_t>{0, static_cast<ssize_t>(cols)});
                out["anchors"] = py::array_t<float>(std::vector<ssize_t>{0, static_cast<ssize_t>(cols)});
                out["weights"] = py::array_t<float>(std::vector<ssize_t>{0});
                out["scales"] = py::array_t<float>(std::vector<ssize_t>{0});
                out["anchor_indices"] = py::array_t<int64_t>(std::vector<ssize_t>{0});
                out["quant_error_sums"] = py::array_t<float>(std::vector<ssize_t>{0});
                return out;
            }

            const float* ptr = static_cast<const float*>(buf.ptr);
            const float* scales_ptr = nullptr;
            const float* margins_ptr = nullptr;
            py::array_t<float, py::array::c_style | py::array::forcecast> scales_arr;
            py::array_t<float, py::array::c_style | py::array::forcecast> margins_arr;

            if (!scales_obj.is_none()) {
                scales_arr = scales_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
                auto s_buf = scales_arr.request();
                if (s_buf.ndim != 1 || static_cast<size_t>(s_buf.shape[0]) != rows) {
                    throw std::runtime_error("scales must be a 1D array of length equal to input rows!");
                }
                scales_ptr = static_cast<const float*>(s_buf.ptr);
            }

            if (!margins_obj.is_none()) {
                margins_arr = margins_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
                auto m_buf = margins_arr.request();
                if (m_buf.ndim != 1 || static_cast<size_t>(m_buf.shape[0]) != rows) {
                    throw std::runtime_error("margins must be a 1D array of length equal to input rows!");
                }
                margins_ptr = static_cast<const float*>(m_buf.ptr);
            }

            CompressOptions opts;
            opts.label_safe_radius = label_safe_radius;
            opts.principal_projection = principal_projection;
            opts.post_block_merge = post_block_merge;
            opts.anchor_only_scale = anchor_only_scale;
            opts.explicit_target_k = target_k;
            opts.random_seed = seed;

            std::vector<CompressedPoint> result;
            {
                py::gil_scoped_release release;
                result = self.compress_data(ptr, rows, cols, scales_ptr, margins_ptr, opts);
            }

            size_t num_out = result.size();
            size_t out_dim = result.empty() ? cols : result[0].features.size();
            py::ssize_t s_out = static_cast<py::ssize_t>(num_out);
            py::ssize_t s_dim = static_cast<py::ssize_t>(out_dim);

            py::array_t<float> centroids({s_out, s_dim});
            py::array_t<float> anchors({s_out, s_dim});
            py::array_t<float> weights({s_out});
            py::array_t<float> scales_out({s_out});
            py::array_t<int64_t> anchor_indices({s_out});
            py::array_t<float> quant_sums({s_out});

            auto c_buf = centroids.mutable_unchecked<2>();
            auto a_buf = anchors.mutable_unchecked<2>();
            auto w_buf = weights.mutable_unchecked<1>();
            auto sc_buf = scales_out.mutable_unchecked<1>();
            auto idx_buf = anchor_indices.mutable_unchecked<1>();
            auto q_buf = quant_sums.mutable_unchecked<1>();

            for (size_t i = 0; i < num_out; ++i) {
                w_buf(i) = result[i].weight;
                sc_buf(i) = result[i].scale;
                idx_buf(i) = static_cast<int64_t>(result[i].anchor_index);
                q_buf(i) = result[i].quant_error_sum;
                for (size_t d = 0; d < out_dim; ++d) {
                    c_buf(i, d) = result[i].features[d];
                    a_buf(i, d) = result[i].anchor[d];
                }
            }

            py::dict out;
            out["centroids"] = centroids;
            out["anchors"] = anchors;
            out["weights"] = weights;
            out["scales"] = scales_out;
            out["anchor_indices"] = anchor_indices;
            out["quant_error_sums"] = quant_sums;
            return out;
        }, py::arg("input"),
           py::arg("scales") = py::none(),
           py::arg("margins") = py::none(),
           py::arg("label_safe_radius") = 0.0f,
           py::arg("principal_projection") = false,
           py::arg("post_block_merge") = false,
           py::arg("anchor_only_scale") = false,
           py::arg("target_k") = 0,
           py::arg("seed") = 42,
           "V2.1 detailed compression returning dict of centroids, anchors, weights, scales, anchor_indices, quant_error_sums");
}
