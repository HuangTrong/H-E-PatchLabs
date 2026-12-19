/**
 * spatial_index_bind.cpp — pybind11 Shim for QuadTree spatial index
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "spatial_index.h"
#include "binding_contract.h" // MỚI
#include <mutex>

namespace py = pybind11;

namespace {

constexpr int CPP_API_VERSION = 1;
const char* BUILD_INFO = "pipeline_spatial_index v1.0";

}  // namespace

class QuadTreeWrapper {
public:
    QuadTreeWrapper(int64_t width, int64_t height, int max_depth = 6)
        : tree_(width, height, max_depth) {
        if (width <= 0 || height <= 0 || max_depth < 0 || max_depth > 30)
            throw py::value_error("positive dimensions and depth in [0,30] required");
        contract::checked_size({width, height}, sizeof(uint8_t));
    }

    void build_from_mask(py::array input) {
        auto mask = contract::checked_array<uint8_t>(input, 2, "mask"); // SỬA
        auto buf = mask.request();
        if (buf.ndim != 2) {
            throw py::value_error("mask must be 2D");
        }

        py::gil_scoped_release release;
        std::lock_guard<std::mutex> guard(mutex_); // MỚI: also serialize same-object calls
        tree_.build_from_mask(
            static_cast<const uint8_t*>(buf.ptr),
            buf.shape[1],
            buf.shape[0]
        );
    }

    void build_from_coords(
        py::array x_input,
        py::array y_input
    ) {
        auto x = contract::checked_array<float>(x_input, 1, "x"); // MỚI
        auto y = contract::checked_array<float>(y_input, 1, "y");
        auto x_buf = x.request();
        auto y_buf = y.request();

        if (x_buf.shape != y_buf.shape) {
            throw py::value_error("x and y must have same shape");
        }

        py::gil_scoped_release release;
        std::lock_guard<std::mutex> guard(mutex_);
        tree_.build_from_coords(
            static_cast<const float*>(x_buf.ptr),
            static_cast<const float*>(y_buf.ptr),
            x_buf.shape[0]
        );
    }

    py::list get_tissue_tiles(int64_t tile_size, float min_ratio) {
        if (tile_size <= 0) throw py::value_error("tile_size must be positive");
        std::unique_ptr<std::vector<pipeline::TileBBox>> result;
        { // SỬA: restore GIL before constructing Python lists/dicts.
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(mutex_);
            result.reset(tree_.get_tissue_tiles(tile_size, min_ratio));
        }

        py::list tiles;
        for (const auto& bbox : *result) {
            py::dict d;
            d["x0"] = bbox.x0;
            d["y0"] = bbox.y0;
            d["x1"] = bbox.x1;
            d["y1"] = bbox.y1;
            d["tissue_ratio"] = bbox.tissue_ratio;
            tiles.append(d);
        }
        return tiles;
    }

    bool has_tissue(int64_t x0, int64_t y0, int64_t x1, int64_t y1, float min_ratio) {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> guard(mutex_);
        return tree_.has_tissue(x0, y0, x1, y1, min_ratio);
    }

private:
    std::mutex mutex_; // MỚI
    pipeline::QuadTree tree_;
};

// MỚI (P20): validation precedes contiguous copies/allocation; immutable core SAT.
class GridCandidatesWrapper {
    std::mutex mutex_;
    std::unique_ptr<pipeline::GridCandidates> cursor_;
public:
    GridCandidatesWrapper(py::array input, int64_t rows, int64_t cols, int64_t size,
                          double dx, double dy, int64_t leaf, int64_t band) {
        if (!input.dtype().is(py::dtype::of<int64_t>()) || input.ndim() != 2)
            throw py::value_error("SAT must be a 2D int64 array");
        pipeline::GridCandidates::validate_shape(input.shape(0), input.shape(1),
                                                 rows, cols, size, dx, dy, leaf, band);
        auto sat = contract::checked_array<int64_t>(input, 2, "SAT");
        // Snapshot under the GIL; callers must not mutate input concurrently.
        cursor_ = std::make_unique<pipeline::GridCandidates>(sat.data(), sat.shape(0),
            sat.shape(1), rows, cols, size, dx, dy, leaf, band);
    }
    py::array next_page(int64_t capacity) {
        std::unique_ptr<std::vector<int64_t>> data;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> guard(mutex_);
            data = std::make_unique<std::vector<int64_t>>(cursor_->next_page(capacity));
        }
        const auto count = static_cast<int64_t>(data->size()/2);
        return contract::owned_array<int64_t>(std::move(data), {count, 2});
    }
};

PYBIND11_MODULE(pipeline_spatial_index, m) {
    contract::metadata(m); // MỚI
    m.doc() = "QuadTree spatial index for tissue-aware pruning (Core/Shim arch)";

    m.attr("cpp_api_version") = CPP_API_VERSION;
    m.attr("build_info") = BUILD_INFO;

    // MỚI: separate capability; legacy heuristic QuadTree remains quarantined.
    py::class_<GridCandidatesWrapper>(m, "GridCandidates")
        .def(py::init<py::array,int64_t,int64_t,int64_t,double,double,int64_t,int64_t>(),
             py::arg("sat"), py::arg("rows"), py::arg("cols"), py::arg("size"),
             py::arg("dx"), py::arg("dy"), py::arg("leaf_cells")=16, py::arg("band_rows")=64)
        .def("next_page", &GridCandidatesWrapper::next_page, py::arg("capacity")=4096);

    py::class_<QuadTreeWrapper>(m, "QuadTree")
        .def(py::init<int64_t, int64_t, int>(),
              "Construct QuadTree.\n\n"
              "Args:\n"
              "  width, height: image dimensions\n"
              "  max_depth: maximum tree depth (default 6)",
              py::arg("width"), py::arg("height"), py::arg("max_depth") = 6)

        .def("build_from_mask", &QuadTreeWrapper::build_from_mask,
              "Build from tissue mask.\n\n"
              "Args:\n"
              "  mask: 2D uint8 array (0=background, >0=tissue)",
              py::arg("mask"))

        .def("build_from_coords", &QuadTreeWrapper::build_from_coords,
              "Build from point coordinates.\n\n"
              "Args:\n"
              "  x, y: coordinate arrays",
              py::arg("x"), py::arg("y"))

        .def("get_tissue_tiles", &QuadTreeWrapper::get_tissue_tiles,
              "Get tiles with tissue_ratio >= min_ratio.\n\n"
              "Returns:\n"
              "  list of dicts with x0, y0, x1, y1, tissue_ratio",
              py::arg("tile_size"), py::arg("min_ratio") = 0.05f)

        .def("has_tissue", &QuadTreeWrapper::has_tissue,
              "Check if region has tissue above threshold",
              py::arg("x0"), py::arg("y0"), py::arg("x1"), py::arg("y1"),
              py::arg("min_ratio") = 0.05f);
}
