/**
 * wsi_tile_bind.cpp — pybind11 Shim for WSI tile reader
 *
 * ARCHITECTURE: Shim layer (pybind11 only).
 *
 * PREFETCH RULES (§1.6, §2 Module 4):
 *   • prefetch_tiles is SYNCHRONOUS BOUNDED BATCH
 *   • No background thread, no unbounded queue
 *   • Shim validates len(keys) <= max_batch BEFORE calling Core
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "binding_contract.h" // MỚI
#include "wsi_tile.h"

#ifdef OSL_USE_OPENSLIDE
#include "wsi_tile.h"
#endif

namespace py = pybind11;

namespace {

constexpr int CPP_API_VERSION = 1;
const char* BUILD_INFO = "pipeline_wsi_tile v1.0";

}  // namespace

#ifdef OSL_USE_OPENSLIDE

/**
 * Read a tile from WSI.
 *
 * @param path  WSI file path.
 * @param level  Pyramid level.
 * @param x, y  Top-left coordinates.
 * @param w, h  Tile dimensions.
 * @return numpy array [h, w, 3] uint8 RGB.
 */
py::array_t<uint8_t> read_tile(
    const std::string& path,
    int32_t level,
    int64_t x, int64_t y, int64_t w, int64_t h
) {
    // SHIM: Validate in GIL
    if (path.empty() || path.find('\0') != std::string::npos) {
        throw py::value_error("Empty path");
    }
    if (w <= 0 || h <= 0) {
        throw py::value_error("Tile dimensions must be positive");
    }

    // SỬA: Preserve int64 origins; validate bytes before releasing GIL.
    contract::checked_size({h, w, 3}, sizeof(uint8_t));
    std::unique_ptr<std::vector<uint8_t>> result;
    {
        py::gil_scoped_release release;
        result = pipeline::WsiTileCache::instance().read_tile(path.c_str(), level, x, y, w, h);
    }
    return contract::owned_array(std::move(result), {h, w, 3});
}

/**
 * Synchronous bounded batch prefetch.
 *
 * IMPORTANT: This is NOT a background queue.
 * @see §1.6, §2 Module 4
 */
int prefetch_tiles(py::sequence input, int max_batch) {
    // SHIM: Validate in GIL
    if (max_batch <= 0 || max_batch > 64 || py::len(input) > static_cast<size_t>(max_batch))
        throw py::value_error("Split prefetch into batches of at most 64 tiles");
    // MỚI: Bound before converting Python inputs into a C++ vector.
    std::vector<pipeline::TileKey> keys;
    for (auto value : input) {
        if (py::isinstance<py::dict>(value)) {
            auto d = py::reinterpret_borrow<py::dict>(value);
            keys.push_back({py::cast<std::string>(d["path"]), py::cast<int32_t>(d["level"]),
                py::cast<int64_t>(d["x"]), py::cast<int64_t>(d["y"]),
                py::cast<int64_t>(d["w"]), py::cast<int64_t>(d["h"])});
        } else { keys.push_back(py::cast<pipeline::TileKey>(value)); }
        if (keys.back().path.find('\0') != std::string::npos)
            throw py::value_error("Embedded NUL in slide path");
    }

    py::gil_scoped_release release;

    try {
        return pipeline::WsiTileCache::instance().prefetch_tiles(
            keys.data(),
            static_cast<int>(keys.size()),
            max_batch
        );
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Prefetch failed: ") + e.what());
    }
}

/**
 * Get slide dimensions.
 */
py::dict get_slide_dimensions(const std::string& path) {
    if (path.empty()) {
        throw py::value_error("Empty path");
    }

    try {
        pipeline::SlideDimensions dims;
        {
            py::gil_scoped_release release;
            dims = pipeline::WsiTileCache::instance().get_slide_dimensions(path.c_str());
        }

        py::dict result;
        result["width"] = dims.width;
        result["height"] = dims.height;
        result["n_levels"] = dims.n_levels;
        return result;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to get dimensions: ") + e.what());
    }
}

/**
 * Set LRU cache budget.
 */
void set_cache_budget_mb(int mb) {
    if (mb < 0) {
        throw py::value_error("Cache budget must be nonnegative");
    }
    pipeline::WsiTileCache::instance().set_cache_budget(
        static_cast<int64_t>(mb) * 1024 * 1024
    );
}

/**
 * Get cache info.
 */
py::dict get_cache_info() {
    int64_t hits, misses;
    pipeline::WsiTileCache::instance().get_stats(hits, misses);

    py::dict result;
    result["current_bytes"] = pipeline::WsiTileCache::instance().current_bytes();
    result["hits"] = hits;
    result["misses"] = misses;
    result["handles"] = pipeline::WsiTileCache::instance().handle_count();
    result["entries"] = pipeline::WsiTileCache::instance().entry_count();
    result["opens"] = pipeline::WsiTileCache::instance().open_count();
    return result;
}

#endif  // OSL_USE_OPENSLIDE

PYBIND11_MODULE(pipeline_wsi_tile, m) {
    contract::metadata(m); // MỚI
    m.doc() = "WSI tile reader with LRU cache (Core/Shim architecture)";

    m.attr("cpp_api_version") = CPP_API_VERSION;
    m.attr("build_info") = BUILD_INFO;
    m.attr("available") = false;

#ifdef OSL_USE_OPENSLIDE
    m.attr("available") = true;
    m.attr("openslide_version") = openslide_get_version();
    // MỚI: Context API owns one slide, all buffers and a bounded decoder cache.
    py::class_<pipeline::WsiTileCache>(m, "WsiReader")
        .def(py::init<std::string, int64_t, int64_t, int64_t, int64_t>(),
             py::arg("path"), py::arg("cache_bytes") = 16*1024*1024,
             py::arg("output_bytes") = 64*1024*1024,
             py::arg("scratch_bytes") = 8*1024*1024, py::arg("decoder_bytes") = 16*1024*1024)
        .def("read_tile", [](pipeline::WsiTileCache& self, int32_t level,
                           int64_t x, int64_t y, int64_t w, int64_t h) {
            contract::checked_size({h,w,3},1);
            std::unique_ptr<std::vector<uint8_t>> result;
            { py::gil_scoped_release release; result = self.read_region(level,x,y,w,h); }
            return contract::owned_array(std::move(result), {h,w,3});
        }, py::arg("level"), py::arg("x"), py::arg("y"), py::arg("w"), py::arg("h"))
        .def("close", &pipeline::WsiTileCache::close, py::call_guard<py::gil_scoped_release>())
        .def("clear_cache", &pipeline::WsiTileCache::clear_cache, py::call_guard<py::gil_scoped_release>())
        .def("set_cache_budget", &pipeline::WsiTileCache::set_cache_budget, py::call_guard<py::gil_scoped_release>())
        .def("cache_info", [](pipeline::WsiTileCache& self) {
            int64_t hits, misses; self.get_stats(hits,misses);
            py::dict d; d["current_bytes"]=self.current_bytes(); d["hits"]=hits; d["misses"]=misses;
            d["handles"]=self.handle_count(); d["entries"]=self.entry_count(); d["opens"]=self.open_count();
            return d;
        })
        .def("__enter__", [](pipeline::WsiTileCache& self) -> pipeline::WsiTileCache& { return self; }, py::return_value_policy::reference_internal)
        .def("__exit__", [](pipeline::WsiTileCache& self, py::object, py::object, py::object) {
            py::gil_scoped_release release; self.close();
        });
    m.def("_argb_to_rgb", [](py::handle input) {
        auto a = contract::checked_array<uint32_t>(input,1,"argb");
        if (a.size() > (64*1024*1024)/3) throw py::value_error("Converter budget exceeded");
        py::array_t<uint8_t> out({a.size(), py::ssize_t(3)});
        const auto* source = a.data();
        auto* destination = out.mutable_data();
        const size_t pixels = static_cast<size_t>(a.size());
        { py::gil_scoped_release release; pipeline::argb_to_rgb(source,destination,pixels); }
        return out;
    });
    m.def("close", [] { py::gil_scoped_release release; pipeline::WsiTileCache::instance().close(); });

    // TileKey struct binding
    py::class_<pipeline::TileKey>(m, "TileKey")
        .def(py::init<>())
        .def_readwrite("path", &pipeline::TileKey::path)
        .def_readwrite("level", &pipeline::TileKey::level)
        .def_readwrite("x", &pipeline::TileKey::x)
        .def_readwrite("y", &pipeline::TileKey::y)
        .def_readwrite("w", &pipeline::TileKey::w)
        .def_readwrite("h", &pipeline::TileKey::h);

    m.def("read_tile", &read_tile,
          "Read a tile from WSI.\n\n"
          "Returns: [h, w, 3] uint8 RGB",
          py::arg("path"), py::arg("level"),
          py::arg("x"), py::arg("y"), py::arg("w"), py::arg("h"));

    m.def("prefetch_tiles", &prefetch_tiles,
          "Synchronous bounded batch prefetch (no background thread).\n\n"
          "Returns: number of tiles successfully prefetched",
          py::arg("keys"), py::arg("max_batch") = 64);

    m.def("get_slide_dimensions", &get_slide_dimensions,
          "Get slide dimensions",
          py::arg("path"));

    m.def("set_cache_budget_mb", &set_cache_budget_mb,
          "Set LRU cache budget in MB",
          py::arg("mb"));

    m.def("get_cache_info", &get_cache_info,
          "Get cache statistics");
#else
    m.attr("available") = false;

    m.def("read_tile", [](const std::string&, int32_t, int32_t, int32_t, int32_t, int32_t) {
        throw std::runtime_error("OpenSlide support not compiled in");
    }, "OpenSlide not available");

    m.def("prefetch_tiles", [](const std::vector<pipeline::TileKey>&, int) {
        throw std::runtime_error("OpenSlide support not compiled in");
    }, "OpenSlide not available");

    m.def("get_slide_dimensions", [](const std::string&) {
        throw std::runtime_error("OpenSlide support not compiled in");
    }, "OpenSlide not available");

    m.def("set_cache_budget_mb", [](int) {
        throw std::runtime_error("OpenSlide support not compiled in");
    }, "OpenSlide not available");

    m.def("get_cache_info", []() {
        throw std::runtime_error("OpenSlide support not compiled in");
    }, "OpenSlide not available");
#endif
}
