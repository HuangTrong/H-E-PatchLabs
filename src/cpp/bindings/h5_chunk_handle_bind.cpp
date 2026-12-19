/**
 * h5_chunk_handle_bind.cpp — pybind11 Shim for HDF5 chunk reader
 *
 * ARCHITECTURE: Shim layer (pybind11 only).
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "binding_contract.h" // MỚI

#ifdef H5_USE_HDF5
#include "h5_chunk_handle.h"
#endif

namespace py = pybind11;

namespace {

constexpr int CPP_API_VERSION = 1;
const char* BUILD_INFO = "pipeline_hdf5_stream v1.0";

}  // namespace

#ifdef H5_USE_HDF5

// MỚI: Serialize all native HDF5 I/O with h5py's process-wide library lock.
// Each call owns fresh handles; there is no cross-thread/process handle sharing.
class H5Lock {
    py::object lock_;
    H5E_auto2_t errors_ = nullptr;
    void* error_context_ = nullptr;
public:
    H5Lock():lock_(py::module_::import("h5py._objects").attr("phil")) {
        lock_.attr("__enter__")();
        H5Eget_auto2(H5E_DEFAULT,&errors_,&error_context_);
        H5Eset_auto2(H5E_DEFAULT,nullptr,nullptr); // no raw path/identifier diagnostics
    }
    ~H5Lock() {
        H5Eset_auto2(H5E_DEFAULT,errors_,error_context_);
        lock_.attr("__exit__")(py::none(),py::none(),py::none());
    }
};
std::string validated_path(const std::string& path) {
    return py::module_::import("src.utils.h5_chunk_adapter").attr("validated_path")(path).cast<std::string>();
}

py::dict read_aligned_chunk(const std::string& path,int64_t start,int64_t stop,
                           bool include_features,int64_t budget_bytes,int64_t live_bytes) {
    if (start<0 || stop<start) throw py::value_error("invalid row range");
    if (budget_bytes<=0 || live_bytes<0) throw py::value_error("invalid memory budget");
    if (live_bytes>budget_bytes || budget_bytes-live_bytes<8*1024*1024)
        throw std::length_error("TaskTooLarge: metadata reserve exceeds hard budget");
    auto source=validated_path(path);
    // SỬA: source is canonical for safety; synthesized IDs keep Python's caller stem.
    const auto stem=py::module_::import("pathlib").attr("Path")(path).attr("stem").cast<std::string>();
    pipeline::ShapeInfo shape;
    pipeline::AlignedChunk chunk;
    {
        H5Lock lock;
        py::gil_scoped_release release;
        pipeline::H5ChunkHandle handle(source.c_str(),"features",stem.c_str());
        shape=handle.probe_shape();
        chunk=handle.read_aligned_chunk(start,stop,include_features,budget_bytes,live_bytes);
    }
    py::dict result;
    auto n=stop-start;
    if (include_features) result["features"]=contract::owned_array(
        std::make_unique<std::vector<float>>(std::move(chunk.features)),{n,shape.dim});
    result["x"]=contract::owned_array(std::make_unique<std::vector<float>>(std::move(chunk.x)),{n});
    result["y"]=contract::owned_array(std::make_unique<std::vector<float>>(std::move(chunk.y)),{n});
    result["coords"]=contract::owned_array(std::make_unique<std::vector<int64_t>>(std::move(chunk.coords)),{n,2});
    py::list ids; py::set unique;
    for (const auto& value:chunk.patch_id) {
        py::str id(value); // strict UTF-8 decode; never byte truncation
        if (unique.contains(id)) throw py::value_error("duplicate patch_id in row range");
        unique.add(id); ids.append(id);
    }
    result["patch_id"]=ids; result["start"]=start; result["stop"]=stop;
    return result;
}

int64_t estimate_chunk_bytes(const std::string& path,int64_t start,int64_t stop,bool include_features) {
    auto source=validated_path(path);
    H5Lock lock;
    py::gil_scoped_release release;
    pipeline::H5ChunkHandle handle(source.c_str());
    return handle.estimate_chunk_bytes(start,stop,include_features);
}

/**
 * Probe HDF5 shape (metadata only, no data read).
 */
py::dict probe_h5_shape(const std::string& path, const std::string& dataset = "features") {
    if (path.empty()) {
        throw py::value_error("Empty path");
    }

    auto source=validated_path(path);
    try {
        pipeline::ShapeInfo info;
        {
            H5Lock lock;
            py::gil_scoped_release release;
            pipeline::H5ChunkHandle handle(source.c_str(), dataset.c_str());
            info = handle.probe_shape();
        }

        py::dict result;
        result["n_rows"] = info.n_rows;
        result["dim"] = info.dim;
        result["has_coords"] = info.has_coords;
        result["has_xy"] = info.has_xy;
        result["has_patch_id"] = info.has_patch_id;
        return result;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to probe HDF5: ") + e.what());
    }
}

#endif  // H5_USE_HDF5

PYBIND11_MODULE(pipeline_hdf5_stream, m) {
    // SỬA (P17/P18/P19 review F1): module-local translator (was global; it changed the
    // exception type of other native modules depending on import order).
    py::register_local_exception<std::length_error>(m, "TaskTooLarge", PyExc_MemoryError);
    contract::metadata(m); // MỚI
    m.doc() = "HDF5 chunk reader (Core/Shim architecture)";

    m.attr("cpp_api_version") = CPP_API_VERSION;
    m.attr("build_info") = BUILD_INFO;
    m.attr("available") = false;  // Set true in C++ if HDF5 found

#ifdef H5_USE_HDF5
    m.attr("available") = true;

    m.def("read_aligned_chunk", &read_aligned_chunk,
          "Read an aligned chunk from HDF5 file.\n\n"
          "Returns dict with keys: features, x, y, coords, patch_id, start, stop",
          py::arg("path"), py::arg("start").noconvert(), py::arg("stop").noconvert(),
          py::kw_only(), py::arg("include_features").noconvert()=true,
          py::arg("budget_bytes").noconvert()=64*1024*1024, py::arg("live_bytes").noconvert()=0);

    m.def("estimate_chunk_bytes", &estimate_chunk_bytes, py::arg("path"), py::arg("start").noconvert(),
          py::arg("stop").noconvert(), py::arg("include_features").noconvert()=true);
    m.def("runtime_info", [] {
        H5Lock lock; unsigned major=0,minor=0,release=0; bool safe=false;
        H5get_libversion(&major,&minor,&release); H5is_library_threadsafe(&safe);
        py::dict info; info["hdf5_version"]=py::make_tuple(major,minor,release);
        info["library_threadsafe"]=safe; info["handle_policy"]="one call, serialized with h5py phil";
        info["file_mode"]="read-only; locking not overridden"; return info;
    });

    m.def("probe_h5_shape", &probe_h5_shape,
          "Probe HDF5 shape without reading data",
          py::arg("path"),
          py::arg("dataset") = "features");
#else
    m.attr("available") = false;

    m.def("read_aligned_chunk", [](const std::string&, int64_t, int64_t) {
        throw std::runtime_error("HDF5 support not compiled in");
    }, "HDF5 support not compiled in");

    m.def("probe_h5_shape", [](const std::string&, const std::string&) {
        throw std::runtime_error("HDF5 support not compiled in");
    }, "HDF5 support not compiled in");
#endif
}
