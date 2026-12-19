// MỚI: Binding-only validation and owning arrays; no core math.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace contract {
namespace py = pybind11;
inline py::ssize_t checked_size(std::initializer_list<int64_t> shape, size_t itemsize) {
    const auto limit = static_cast<uint64_t>(std::numeric_limits<py::ssize_t>::max()) / itemsize;
    uint64_t size = 1;
    for (auto dimension : shape) {
        if (dimension < 0) throw py::value_error("negative shape");
        const auto d = static_cast<uint64_t>(dimension);
        if (d > limit || (d != 0 && size > limit / d))
            throw std::overflow_error("array size exceeds ssize_t byte capacity");
        size *= d;
    }
    return static_cast<py::ssize_t>(size);
}
template <typename T>
py::array_t<T, py::array::c_style> checked_array(py::handle input, int ndim, const char* name) {
    if (!py::isinstance<py::array>(input)) throw py::type_error(std::string(name) + " must be a numpy array");
    auto array = py::reinterpret_borrow<py::array>(input);
    if (!array.dtype().is(py::dtype::of<T>())) throw py::type_error(std::string(name) + " has wrong dtype");
    if (array.ndim() != ndim) throw py::value_error(std::string(name) + " has wrong rank");
    // Strided inputs may copy; dtype conversion is forbidden.
    auto contiguous = py::array_t<T, py::array::c_style>::ensure(array);
    if (!contiguous) throw py::value_error(std::string(name) + " cannot be made contiguous");
    // SỬA: C-contiguous arrays can still begin at an unaligned byte offset.
    if (reinterpret_cast<std::uintptr_t>(contiguous.data()) % alignof(T) != 0) {
        std::vector<py::ssize_t> dims(contiguous.shape(), contiguous.shape() + contiguous.ndim());
        py::array_t<T, py::array::c_style> aligned(dims);
        std::memcpy(aligned.mutable_data(), contiguous.data(), static_cast<size_t>(contiguous.nbytes()));
        return aligned;
    }
    return contiguous;
}
template <typename T>
py::array_t<T> owned_array(std::unique_ptr<std::vector<T>> data, std::initializer_list<int64_t> shape) {
    auto size = checked_size(shape, sizeof(T));
    if (!data || data->size() != static_cast<size_t>(size)) throw std::runtime_error("native buffer shape mismatch");
    std::vector<py::ssize_t> dims(shape.begin(), shape.end());
    if (size == 0) return py::array_t<T>(dims);
    auto* raw = data.get();
    py::capsule owner(raw, [](void* ptr) { delete static_cast<std::vector<T>*>(ptr); });
    data.release(); // capsule also owns cleanup if numpy construction throws
    return py::array_t<T>(dims, raw->data(), owner);
}
inline void metadata(py::module_& module) {
    module.attr("binding_contract_version") = 2;
#ifdef PIPELINE_PYTHON_ABI
    module.attr("python_abi") = PIPELINE_PYTHON_ABI;
#else
    module.attr("python_abi") = "unverified";
#endif
    module.attr("parity_verified") = false;
}
} // namespace contract
