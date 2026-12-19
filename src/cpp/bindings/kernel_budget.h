// MỚI (P21): admission before contiguous copies or native output allocation.
#pragma once
#include "binding_contract.h"
#include <new>

namespace kernel_budget {
constexpr int64_t default_bytes = 256LL * 1024 * 1024;
struct Budget {
    uint64_t remaining;
    explicit Budget(int64_t bytes) : remaining(0) {
        if (bytes <= 0) throw pybind11::value_error("budget_bytes must be positive");
        remaining = static_cast<uint64_t>(bytes);
    }
    void charge(uint64_t count, uint64_t width) {
        if (width && count > remaining / width) throw std::bad_alloc();
        remaining -= count * width;
    }
    template<class T> void input(pybind11::array a, int ndim, const char* name) {
        if (!a.dtype().is(pybind11::dtype::of<T>()))
            throw pybind11::type_error(std::string(name) + " has wrong dtype");
        if (a.ndim() != ndim)
            throw pybind11::value_error(std::string(name) + " has wrong rank");
        charge(static_cast<uint64_t>(a.size()), sizeof(T));
        if (!(a.flags() & pybind11::array::c_style) ||
            reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) != 0)
            charge(static_cast<uint64_t>(a.size()), sizeof(T));
    }
};
} // namespace kernel_budget
