#pragma once

/**
 * H5ChunkHandle.h — RAII HDF5 chunk reader
 *
 * ARCHITECTURE: Core layer (no pybind11).
 *
 * OWNERSHIP RULES (§1.10, §1.6):
 *   • Each H5ChunkHandle instance is owned by ONE worker/context.
 *   • NOT thread-safe; NOT shareable between threads/processes.
 *   • File is opened ONCE at construction, closed on destruction (even on throw).
 *
 * CHEAP INTERNAL PRECONDITIONS (§1.11):
 *   • Null pointer checks on construction.
 *   • Bounds validation (start < 0, stop < start, stop > n_rows).
 *   These are cheap guards to prevent UB; user-facing validation belongs in Shim.
 */

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef H5_USE_HDF5
#include <hdf5.h>
#endif

namespace pipeline {

struct ShapeInfo {
    int64_t n_rows;
    int64_t dim;
    bool has_coords;
    bool has_xy;
    bool has_patch_id;
};

struct AlignedChunk {
    // Heap-allocated buffers owned by this struct
    std::vector<float> features;          // [n_rows, dim], row-major
    std::vector<float> x;                 // [n_rows]
    std::vector<float> y;                 // [n_rows]
    std::vector<int64_t> coords;          // [n_rows, 2], col0=x, col1=y
    std::vector<std::string> patch_id;   // owned strings
    int64_t start;
    int64_t stop;
};

#ifdef H5_USE_HDF5

class H5ChunkHandle {
public:
    /**
     * Open HDF5 file for reading.
     * @param path  File path (UTF-8).
     * @param dataset  Dataset name (default "features").
     * @throws std::invalid_argument  If path is null/empty.
     * @throws std::runtime_error  If HDF5 file cannot be opened.
     */
    explicit H5ChunkHandle(const char* path, const char* dataset = "features",
                           const char* id_stem = nullptr); // SỬA: preserve caller identity after path resolution.
    ~H5ChunkHandle();

    // Non-copyable, movable
    H5ChunkHandle(const H5ChunkHandle&) = delete;
    H5ChunkHandle& operator=(const H5ChunkHandle&) = delete;
    H5ChunkHandle(H5ChunkHandle&&) noexcept;
    H5ChunkHandle& operator=(H5ChunkHandle&&) noexcept;

    /** Probe shape without reading data (metadata only). */
    ShapeInfo probe_shape() const;

    /**
     * Read a consistent snapshot of [start, stop) rows.
     *
     * "Atomic" at API level: reads features + coords (or x/y) + patch_id
     * in one call to ensure row alignment.
     *
     * @param start  First row index (inclusive).
     * @param stop   Last row index (exclusive).
     * @return AlignedChunk with heap-allocated buffers.
     * @throws std::out_of_range  If start < 0, stop < start, or stop > n_rows.
     */
    AlignedChunk read_aligned_chunk(int64_t start, int64_t stop);
    // MỚI: All simultaneous native/Python buffers are admitted before payload I/O.
    AlignedChunk read_aligned_chunk(int64_t start, int64_t stop, bool include_features,
                                   int64_t budget_bytes, int64_t live_bytes);
    int64_t estimate_chunk_bytes(int64_t start, int64_t stop, bool include_features) const;

    /** Get number of rows (cached after probe_shape). */
    int64_t n_rows() const { return shape_.n_rows; }
    int64_t dim() const { return shape_.dim; }

private:
    // Cheap internal preconditions
    void validate_range(int64_t start, int64_t stop) const;
    void close() noexcept; // MỚI: safe during construction and move assignment.

    hid_t file_id_ = -1;
    hid_t dataset_id_ = -1;
    hid_t x_dataset_id_ = -1;
    hid_t y_dataset_id_ = -1;
    hid_t coords_dataset_id_ = -1;
    hid_t patch_id_dataset_id_ = -1;

    ShapeInfo shape_;
    std::string file_stem_;
    bool has_coords_schema_ = false;
    bool has_xy_schema_ = false;
    bool has_patch_id_schema_ = false;
};

#else  // !H5_USE_HDF5

// Stub implementation when HDF5 is not available
class H5ChunkHandle {
public:
    explicit H5ChunkHandle(const char*, const char* = "features", const char* = nullptr) {
        throw std::runtime_error("HDF5 support not compiled in");
    }
    ShapeInfo probe_shape() const { throw std::runtime_error("HDF5 support not compiled in"); }
    AlignedChunk read_aligned_chunk(int64_t, int64_t) { throw std::runtime_error("HDF5 support not compiled in"); }
    int64_t n_rows() const { return 0; }
    int64_t dim() const { return 0; }
};

#endif  // H5_USE_HDF5

}  // namespace pipeline
