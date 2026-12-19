#pragma once

/**
 * SỬA: One slide/job per context and OS process. Calls within a context are
 * serialized, including close; PID checks reject inherited handles after fork.
 * OpenSlide itself permits concurrent reads, but close must not race them.
 * LRU payload and entry count, decoder cache, output and scratch have separate
 * bounds. Decoder transient memory still requires the job supervisor RSS guard.
 * Prefetch is synchronous and rejects oversized batches; no background queue.
 */

#include <cstdint>
#include <list> // MỚI: header owns its required declarations
#include <unordered_map>
#include <stdexcept>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef OSL_USE_OPENSLIDE
#include <openslide.h>
#endif

namespace pipeline {

struct TileKey {
    std::string path;
    int32_t level = 0;
    int64_t x = 0, y = 0, w = 0, h = 0; // SỬA: OpenSlide uses int64 level-0 origins.

    bool operator==(const TileKey& other) const {
        return path == other.path && level == other.level &&
               x == other.x && y == other.y && w == other.w && h == other.h;
    }
};

struct TileBBox {
    int64_t x0, y0, x1, y1;
    float tissue_ratio;
};

struct SlideDimensions {
    int64_t width;
    int64_t height;
    int32_t n_levels;
};

#ifdef OSL_USE_OPENSLIDE

/**
 * SỬA: One slide/job context with bounded LRU and RAII native resources.
 * One mutex serializes reads, cache operations and close. The compatibility
 * singleton binds to its first path; switching jobs requires a fresh process.
 */
class WsiTileCache {
public:
    // MỚI: One immutable slide/job context; no cross-process handle reuse.
    explicit WsiTileCache(std::string path = "", int64_t cache_bytes = 16 * 1024 * 1024,
                          int64_t output_bytes = 64 * 1024 * 1024,
                          int64_t scratch_bytes = 8 * 1024 * 1024,
                          int64_t decoder_bytes = 16 * 1024 * 1024);
    ~WsiTileCache();
    WsiTileCache(const WsiTileCache&) = delete;
    WsiTileCache& operator=(const WsiTileCache&) = delete;
    static WsiTileCache& instance();

    /**
     * Read a tile from a WSI file.
     *
     * @param path  WSI file path.
     * @param level  Pyramid level to read from.
     * @param x, y  Top-left corner in level-0 coordinates; w/h are level pixels.
     * @param w, h  Width and height in pixels.
     * @return RAII-owned RGB buffer [h, w, 3], uint8; transfers to caller.
     * @throws std::runtime_error  If tile cannot be read.
     */
    std::unique_ptr<std::vector<uint8_t>> read_tile(const char* path, int32_t level,
                                    int64_t x, int64_t y, int64_t w, int64_t h);
    std::unique_ptr<std::vector<uint8_t>> read_region(int32_t level, int64_t x,
                                    int64_t y, int64_t w, int64_t h);
    void close();
    void clear_cache();
    int64_t handle_count() const;
    int64_t entry_count() const;
    int64_t open_count() const;

    /**
     * Synchronous bounded batch prefetch.
     *
     * @param keys  List of TileKey to prefetch.
     * @param max_batch  Maximum batch size (default 64).
     * @return Number of tiles successfully prefetched.
     *
     * IMPORTANT: This is synchronous. NO background thread, NO unbounded queue.
     */
    int prefetch_tiles(const TileKey* keys, int n_keys, int max_batch = 64);

    /**
     * Get slide dimensions.
     * @return SlideDimensions or throws on error.
     */
    SlideDimensions get_slide_dimensions(const char* path);

    /**
     * Set LRU cache budget in bytes.
     */
    void set_cache_budget(int64_t max_bytes);

    /** Get current cache size in bytes. */
    int64_t current_bytes() const;

    /** Get cache hit/miss stats. */
    void get_stats(int64_t& hits, int64_t& misses) const;

private:
    struct CacheEntry {
        std::vector<uint8_t> data;
        int64_t size;
    };

    // LRU implementation using list + unordered_map
    using LruList = std::list<std::pair<std::string, CacheEntry>>;
    using LruMap = std::unordered_map<std::string, std::list<std::pair<std::string, CacheEntry>>::iterator>;

    std::string make_key(const TileKey& tk) const;
    void evict_lru(int64_t needed);
    void check_owner() const;
    void check_error();
    openslide_t* get_handle(const char* path);
    void clear_unlocked();

    // SỬA: One mutex serializes handle use, cache mutation and close.
    mutable std::mutex cache_mutex_;
    LruList cache_list_;
    LruMap cache_map_;
    std::unique_ptr<openslide_t, decltype(&openslide_close)> handle_{nullptr, openslide_close};
    std::unique_ptr<openslide_cache_t, decltype(&openslide_cache_release)> decoder_cache_{nullptr, openslide_cache_release};
    const int64_t owner_pid_;
    std::string path_;
    bool closed_ = false;
    bool failed_ = false;
    int64_t max_bytes_, output_bytes_, scratch_bytes_, decoder_bytes_;
    int64_t current_bytes_ = 0;
    int64_t hits_ = 0, misses_ = 0;
    int64_t opens_ = 0;
    static constexpr size_t max_entries_ = 4096;
};

// MỚI: Same integer unpremultiplication as openslide-python 1.4.6.
void argb_to_rgb(const uint32_t* raw, uint8_t* rgb, size_t pixels);

#else  // !OSL_USE_OPENSLIDE

// Stub implementation when OpenSlide is not available
class WsiTileCache {
public:
    static WsiTileCache& instance() {
        static WsiTileCache instance;
        return instance;
    }

    std::vector<uint8_t>* read_tile(const char*, int32_t, int32_t, int32_t, int32_t, int32_t) {
        throw std::runtime_error("OpenSlide support not compiled in");
    }

    int prefetch_tiles(const TileKey*, int, int = 64) {
        throw std::runtime_error("OpenSlide support not compiled in");
    }

    SlideDimensions get_slide_dimensions(const char*) {
        throw std::runtime_error("OpenSlide support not compiled in");
    }

    void set_cache_budget(int64_t) {}
    int64_t current_bytes() const { return 0; }
    void get_stats(int64_t& hits, int64_t& misses) const { hits = 0; misses = 0; }
};

#endif  // OSL_USE_OPENSLIDE

}  // namespace pipeline
