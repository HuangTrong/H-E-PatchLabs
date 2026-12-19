/**
 * wsi_tile.cpp — WSI tile reader with LRU cache implementation
 */

#ifdef OSL_USE_OPENSLIDE

#include "wsi_tile.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace pipeline {
namespace {
int64_t process_id() {
#ifdef _WIN32
    return _getpid();
#else
    return getpid();
#endif
}
}

// SỬA: Caller-owned ARGB, RGB order and integer unpremultiplication.
void argb_to_rgb(const uint32_t* raw, uint8_t* rgb, size_t pixels) {
    for (size_t i = 0; i < pixels; ++i) {
        const uint32_t a = raw[i] >> 24;
        for (unsigned c = 0; c < 3; ++c) {
            const uint32_t channel = (raw[i] >> (16 - 8 * c)) & 255;
            rgb[i * 3 + c] = a ? static_cast<uint8_t>(channel * 255 / a) : 0;
        }
    }
}

WsiTileCache::WsiTileCache(std::string path, int64_t cache_bytes, int64_t output_bytes,
                         int64_t scratch_bytes, int64_t decoder_bytes)
    : owner_pid_(process_id()), path_(std::move(path)), max_bytes_(cache_bytes),
      output_bytes_(output_bytes), scratch_bytes_(scratch_bytes), decoder_bytes_(decoder_bytes) {
    if (cache_bytes < 0 || output_bytes <= 0 || scratch_bytes < 4 || decoder_bytes < 0)
        throw std::invalid_argument("Invalid WSI memory budgets");
    if (path_.find('\0') != std::string::npos)
        throw std::invalid_argument("Embedded NUL in slide path");
}

WsiTileCache::~WsiTileCache() {
    if (owner_pid_ != process_id()) {
        // Do not call into inherited native locks after fork; process exit reclaims memory.
        handle_.release();
        decoder_cache_.release();
    }
    // unique_ptr closes the slide before releasing the decoder cache below.
    else { handle_.reset(); decoder_cache_.reset(); }
}

void WsiTileCache::check_owner() const {
    if (owner_pid_ != process_id()) throw std::runtime_error("WSI context belongs to another process");
}

void WsiTileCache::clear_unlocked() {
    cache_map_.clear(); cache_list_.clear(); current_bytes_ = 0;
}

void WsiTileCache::check_error() {
    if (handle_ && openslide_get_error(handle_.get())) {
        failed_ = true;
        clear_unlocked(); handle_.reset(); decoder_cache_.reset();
        throw std::runtime_error("OpenSlide terminal error; context closed, no partial output");
    }
}

openslide_t* WsiTileCache::get_handle(const char* path) {
    if (closed_ || failed_) throw std::runtime_error("WSI context is closed or failed");
    if (!path || !*path) throw std::invalid_argument("Empty path");
    if (path_.empty()) path_ = path;
    if (path_ != path) throw std::runtime_error("One slide per job context; start a new job process");
    if (!handle_) {
        handle_.reset(openslide_open(path));
        if (!handle_) { failed_ = true; throw std::runtime_error("Unsupported OpenSlide source"); }
        ++opens_;
        check_error();
        decoder_cache_.reset(openslide_cache_create(static_cast<size_t>(decoder_bytes_)));
        if (!decoder_cache_) { failed_ = true; handle_.reset(); throw std::bad_alloc(); }
        openslide_set_cache(handle_.get(), decoder_cache_.get());
        check_error();
    }
    return handle_.get();
}

std::string WsiTileCache::make_key(const TileKey& tk) const {
    // The source is immutable within this context; never copy a patient path into each key.
    std::ostringstream oss;
    oss << tk.level << ":" << tk.x << "," << tk.y << "," << tk.w << "," << tk.h;
    return oss.str();
}

void WsiTileCache::evict_lru(int64_t needed) {
    while (!cache_list_.empty() && (current_bytes_ > max_bytes_ - needed ||
           (needed > 0 && cache_list_.size() >= max_entries_))) {
        current_bytes_ -= cache_list_.front().second.size;
        cache_map_.erase(cache_list_.front().first);
        cache_list_.pop_front();
    }
}

std::unique_ptr<std::vector<uint8_t>> WsiTileCache::read_region(
        int32_t level, int64_t x, int64_t y, int64_t w, int64_t h) {
    return read_tile(path_.c_str(), level, x, y, w, h);
}

std::unique_ptr<std::vector<uint8_t>> WsiTileCache::read_tile(
        const char* path, int32_t level, int64_t x, int64_t y, int64_t w, int64_t h) {
    check_owner();
    std::lock_guard<std::mutex> lock(cache_mutex_);
    if (w <= 0 || h <= 0 || level < 0) throw std::invalid_argument("Invalid tile size or level");
    if (x == INT64_MIN || y == INT64_MIN)
        throw std::overflow_error("OpenSlide cannot negate int64 minimum coordinates");
    const auto limit = std::min<int64_t>(output_bytes_, std::numeric_limits<int64_t>::max());
    if (w > limit / 3 || h > limit / 3 / w)
        throw std::length_error("WSI RGB output exceeds allocation budget");
    const int64_t pixels = w * h, bytes = pixels * 3;
    auto* os = get_handle(path);
    const int32_t levels = openslide_get_level_count(os);
    check_error();
    if (level >= levels) throw std::invalid_argument("Invalid pyramid level");
    const double ds = openslide_get_level_downsample(os, level);
    check_error();
    if (!std::isfinite(ds) || ds <= 0) throw std::runtime_error("Invalid level downsample");
    const long double xmax = static_cast<long double>(x) + static_cast<long double>(w) * ds;
    const long double ymax = static_cast<long double>(y) + static_cast<long double>(h) * ds;
    if (xmax >= static_cast<long double>(INT64_MAX) || ymax >= static_cast<long double>(INT64_MAX))
        throw std::overflow_error("WSI coordinate range exceeds int64");
    const auto key = make_key(TileKey{"", level, x, y, w, h});
    auto found = cache_map_.find(key);
    if (found != cache_map_.end()) {
        ++hits_;
        cache_list_.splice(cache_list_.end(), cache_list_, found->second);
        return std::make_unique<std::vector<uint8_t>>(found->second->second.data);
    }
    ++misses_;
    const int64_t max_pixels = scratch_bytes_ / 4;
    const bool split = pixels > max_pixels;
    if (split && (ds != std::floor(ds) || ds >= static_cast<double>(INT64_MAX)))
        throw std::length_error("Fractional downsample cannot be split with verified pixel parity");
    if (split && (x < -(1LL<<53) || y < -(1LL<<53) || xmax > (1LL<<53) || ymax > (1LL<<53)))
        throw std::overflow_error("Split coordinates exceed exact double integer range");
    const int64_t cw = std::min(w, max_pixels);
    const int64_t ch = std::min(h, max_pixels / cw);
    auto result = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(bytes));
    std::vector<uint32_t> raw(static_cast<size_t>(cw * ch));
    if (!split) {
        openslide_read_region(os,raw.data(),x,y,level,w,h);
        check_error();
        argb_to_rgb(raw.data(),result->data(),static_cast<size_t>(pixels));
    } else {
        // SỬA: OpenSlide 4.0.1 clips negative origins ONCE per original 4096 area.
        // Splitting the unclipped origin changes the sampling phase at level > 0.
        for (int64_t by = 0; by < h; by += 4096) {
            for (int64_t bx = 0; bx < w; bx += 4096) {
                int64_t sx = static_cast<int64_t>(x + bx * ds);
                int64_t sy = static_cast<int64_t>(y + by * ds);
                const int64_t bw = std::min<int64_t>(4096,w-bx), bh = std::min<int64_t>(4096,h-by);
                const int64_t tx = sx < 0 ? std::min<int64_t>(bw,static_cast<int64_t>((-sx)/ds)) : 0;
                const int64_t ty = sy < 0 ? std::min<int64_t>(bh,static_cast<int64_t>((-sy)/ds)) : 0;
                sx = std::max<int64_t>(sx,0); sy = std::max<int64_t>(sy,0);
                for (int64_t row = ty; row < bh; row += ch) {
                    const int64_t rh = std::min(ch,bh-row);
                    for (int64_t col = tx; col < bw; col += cw) {
                        const int64_t rw = std::min(cw,bw-col);
                        openslide_read_region(os,raw.data(),sx+static_cast<int64_t>((col-tx)*ds),
                            sy+static_cast<int64_t>((row-ty)*ds),level,rw,rh);
                        check_error();
                        for (int64_t r = 0; r < rh; ++r)
                            argb_to_rgb(raw.data()+r*rw,result->data()+((by+row+r)*w+bx+col)*3,static_cast<size_t>(rw));
                    }
                }
            }
        }
    }
    if (bytes <= max_bytes_) {
        evict_lru(bytes);
        CacheEntry entry{*result, bytes};
        cache_list_.push_back({key, std::move(entry)});
        try { cache_map_.emplace(key, std::prev(cache_list_.end())); }
        catch (...) { cache_list_.pop_back(); throw; }
        current_bytes_ += bytes;
    }
    return result;
}

int WsiTileCache::prefetch_tiles(const TileKey* keys, int n_keys, int max_batch) {
    check_owner();
    if (max_batch <= 0 || max_batch > 64 || n_keys < 0 || n_keys > max_batch)
        throw std::invalid_argument("Prefetch must be a bounded batch of at most 64 tiles");
    if (!keys && n_keys) throw std::invalid_argument("Missing prefetch keys");
    // unique_ptr destroys each return buffer; failures propagate without replay.
    for (int i = 0; i < n_keys; ++i)
        read_tile(keys[i].path.c_str(), keys[i].level, keys[i].x, keys[i].y, keys[i].w, keys[i].h);
    return n_keys;
}

SlideDimensions WsiTileCache::get_slide_dimensions(const char* path) {
    check_owner();
    std::lock_guard<std::mutex> lock(cache_mutex_);
    auto* os = get_handle(path);
    SlideDimensions dims{};
    dims.n_levels = openslide_get_level_count(os);
    check_error();
    openslide_get_level_dimensions(os, 0, &dims.width, &dims.height);
    check_error();
    if (dims.n_levels <= 0 || dims.width <= 0 || dims.height <= 0)
        throw std::runtime_error("Invalid slide dimensions");
    return dims;
}

void WsiTileCache::set_cache_budget(int64_t max_bytes) {
    check_owner();
    if (max_bytes < 0) throw std::invalid_argument("Negative cache budget");
    std::lock_guard<std::mutex> lock(cache_mutex_);
    max_bytes_ = max_bytes; evict_lru(0);
}
void WsiTileCache::clear_cache() {
    check_owner(); std::lock_guard<std::mutex> lock(cache_mutex_); clear_unlocked();
}
void WsiTileCache::close() {
    check_owner(); std::lock_guard<std::mutex> lock(cache_mutex_);
    closed_ = true; clear_unlocked(); handle_.reset(); decoder_cache_.reset();
}
int64_t WsiTileCache::current_bytes() const {
    check_owner(); std::lock_guard<std::mutex> lock(cache_mutex_); return current_bytes_;
}
int64_t WsiTileCache::entry_count() const {
    check_owner(); std::lock_guard<std::mutex> lock(cache_mutex_); return cache_list_.size();
}
int64_t WsiTileCache::handle_count() const {
    check_owner(); std::lock_guard<std::mutex> lock(cache_mutex_); return handle_ ? 1 : 0;
}
int64_t WsiTileCache::open_count() const {
    check_owner(); std::lock_guard<std::mutex> lock(cache_mutex_); return opens_;
}
void WsiTileCache::get_stats(int64_t& hits, int64_t& misses) const {
    check_owner(); std::lock_guard<std::mutex> lock(cache_mutex_); hits = hits_; misses = misses_;
}
WsiTileCache& WsiTileCache::instance() {
    static WsiTileCache instance;
    return instance;
}
} // namespace pipeline
#endif // OSL_USE_OPENSLIDE
