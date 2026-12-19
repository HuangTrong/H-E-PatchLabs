/**
 * spatial_index.cpp — QuadTree for tissue-aware spatial indexing
 */

#include "spatial_index.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <memory>
#include <queue>
#include <stdexcept>
#include <vector>
#include <limits> // MỚI (P20)

namespace pipeline {

// MỚI (P20): no legacy QuadTree ratio heuristic is used by this exact cursor.
void GridCandidates::validate_shape(int64_t h, int64_t w, int64_t rows,
                                    int64_t cols, int64_t size, double dx, double dy,
                                    int64_t leaf, int64_t band) {
    if (h < 1 || w < 1 || rows < 0 || cols < 0 || size < 1 || leaf < 1 || band < 1 ||
        !std::isfinite(dx) || !std::isfinite(dy) || dx <= 0 || dy <= 0)
        throw std::invalid_argument("invalid SAT/grid geometry");
    const auto limit = std::numeric_limits<int64_t>::max();
    if (rows > limit / size || cols > limit / size || (cols && rows > limit / cols))
        throw std::overflow_error("grid coordinate/count exceeds int64");
    if (!std::isfinite(static_cast<double>(cols * size) / dx) ||
        !std::isfinite(static_cast<double>(rows * size) / dy))
        throw std::overflow_error("mask mapping exceeds finite double range");
    if (w > max_sat_bytes / 8 || h > (max_sat_bytes / 8) / w)
        throw std::overflow_error("SAT exceeds bounded native copy budget");
}

GridCandidates::GridCandidates(const int64_t* sat, int64_t h, int64_t w,
        int64_t rows, int64_t cols, int64_t size, double dx, double dy,
        int64_t leaf, int64_t band)
    : sat_h_(h), sat_w_(w), rows_(rows), cols_(cols), size_(size),
      leaf_(leaf), band_(band), dx_(dx), dy_(dy) {
    validate_shape(h, w, rows, cols, size, dx, dy, leaf, band);
    if (!sat) throw std::invalid_argument("null SAT");
    // Validate the binary SAT before allocating a copy; differences are safe
    // because all values first pass a bound of at most max_sat_bytes / 8.
    const int64_t area = (h - 1) * (w - 1);
    for (int64_t y = 0; y < h; ++y) {
        int64_t previous_strip = 0;
        for (int64_t x = 0; x < w; ++x) {
            const int64_t value = sat[y*w+x];
            if (value < 0 || value > area || ((x == 0 || y == 0) && value != 0))
                throw std::invalid_argument("invalid padded binary SAT");
            if (y > 0) {
                const int64_t strip = value - sat[(y-1)*w+x];
                const int64_t cell = strip - previous_strip;
                if (cell < 0 || cell > 1) throw std::invalid_argument("SAT must encode a binary mask");
                previous_strip = strip;
            }
        }
    }
    sat_.assign(sat, sat + h*w);
}

namespace {
// Python round(float) is ties-to-even, independent of the process FP mode.
int64_t mask_index(int64_t coordinate, double ds, int64_t bound) {
    const double value = static_cast<double>(coordinate) / ds;
    if (value >= static_cast<double>(bound)) return bound;
    const double base = std::floor(value), fraction = value - base;
    int64_t index = static_cast<int64_t>(base);
    if (fraction > .5 || (fraction == .5 && (index & 1))) ++index;
    return index;
}
}

bool GridCandidates::has_tissue(const Block& b) const {
    const auto x0 = mask_index(b.c0*size_, dx_, sat_w_-1);
    const auto x1 = mask_index(b.c1*size_, dx_, sat_w_-1);
    const auto y0 = mask_index(b.r0*size_, dy_, sat_h_-1);
    const auto y1 = mask_index(b.r1*size_, dy_, sat_h_-1);
    if (x1 <= x0 || y1 <= y0) return false;
    return sat_[y1*sat_w_+x1] - sat_[y0*sat_w_+x1]
         - sat_[y1*sat_w_+x0] + sat_[y0*sat_w_+x0] > 0;
}

std::vector<int64_t> GridCandidates::next_page(int64_t capacity) {
    if (capacity < 1 || capacity > max_page_cells)
        throw std::invalid_argument("page capacity must be in [1,65536]");
    std::vector<int64_t> output;
    output.reserve(static_cast<size_t>(capacity)*2);
    if (cols_ == 0) return output;
    while (row_ < rows_ && static_cast<int64_t>(output.size()/2) < capacity) {
        if (col_ < col_end_) {
            output.push_back(col_++ * size_);
            output.push_back(row_ * size_);
            continue;
        }
        if (!row_started_) {
            const int64_t start = (row_ / band_) * band_;
            stack_.push_back({start, start + std::min(band_, rows_ - start), 0, cols_});
            row_started_ = true;
        }
        if (stack_.empty()) {
            ++row_;
            row_started_ = false;
            continue;
        }
        auto b = stack_.back(); stack_.pop_back();
        if (!has_tissue(b)) continue;
        if ((b.r1-b.r0)*(b.c1-b.c0) <= leaf_) {
            col_ = b.c0; col_end_ = b.c1;
            continue;
        }
        if (b.r1-b.r0 > 1) {
            const int64_t middle = b.r0 + (b.r1-b.r0)/2;
            if (row_ < middle) b.r1 = middle; else b.r0 = middle;
        }
        if (b.c1-b.c0 > 1) {
            const int64_t middle = b.c0 + (b.c1-b.c0)/2;
            stack_.push_back({b.r0,b.r1,middle,b.c1});
            stack_.push_back({b.r0,b.r1,b.c0,middle});
        } else stack_.push_back(b);
    }
    return output;
}

QuadTree::QuadTree(int64_t width, int64_t height, int max_depth)
    : width_(width), height_(height), max_depth_(max_depth)
{
    root_ = std::make_unique<Node>();
    root_->x0 = 0;
    root_->y0 = 0;
    root_->x1 = width;
    root_->y1 = height;
    root_->depth = 0;
    root_->is_leaf = true;
    root_->tissue_ratio = 0.0f;
}

QuadTree::~QuadTree() = default;

QuadTree::QuadTree(QuadTree&& other) noexcept
    : root_(std::move(other.root_)),
      width_(other.width_),
      height_(other.height_),
      max_depth_(other.max_depth_),
      points_(std::move(other.points_))
{}

QuadTree& QuadTree::operator=(QuadTree&& other) noexcept {
    if (this != &other) {
        root_ = std::move(other.root_);
        width_ = other.width_;
        height_ = other.height_;
        max_depth_ = other.max_depth_;
        points_ = std::move(other.points_);
    }
    return *this;
}

void QuadTree::build_from_mask(const uint8_t* mask, int64_t w, int64_t h) {
    if (!mask) {
        throw std::invalid_argument("Null mask pointer");
    }
    if (w != width_ || h != height_) {
        throw std::invalid_argument("Mask dimensions do not match QuadTree dimensions");
    }

    // Reset tree
    root_ = std::make_unique<Node>();
    root_->x0 = 0;
    root_->y0 = 0;
    root_->x1 = width_;
    root_->y1 = height_;
    root_->depth = 0;
    root_->is_leaf = false;

    // Build recursively
    build_from_mask_node(root_.get(), mask, w, h);
}

void QuadTree::build_from_coords(const float* x, const float* y, int64_t n) {
    if (!x || !y) {
        throw std::invalid_argument("Null coordinate pointer");
    }

    // Store points
    points_.resize(n);
    for (int64_t i = 0; i < n; ++i) {
        points_[i].x = x[i];
        points_[i].y = y[i];
    }

    // Reset tree
    root_ = std::make_unique<Node>();
    root_->x0 = 0;
    root_->y0 = 0;
    root_->x1 = width_;
    root_->y1 = height_;
    root_->depth = 0;
    root_->is_leaf = false;

    // Build recursively
    if (!points_.empty()) {
        build_from_coords_node(root_.get(), points_.data(), n);
    }
}

float QuadTree::compute_tissue_ratio(Node* node, const uint8_t* mask,
                                     int64_t mask_w, int64_t mask_h) const {
    int64_t w = node->x1 - node->x0;
    int64_t h = node->y1 - node->y0;
    if (w <= 0 || h <= 0) return 0.0f;

    int64_t tissue_count = 0;
    int64_t total_count = 0;

    int64_t x0 = std::max(node->x0, static_cast<int64_t>(0));
    int64_t y0 = std::max(node->y0, static_cast<int64_t>(0));
    int64_t x1 = std::min(node->x1, mask_w);
    int64_t y1 = std::min(node->y1, mask_h);

    for (int64_t py = y0; py < y1; ++py) {
        for (int64_t px = x0; px < x1; ++px) {
            ++total_count;
            if (mask[py * mask_w + px] > 0) {
                ++tissue_count;
            }
        }
    }

    return total_count > 0 ? static_cast<float>(tissue_count) / total_count : 0.0f;
}

float QuadTree::compute_tissue_ratio_coords(Node* node, const Point* points,
                                             int64_t n_points) const {
    int64_t tissue_count = 0;
    int64_t total_count = 0;

    for (int64_t i = 0; i < n_points; ++i) {
        float px = points[i].x;
        float py = points[i].y;
        if (px >= node->x0 && px < node->x1 && py >= node->y0 && py < node->y1) {
            ++tissue_count;
        }
        ++total_count;
    }

    return total_count > 0 ? static_cast<float>(tissue_count) / total_count : 0.0f;
}

void QuadTree::build_from_mask_node(Node* node, const uint8_t* mask,
                                     int64_t mask_w, int64_t mask_h) {
    node->tissue_ratio = compute_tissue_ratio(node, mask, mask_w, mask_h);

    // Stop if at max depth or no tissue
    if (node->depth >= max_depth_ || node->tissue_ratio < 0.001f) {
        node->is_leaf = true;
        return;
    }

    // Stop if node is small
    int64_t w = node->x1 - node->x0;
    int64_t h = node->y1 - node->y0;
    if (w <= 2 || h <= 2) {
        node->is_leaf = true;
        return;
    }

    // Subdivide
    node->is_leaf = false;
    int64_t mx = node->x0 + w / 2;
    int64_t my = node->y0 + h / 2;

    // TL, TR, BL, BR
    node->children[0] = std::make_unique<Node>();
    node->children[0]->x0 = node->x0; node->children[0]->y0 = node->y0;
    node->children[0]->x1 = mx; node->children[0]->y1 = my;
    node->children[0]->depth = node->depth + 1;

    node->children[1] = std::make_unique<Node>();
    node->children[1]->x0 = mx; node->children[1]->y0 = node->y0;
    node->children[1]->x1 = node->x1; node->children[1]->y1 = my;
    node->children[1]->depth = node->depth + 1;

    node->children[2] = std::make_unique<Node>();
    node->children[2]->x0 = node->x0; node->children[2]->y0 = my;
    node->children[2]->x1 = mx; node->children[2]->y1 = node->y1;
    node->children[2]->depth = node->depth + 1;

    node->children[3] = std::make_unique<Node>();
    node->children[3]->x0 = mx; node->children[3]->y0 = my;
    node->children[3]->x1 = node->x1; node->children[3]->y1 = node->y1;
    node->children[3]->depth = node->depth + 1;

    for (int i = 0; i < 4; ++i) {
        build_from_mask_node(node->children[i].get(), mask, mask_w, mask_h);
    }
}

void QuadTree::build_from_coords_node(Node* node, const Point* points,
                                       int64_t n_points) {
    node->tissue_ratio = compute_tissue_ratio_coords(node, points, n_points);

    if (node->depth >= max_depth_ || node->tissue_ratio < 0.001f) {
        node->is_leaf = true;
        return;
    }

    int64_t w = node->x1 - node->x0;
    int64_t h = node->y1 - node->y0;
    if (w <= 2 || h <= 2) {
        node->is_leaf = true;
        return;
    }

    node->is_leaf = false;
    int64_t mx = node->x0 + w / 2;
    int64_t my = node->y0 + h / 2;

    // Count points in each quadrant
    int64_t counts[4] = {0, 0, 0, 0};
    for (int64_t i = 0; i < n_points; ++i) {
        float px = points[i].x;
        float py = points[i].y;
        if (px >= node->x0 && px < node->x1 && py >= node->y0 && py < node->y1) {
            int q = (px >= mx ? 1 : 0) + (py >= my ? 2 : 0);
            ++counts[q];
        }
    }

    // Only create children with points
    for (int i = 0; i < 4; ++i) {
        if (counts[i] > 0) {
            node->children[i] = std::make_unique<Node>();
            node->children[i]->x0 = (i & 1) ? mx : node->x0;
            node->children[i]->y0 = (i & 2) ? my : node->y0;
            node->children[i]->x1 = (i & 1) ? node->x1 : mx;
            node->children[i]->y1 = (i & 2) ? node->y1 : my;
            node->children[i]->depth = node->depth + 1;
        }
    }
}

bool QuadTree::has_tissue(int64_t x0, int64_t y0, int64_t x1, int64_t y1,
                          float min_ratio) const {
    if (!root_) return false;

    // BFS traversal
    std::queue<const Node*> queue;
    queue.push(root_.get());

    while (!queue.empty()) {
        const Node* node = queue.front();
        queue.pop();

        // Check if this node is within query region
        if (x0 >= node->x1 || y0 >= node->y1 || x1 <= node->x0 || y1 <= node->y0) {
            continue;  // No overlap
        }

        if (node->is_leaf) {
            if (node->tissue_ratio >= min_ratio) {
                return true;
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                if (node->children[i]) {
                    queue.push(node->children[i].get());
                }
            }
        }
    }

    return false;
}

void QuadTree::collect_tissue_tiles(Node* node, int64_t tile_size, float min_ratio,
                                    std::vector<TileBBox>* result) const {
    if (!node) return;

    // Check if this node should be subdivided
    int64_t w = node->x1 - node->x0;
    int64_t h = node->y1 - node->y0;

    if (node->is_leaf || (w <= tile_size && h <= tile_size)) {
        // At leaf or small enough - add as tile if meets threshold
        if (node->tissue_ratio >= min_ratio) {
            TileBBox bbox;
            bbox.x0 = node->x0;
            bbox.y0 = node->y0;
            bbox.x1 = node->x1;
            bbox.y1 = node->y1;
            bbox.tissue_ratio = node->tissue_ratio;
            result->push_back(bbox);
        }
        return;
    }

    // Recurse into children
    for (int i = 0; i < 4; ++i) {
        if (node->children[i]) {
            collect_tissue_tiles(node->children[i].get(), tile_size, min_ratio, result);
        }
    }
}

std::vector<TileBBox>* QuadTree::get_tissue_tiles(int64_t tile_size, float min_ratio) {
    auto* result = new std::vector<TileBBox>();
    if (!root_) return result;

    collect_tissue_tiles(root_.get(), tile_size, min_ratio, result);
    return result;
}

}  // namespace pipeline
