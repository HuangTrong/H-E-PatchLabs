#pragma once

/**
 * spatial_index.h — QuadTree for tissue-aware spatial pruning
 *
 * ARCHITECTURE: Core layer (no pybind11).
 *
 * FUNCTIONS:
 *   • build_from_mask: Build QuadTree from a tissue mask image.
 *   • build_from_coords: Build QuadTree from point coordinates.
 *   • get_tissue_tiles: Return tiles with tissue_ratio >= min_tissue_ratio.
 *
 * INVARIANTS:
 *   • Tile coordinates are in the original image space.
 *   • tissue_ratio is computed as non-zero pixels / total pixels in tile.
 *   • Tiles below min_tissue_ratio are excluded.
 */

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "wsi_tile.h"  // for TileBBox

namespace pipeline {

// MỚI (P20): Exact stage03 band-quadtree membership, paged in scan order.
// A private binary SAT snapshot bounds memory independently of grid size.
class GridCandidates {
public:
    static constexpr int64_t max_page_cells = 65536;
    static constexpr int64_t max_sat_bytes = 64 * 1024 * 1024;
    static void validate_shape(int64_t sat_h, int64_t sat_w, int64_t rows,
                               int64_t cols, int64_t size, double dx, double dy,
                               int64_t leaf_cells, int64_t band_rows);
    GridCandidates(const int64_t* sat, int64_t sat_h, int64_t sat_w,
                   int64_t rows, int64_t cols, int64_t size, double dx, double dy,
                   int64_t leaf_cells = 16, int64_t band_rows = 64);
    std::vector<int64_t> next_page(int64_t capacity);
private:
    struct Block { int64_t r0, r1, c0, c1; };
    bool has_tissue(const Block& block) const;
    std::vector<int64_t> sat_;
    std::vector<Block> stack_;
    int64_t sat_h_, sat_w_, rows_, cols_, size_, leaf_, band_;
    double dx_, dy_;
    int64_t row_ = 0, col_ = 0, col_end_ = 0;
    bool row_started_ = false;
};

/**
 * QuadTree for tissue-aware spatial indexing.
 *
 * Construction:
 *   • build_from_mask: Creates tree from binary tissue mask.
 *   • build_from_coords: Creates tree from point cloud (patch centers).
 */
class QuadTree {
public:
    /**
     * Construct empty QuadTree.
     * @param width, height  Image dimensions.
     * @param max_depth  Maximum tree depth (default 6).
     */
    QuadTree(int64_t width, int64_t height, int max_depth = 6);

    ~QuadTree();

    // Non-copyable, movable
    QuadTree(const QuadTree&) = delete;
    QuadTree& operator=(const QuadTree&) = delete;
    QuadTree(QuadTree&&) noexcept;
    QuadTree& operator=(QuadTree&&) noexcept;

    /**
     * Build from tissue mask.
     * @param mask  Binary mask [height, width], uint8 (0 = background, >0 = tissue).
     * @param w, h  Mask dimensions.
     */
    void build_from_mask(const uint8_t* mask, int64_t w, int64_t h);

    /**
     * Build from point coordinates.
     * @param x  X coordinates [n_points].
     * @param y  Y coordinates [n_points].
     * @param n  Number of points.
     */
    void build_from_coords(const float* x, const float* y, int64_t n);

    /**
     * Get tiles that contain tissue above min_tissue_ratio.
     *
     * @param tile_size  Size of tiles to return (width == height).
     * @param min_ratio  Minimum tissue ratio to include (default 0.05).
     * @return Vector of TileBBox with tissue_ratio >= min_ratio.
     *         Caller takes ownership of returned vector.
     */
    std::vector<TileBBox>* get_tissue_tiles(int64_t tile_size, float min_ratio = 0.05f);

    /**
     * Check if a region has tissue above threshold.
     */
    bool has_tissue(int64_t x0, int64_t y0, int64_t x1, int64_t y1, float min_ratio = 0.05f) const;

private:
    struct Node {
        int64_t x0, y0, x1, y1;
        int depth;
        bool is_leaf;
        float tissue_ratio;
        std::unique_ptr<Node> children[4];  // TL, TR, BL, BR
    };

    std::unique_ptr<Node> root_;
    int64_t width_, height_;
    int max_depth_;

    // For coords-based building
    struct Point {
        float x, y;
    };
    std::vector<Point> points_;

    void build_tree(Node* node);
    void build_from_mask_node(Node* node, const uint8_t* mask, int64_t mask_w, int64_t mask_h);
    void build_from_coords_node(Node* node, const Point* points, int64_t n_points);
    float compute_tissue_ratio(Node* node, const uint8_t* mask, int64_t mask_w, int64_t mask_h) const;
    float compute_tissue_ratio_coords(Node* node, const Point* points, int64_t n_points) const;
    void collect_tissue_tiles(Node* node, int64_t tile_size, float min_ratio,
                             std::vector<TileBBox>* result) const;
};

}  // namespace pipeline
