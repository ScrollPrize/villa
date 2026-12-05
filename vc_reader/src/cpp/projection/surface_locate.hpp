#pragma once
#include <cstdint>

namespace vcr::projection {

struct GridQueryRequest {
    const double* sorted_points;
    const std::int64_t* unique_cell_ids;
    const std::int64_t* cell_offsets;
    const std::int64_t* order;
    const double* queries;
    double* out_distances;
    std::int64_t* out_indices;

    std::int64_t point_count;
    std::int64_t unique_cell_count;
    std::int64_t query_count;
    std::int64_t k;
    double origin[3];
    double cell_size;
    std::int64_t grid_shape[3];
    double max_distance;
    int workers;
};

struct LocateRequest {
    const double* queries;
    const std::int64_t* neighbor_indices;
    const std::int64_t* valid_flat;
    const double* tx;
    const double* ty;
    const double* tz;
    const std::uint8_t* quad_valid;
    double* out_row;
    double* out_col;
    std::uint8_t* out_accepted;
    double* out_distance;

    std::int64_t query_count;
    std::int64_t k;
    std::int64_t valid_count;
    std::int64_t source_height;
    std::int64_t source_width;
    double max_distance;
    int workers;
};

struct QuadPrepResult {
    std::int64_t valid_quad_count;
    double max_tri_edge;
};

QuadPrepResult prepareSurfaceQuads(const double* tx, const double* ty, const double* tz,
                                   const std::uint8_t* valid,
                                   std::int64_t height, std::int64_t width,
                                   std::uint8_t* out_quad_valid);
void gridVertexQuery(const GridQueryRequest& request);
void locateTriangles(const LocateRequest& request);
void jacobiFillUv(double* field, const std::uint8_t* fill_mask,
                  std::int64_t height, std::int64_t width,
                  int iterations, int workers = 0);

}  // namespace vcr::projection
