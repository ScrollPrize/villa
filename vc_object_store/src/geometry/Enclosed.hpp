#pragma once
#include <cstdint>
#include <vector>

namespace vc::geometry {

// Sets the zeros of a rows x columns mask that its non-zeros enclose: those without a path of zeros (over the
// four neighbours) to the border. Element (r, c) is mask[r*rowStride + c*columnStride].
inline void fillEnclosed(uint8_t* mask, int64_t rows, int64_t columns, int64_t rowStride, int64_t columnStride)
{
    std::vector<uint8_t> open(size_t(rows * columns), 0);
    std::vector<int64_t> front;
    const auto visit = [&](int64_t r, int64_t c) {
        if (r < 0 || c < 0 || r >= rows || c >= columns || open[r*columns + c] || mask[r*rowStride + c*columnStride]) return;
        open[r*columns + c] = 1; front.push_back(r*columns + c);
    };
    for (int64_t r = 0; r < rows; ++r) { visit(r, 0); visit(r, columns - 1); }
    for (int64_t c = 0; c < columns; ++c) { visit(0, c); visit(rows - 1, c); }
    while (!front.empty()) {
        const int64_t r = front.back() / columns, c = front.back() % columns;
        front.pop_back();
        visit(r - 1, c); visit(r + 1, c); visit(r, c - 1); visit(r, c + 1);
    }
    for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < columns; ++c) if (!open[r*columns + c]) mask[r*rowStride + c*columnStride] = 1;
}

}
