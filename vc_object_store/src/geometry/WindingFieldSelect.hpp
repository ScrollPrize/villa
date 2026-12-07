#pragma once
// The one step of the CUDA winding field solve that needs Thrust, in its own
// translation unit so that the solve itself compiles without it.
#include <cstdint>

namespace vc::geometry::winding_field {

// list = the indices in [0, count) whose mark is nonzero, in order; returns how many.
// Both are arrays on the current device, `list` with room for all of them.
int64_t selectMarked(const int32_t* mark, int64_t count, int32_t* list);

}
