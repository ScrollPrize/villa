#include "geometry/WindingFieldSelect.hpp"
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>

namespace vc::geometry::winding_field {
namespace {
struct NonZero { __host__ __device__ bool operator()(int32_t v) const { return v != 0; } };
}

int64_t selectMarked(const int32_t* mark, int64_t count, int32_t* list)
{
    const auto first = thrust::device_pointer_cast(list);
    return thrust::copy_if(thrust::device, thrust::counting_iterator<int32_t>(0), thrust::counting_iterator<int32_t>(int32_t(count)),
                           thrust::device_pointer_cast(mark), first, NonZero()) - first;
}

}
