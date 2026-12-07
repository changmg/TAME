#ifndef TAME_CUDA_UTILS_H
#define TAME_CUDA_UTILS_H

#include <cuda_runtime.h>
#include <torch/extension.h>

#define CEIL_DIV(m, n) (((m) + (n) - 1) / (n))
// Row-major element offset, computed in the operands' type (int in the
// kernel): row * stride + col must stay below 2^31, which
// gemm._validate_inputs checks.
#define OFFSET(row, col, stride) ((row) * (stride) + (col))

// Vector types for loading COUNT int8 values (uchar), int16 values (short)
// or int32 values (uint) with one memory access.
template<int COUNT> struct LoadType;
template<> struct LoadType<1> {
    using uchar_type = uchar1;
    using short_type = short;
    using uint_type = uint;
};
template<> struct LoadType<2> {
    using uchar_type = uchar2;
    using short_type = short2;
    using uint_type = uint2;
};
template<> struct LoadType<4> {
    using uchar_type = uchar4;
    using short_type = short4;
    using uint_type = uint4;
};

// View a scalar address as a packed vector for aligned tile transfers.
template<typename Source, typename Target>
__device__ inline Target& FETCH(Source& value) {
    return reinterpret_cast<Target&>(value);
}

// Keep the same packed view for read-only source operands.
template<typename Source, typename Target>
__device__ inline const Target& FETCH(const Source& value) {
    return reinterpret_cast<const Target&>(value);
}

// Reject tensors that the signed LUT kernel cannot access safely.
inline void CHECK_INPUT(const torch::Tensor& value, torch::Dtype dtype,
                        const char* name) {
    TORCH_CHECK(value.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(value.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(value.scalar_type() == dtype, name, " has the wrong dtype");
}

#endif
