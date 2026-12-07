// Python binding for the shared signed lookup-table GEMM.
#include <torch/extension.h>

void approx_int8_gemm_forward_gpu(
    const at::Tensor& a, const at::Tensor& b, at::Tensor& out,
    const at::Tensor& lut);

// Allocate int32 accumulators and dispatch the forward-only CUDA operation.
at::Tensor forward(const at::Tensor& a, const at::Tensor& b,
                   const at::Tensor& lut) {
    // Keep allocation and shape validation at the Python/CUDA boundary.
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "Expected matrices");
    TORCH_CHECK(a.size(1) == b.size(0), "Incompatible GEMM dimensions");
    auto out = torch::empty({a.size(0), b.size(1)},
                            a.options().dtype(torch::kInt32));
    approx_int8_gemm_forward_gpu(a, b, out, lut);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &forward, "Signed LUT GEMM forward pass");
}
