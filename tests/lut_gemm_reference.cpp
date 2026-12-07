// Serial CPU reference for testing the signed LUT CUDA kernel.
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// Sum compact LUT entries with ordinary loops and int32 accumulators.
py::array_t<int32_t> lut_gemm_reference(
    py::array_t<int8_t, py::array::c_style> a,
    py::array_t<int8_t, py::array::c_style> b,
    py::array_t<int16_t, py::array::c_style> table) {
    if (a.ndim() != 2 || b.ndim() != 2 || a.shape(1) != b.shape(0)) {
        throw py::value_error("Expected compatible matrices");
    }
    if (table.ndim() != 2 || table.shape(0) != 256 || table.shape(1) != 256) {
        throw py::value_error("Expected a compact 256 x 256 signed LUT");
    }

    const auto rows = a.shape(0);
    const auto depth = a.shape(1);
    const auto columns = b.shape(1);
    const int8_t* a_values = a.data();
    const int8_t* b_values = b.data();
    const int16_t* products = table.data();
    py::array_t<int32_t> result({rows, columns});
    int32_t* output = result.mutable_data();

    // Keep this computation independent of CUDA tiling and its LUT padding.
    for (py::ssize_t row = 0; row < rows; ++row) {
        for (py::ssize_t column = 0; column < columns; ++column) {
            int32_t sum = 0;
            for (py::ssize_t k = 0; k < depth; ++k) {
                const int a_index =
                    static_cast<int>(a_values[row * depth + k]) + 128;
                const int b_index =
                    static_cast<int>(b_values[k * columns + column]) + 128;
                sum += products[a_index * 256 + b_index];
            }
            output[row * columns + column] = sum;
        }
    }
    return result;
}

// Expose only the serial reference, without implicit array conversions.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &lut_gemm_reference,
               py::arg("a").noconvert(), py::arg("b").noconvert(),
               py::arg("table").noconvert(), "Serial signed LUT GEMM");
}
