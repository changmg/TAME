// Signed 8-bit approximate GEMM by table lookup (forward only).
//
//   C[i][j] = sum_k lut[(A[i][k] + 128) * 258 + (B[k][j] + 128)]
//
// A: int8 [M, K] (activations; first multiplier operand, port A)
// B: int8 [K, N] (transposed weights; second operand, port B)
// C: int32 [M, N]; every product is looked up and summed exactly in int32.
//
// Tiling (a classic shared-memory SGEMM scheme; credit: the Apache-2.0
// tutorial github.com/Liu-xiandong/How_to_optimize_in_GPU): each thread
// block computes a BLOCK_SIZE_M x BLOCK_SIZE_N (128 x 128) tile of C with
// 16 x 16 threads, each thread an 8 x 8 sub-tile. The K loop stages
// BLOCK_SIZE_K (8) columns of A (transposed) and rows of B in shared memory.
// Elements outside the matrices are filled with -128, whose LUT row and
// column are zero (gemm.SignedLUT), so padding adds nothing to the sums.
//
// Offsets are computed in 32-bit int (OFFSET in utils.h), some for threads
// past the matrix edge (Cptr below). gemm._validate_inputs rejects shapes
// whose M*K, K*N or M*N, with M and N rounded up to 128 and K to 8, exceed
// 2^31 - 1.
// The int32 sums cannot overflow because gemm._validate_inputs requires
// K * max|lut| <= 2^31 - 1. An operand equal to -128 would also contribute
// 0, but symmetric quantization never produces -128.

#include <cuda_runtime.h>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "utils.h"


// Compute one output tile by looking up products of signed int8 operands.
// A and B are row-major; C stores int32 sums. -128 marks padded tiles.
template <
    const int BLOCK_SIZE_M,
    const int BLOCK_SIZE_K,
    const int BLOCK_SIZE_N,
    const int THREAD_SIZE_X,
    const int THREAD_SIZE_Y,
    const int LOAD_ELEM_NUM  // int8 values per global load: 4, 2 or 1
    >
__global__ void ApproxInt8GemmForwardKernel(
    int8_t * __restrict__ A,
    int8_t * __restrict__ B,
    int32_t * __restrict__ C,
    const int16_t * __restrict__ lut,
    const int M,
    const int K,
    const int N) {

    static_assert(LOAD_ELEM_NUM == 1 || LOAD_ELEM_NUM == 2 || LOAD_ELEM_NUM == 4, "LOAD_ELEM_NUM should be 1, 2 or 4");
    // get auxilliary variables for table lookups
    constexpr int BIT_NUM = 8;
    constexpr int ADDRESS_SHIFT = 1 << (BIT_NUM - 1); // shift to positive range; +128; -127->1, 127->255
    constexpr int LUT_COL = 258;  // LUT row stride (gemm.SignedLUT layout)
    // Padding value. Quantized operands lie in [-127, 127]; -128 maps to LUT
    // index 0, and gemm.SignedLUT zeroes row 0 and column 0 (lut[0, :] and
    // lut[:, 0]), so padded elements contribute 0.
    constexpr int OUT_OF_RANGE = -128;

    // block & thread index
    const int bx = blockIdx.x;  // tile column (N direction)
    const int by = blockIdx.y;  // tile row (M direction)
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // thread id in current block
    constexpr int THREAD_X_NUM = BLOCK_SIZE_N / THREAD_SIZE_X;
    constexpr int THREAD_Y_NUM = BLOCK_SIZE_M / THREAD_SIZE_Y;
    static_assert(BLOCK_SIZE_N % THREAD_SIZE_X == 0, "BLOCK_SIZE_N should be divisible by THREAD_SIZE_X");
    static_assert(BLOCK_SIZE_M % THREAD_SIZE_Y == 0, "BLOCK_SIZE_M should be divisible by THREAD_SIZE_Y");
    const int tid = ty * THREAD_X_NUM + tx;

    // total number of threads in a block
    constexpr int THREAD_NUM = THREAD_X_NUM * THREAD_Y_NUM;

    // shared memory
    alignas(4) __shared__ int8_t ATs[BLOCK_SIZE_K][BLOCK_SIZE_M]; // A->ATs: transpose for better memory access
    alignas(4) __shared__ int8_t Bs[BLOCK_SIZE_K][BLOCK_SIZE_N];  // B->Bs: no transpose

    // registers
    register int32_t accum[THREAD_SIZE_Y][THREAD_SIZE_X] = {0};  // this thread's 8 x 8 sums
    register int8_t AReg[THREAD_SIZE_Y];
    register int8_t BReg[THREAD_SIZE_X];

    // thread number in one row/col in the shared memory
    constexpr int AT_THREAD_NUM_PER_COL = BLOCK_SIZE_K / LOAD_ELEM_NUM;
    static_assert(BLOCK_SIZE_K % LOAD_ELEM_NUM == 0, "BLOCK_SIZE_K should be divisible by LOAD_ELEM_NUM");
    constexpr int B_THREAD_NUM_PER_ROW = BLOCK_SIZE_N / LOAD_ELEM_NUM;
    static_assert(BLOCK_SIZE_N % LOAD_ELEM_NUM == 0, "BLOCK_SIZE_N should be divisible by LOAD_ELEM_NUM");

    // (row, col) in the shared memory, loaded by this thread
    const int AT_ROW = tid % AT_THREAD_NUM_PER_COL * LOAD_ELEM_NUM;
    const int AT_COL = tid / AT_THREAD_NUM_PER_COL;
    const int B_ROW = tid / B_THREAD_NUM_PER_ROW;
    const int B_COL = tid % B_THREAD_NUM_PER_ROW * LOAD_ELEM_NUM;

    // row/col stride that thread uses to load multiple rows/cols
    constexpr int AT_COL_STRIDE = THREAD_NUM / AT_THREAD_NUM_PER_COL;
    static_assert(THREAD_NUM % AT_THREAD_NUM_PER_COL == 0, "THREAD_NUM should be divisible by AT_THREAD_NUM_PER_COL");
    constexpr int B_ROW_STRIDE = THREAD_NUM / B_THREAD_NUM_PER_ROW;
    static_assert(THREAD_NUM % B_THREAD_NUM_PER_ROW == 0, "THREAD_NUM should be divisible by B_THREAD_NUM_PER_ROW");

    // initialize the left-top address of A and B in this block
    A = &A[OFFSET(BLOCK_SIZE_M * by, 0, K)];
    B = &B[OFFSET(0, BLOCK_SIZE_N * bx, N)];

    // main loop
    using LOAD_INT8_T = typename LoadType<LOAD_ELEM_NUM>::uchar_type;
    for (int k = 0; k < K; k += BLOCK_SIZE_K) {
        // load data from global memory to shared memory
        // A tile: LOAD_ELEM_NUM consecutive k values of one row per load.
        // The host side picks LOAD_ELEM_NUM so that K is a multiple of it,
        // hence one bounds check covers the whole vector.
        #pragma unroll
        for (int ATColOffset = 0; ATColOffset < BLOCK_SIZE_M; ATColOffset += AT_COL_STRIDE) {
            if (BLOCK_SIZE_M * by + AT_COL + ATColOffset < M && AT_ROW + k < K) { // check boundary
                LOAD_INT8_T tmp = FETCH<int8_t, LOAD_INT8_T>(A[OFFSET(AT_COL + ATColOffset, AT_ROW + k, K)]); // transpose
                ATs[AT_ROW][AT_COL + ATColOffset] = tmp.x;
                if constexpr (LOAD_ELEM_NUM >= 2)
                    ATs[AT_ROW + 1][AT_COL + ATColOffset] = tmp.y;
                if constexpr (LOAD_ELEM_NUM == 4) {
                    ATs[AT_ROW + 2][AT_COL + ATColOffset] = tmp.z;
                    ATs[AT_ROW + 3][AT_COL + ATColOffset] = tmp.w;
                }
            }
            else {
                ATs[AT_ROW][AT_COL + ATColOffset] = OUT_OF_RANGE;
                if constexpr (LOAD_ELEM_NUM >= 2)
                    ATs[AT_ROW + 1][AT_COL + ATColOffset] = OUT_OF_RANGE;
                if constexpr (LOAD_ELEM_NUM == 4) {
                    ATs[AT_ROW + 2][AT_COL + ATColOffset] = OUT_OF_RANGE;
                    ATs[AT_ROW + 3][AT_COL + ATColOffset] = OUT_OF_RANGE;
                }
            }
        }
        // B tile: LOAD_ELEM_NUM consecutive columns of one row per load
        // (N is a multiple of LOAD_ELEM_NUM, as for K above).
        #pragma unroll
        for (int BRowOffset = 0; BRowOffset < BLOCK_SIZE_K; BRowOffset += B_ROW_STRIDE) {
            if (B_ROW + BRowOffset + k < K && BLOCK_SIZE_N * bx + B_COL < N) { // check boundary
                FETCH<int8_t, LOAD_INT8_T>(Bs[B_ROW + BRowOffset][B_COL]) = FETCH<int8_t, LOAD_INT8_T>(B[OFFSET(B_ROW + BRowOffset + k, B_COL, N)]);
            }
            else {
                Bs[B_ROW + BRowOffset][B_COL] = OUT_OF_RANGE;
                if constexpr (LOAD_ELEM_NUM >= 2)
                    Bs[B_ROW + BRowOffset][B_COL + 1] = OUT_OF_RANGE;
                if constexpr (LOAD_ELEM_NUM == 4) {
                    Bs[B_ROW + BRowOffset][B_COL + 2] = OUT_OF_RANGE;
                    Bs[B_ROW + BRowOffset][B_COL + 3] = OUT_OF_RANGE;
                }
            }
        }

        // ensure all threads have loaded the data from global memory to shared memory
        __syncthreads();

        // compute C
        #pragma unroll
        for (int kk = 0; kk < BLOCK_SIZE_K; ++kk) {
            // load A from shared memory to register
            #pragma unroll
            for (int threadY = 0; threadY < THREAD_SIZE_Y; threadY += 4)
                FETCH<int8_t, uchar4>(AReg[threadY]) = FETCH<int8_t, uchar4>(ATs[kk][THREAD_SIZE_Y * ty + threadY]);
            // lead B from shared memory to register
            #pragma unroll
            for (int threadX = 0; threadX < THREAD_SIZE_X; threadX += 4)
                FETCH<int8_t, uchar4>(BReg[threadX]) = FETCH<int8_t, uchar4>(Bs[kk][THREAD_SIZE_X * tx + threadX]);
            // MMA
            // Each "multiply" is one lookup: row = A operand, column = B operand.
            #pragma unroll
            for (int threadY = 0; threadY < THREAD_SIZE_Y; ++threadY) {
                int8_t aVal = AReg[threadY];
                int aIdx = (int)(aVal) + ADDRESS_SHIFT; // shift to positive range
                #pragma unroll
                for (int threadX = 0; threadX < THREAD_SIZE_X; ++threadX) {
                    int8_t bVal = BReg[threadX];
                    int bIdx = (int)(bVal) + ADDRESS_SHIFT; // shift to positive range
                    accum[threadY][threadX] += __ldg(&lut[aIdx * LUT_COL + bIdx]);
                }
            }
        }

        // ensure all threads have finished the computation
        __syncthreads();
    }

    // store C
    using LOAD_INT32_T = typename LoadType<LOAD_ELEM_NUM>::uint_type;
    const int rowBase = BLOCK_SIZE_M * by + THREAD_SIZE_Y * ty;
    const int colBase = BLOCK_SIZE_N * bx + THREAD_SIZE_X * tx;
    int32_t* Cptr = &C[OFFSET(rowBase, colBase, N)];
    #pragma unroll
    for (int threadY = 0; threadY < THREAD_SIZE_Y; ++threadY) {
        if (rowBase + threadY < M) {
            #pragma unroll
            for (int threadX = 0; threadX < THREAD_SIZE_X; threadX += LOAD_ELEM_NUM) {
                if (colBase + threadX < N) { // check boundary
                    FETCH<int32_t, LOAD_INT32_T>(Cptr[OFFSET(threadY, threadX, N)]) = FETCH<int32_t, LOAD_INT32_T>(accum[threadY][threadX]);
                }
            }
        }
    }
}


// Validate tensors, then choose vector width for the signed LUT kernel.
void approx_int8_gemm_forward_gpu(const at::Tensor &a_tensor, const at::Tensor &b_tensor, at::Tensor &c_tensor, const at::Tensor &lut_appmult_tensor) {
    // check input
    CHECK_INPUT(a_tensor, torch::kInt8, "a_tensor");
    CHECK_INPUT(b_tensor, torch::kInt8, "b_tensor");
    CHECK_INPUT(c_tensor, torch::kInt32, "c_tensor");
    CHECK_INPUT(lut_appmult_tensor, torch::kInt16, "lut_appmult_tensor");
    int M = a_tensor.size(0);
    int N = b_tensor.size(1);
    int K = a_tensor.size(1);
    TORCH_CHECK(K == b_tensor.size(0), "b_tensor's shape should be ", K, " x ", N);
    TORCH_CHECK(M == c_tensor.size(0) && N == c_tensor.size(1), "c_tensor's shape should be ", M, " x ", N);
    TORCH_CHECK(lut_appmult_tensor.size(0) == 66560,
                "signed LUT must contain 66560 padded entries");

    // set & check device id
    int deviceId = a_tensor.get_device();
    cudaSetDevice(deviceId);
    TORCH_CHECK(deviceId == b_tensor.get_device(), "device id not match");
    TORCH_CHECK(deviceId == c_tensor.get_device(), "device id not match");
    TORCH_CHECK(deviceId == lut_appmult_tensor.get_device(), "device id not match");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(deviceId);

    // get data ptr
    int8_t *a = a_tensor.data_ptr<int8_t>();
    int8_t *b = b_tensor.data_ptr<int8_t>();
    int32_t *c = c_tensor.data_ptr<int32_t>();
    const int16_t *lut = lut_appmult_tensor.data_ptr<int16_t>();

    // kernel parameters
    // good configuration on RTX 3090 and A100
    constexpr int BLOCK_SIZE_M = 128;
    constexpr int BLOCK_SIZE_K = 8;
    constexpr int BLOCK_SIZE_N = 128;
    constexpr int THREAD_SIZE_X = 8;
    constexpr int THREAD_SIZE_Y = 8;
    static_assert(THREAD_SIZE_X == THREAD_SIZE_Y, "THREAD_SIZE_X should be equal to THREAD_SIZE_Y");
    static_assert((THREAD_SIZE_X % 4) == 0, "THREAD_SIZE_X should be divisible by 4");
    static_assert((THREAD_SIZE_Y % 4) == 0, "THREAD_SIZE_Y should be divisible by 4");
    dim3 dimGrid(CEIL_DIV(N, BLOCK_SIZE_N), CEIL_DIV(M, BLOCK_SIZE_M));
    dim3 dimBlock(BLOCK_SIZE_N / THREAD_SIZE_X, BLOCK_SIZE_M / THREAD_SIZE_Y);

    // Vector width: 4-byte loads need M, K and N divisible by 4 and 4-byte
    // aligned base pointers; otherwise 2-byte, otherwise 1-byte loads. The
    // width changes only the memory access pattern, never the sums.
    // Contiguous tensor views can still have unaligned starting addresses.
    if ((M & 3) == 0 && (K & 3) == 0 && (N & 3) == 0 &&
        reinterpret_cast<std::uintptr_t>(a) % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(b) % 4 == 0)
        ApproxInt8GemmForwardKernel<BLOCK_SIZE_M, BLOCK_SIZE_K, BLOCK_SIZE_N, THREAD_SIZE_X, THREAD_SIZE_Y, 4> <<<dimGrid, dimBlock, 0, stream>>> (a, b, c, lut, M, K, N);
    else if ((M & 1) == 0 && (K & 1) == 0 && (N & 1) == 0 &&
             reinterpret_cast<std::uintptr_t>(a) % 2 == 0 &&
             reinterpret_cast<std::uintptr_t>(b) % 2 == 0)
        ApproxInt8GemmForwardKernel<BLOCK_SIZE_M, BLOCK_SIZE_K, BLOCK_SIZE_N, THREAD_SIZE_X, THREAD_SIZE_Y, 2> <<<dimGrid, dimBlock, 0, stream>>> (a, b, c, lut, M, K, N);
    else
        ApproxInt8GemmForwardKernel<BLOCK_SIZE_M, BLOCK_SIZE_K, BLOCK_SIZE_N, THREAD_SIZE_X, THREAD_SIZE_Y, 1> <<<dimGrid, dimBlock, 0, stream>>> (a, b, c, lut, M, K, N);

    // check error
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "Kernel launch failed: ", cudaGetErrorString(err));
}
