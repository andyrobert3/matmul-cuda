#pragma once

#include <cstddef>

#include "support.h"

namespace matmul {

#if defined(_MSC_VER)
#define MATMUL_NOINLINE __declspec(noinline)
#else
#define MATMUL_NOINLINE __attribute__((noinline))
#endif

// Textbook single-threaded row-major C = A * B. The compiler may still
// vectorize the inner loop; the benchmark deliberately makes no scalar claim.
MATMUL_NOINLINE inline void matmul_cpu(const float* a, const float* b, float* c,
                                      int m, int n, int k) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int inner = 0; inner < k; ++inner) {
                sum += a[static_cast<std::size_t>(row) * k + inner] *
                       b[static_cast<std::size_t>(inner) * n + col];
            }
            c[static_cast<std::size_t>(row) * n + col] = sum;
        }
    }
}

// Adjacent x lanes own adjacent columns. A is uniform across a warp while B
// loads and C stores advance through adjacent row-major elements.
static __global__ void matmul_x_columns_kernel(const float* a, const float* b,
                                                float* c, int m, int n, int k) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= m || col >= n) {
        return;
    }

    float sum = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
        sum += a[static_cast<std::size_t>(row) * k + inner] *
               b[static_cast<std::size_t>(inner) * n + col];
    }
    c[static_cast<std::size_t>(row) * n + col] = sum;
}

// Adjacent x lanes own adjacent rows. B is uniform across a warp while A
// loads and C stores are separated by their row strides.
static __global__ void matmul_x_rows_kernel(const float* a, const float* b,
                                             float* c, int m, int n, int k) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int col = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= m || col >= n) {
        return;
    }

    float sum = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
        sum += a[static_cast<std::size_t>(row) * k + inner] *
               b[static_cast<std::size_t>(inner) * n + col];
    }
    c[static_cast<std::size_t>(row) * n + col] = sum;
}

inline void launch_x_columns(DeviceMatrices& device, const Shape& shape,
                             cudaStream_t stream) {
    constexpr unsigned kBlockX = 32;
    constexpr unsigned kBlockY = 8;
    const dim3 block(kBlockX, kBlockY);
    const dim3 grid((static_cast<unsigned>(shape.n) + kBlockX - 1U) / kBlockX,
                    (static_cast<unsigned>(shape.m) + kBlockY - 1U) / kBlockY);
    matmul_x_columns_kernel<<<grid, block, 0, stream>>>(device.a.data(), device.b.data(),
                                                        device.c.data(), shape.m, shape.n,
                                                        shape.k);
    MATMUL_CUDA_CHECK(cudaPeekAtLastError());
}

inline void launch_x_rows(DeviceMatrices& device, const Shape& shape,
                          cudaStream_t stream) {
    constexpr unsigned kBlockX = 32;
    constexpr unsigned kBlockY = 8;
    const dim3 block(kBlockX, kBlockY);
    const dim3 grid((static_cast<unsigned>(shape.m) + kBlockX - 1U) / kBlockX,
                    (static_cast<unsigned>(shape.n) + kBlockY - 1U) / kBlockY);
    matmul_x_rows_kernel<<<grid, block, 0, stream>>>(device.a.data(), device.b.data(),
                                                     device.c.data(), shape.m, shape.n,
                                                     shape.k);
    MATMUL_CUDA_CHECK(cudaPeekAtLastError());
}

#undef MATMUL_NOINLINE

}  // namespace matmul
