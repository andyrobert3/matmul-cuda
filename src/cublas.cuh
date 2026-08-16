#pragma once

#include <stdexcept>
#include <string>

#include <cublas_v2.h>

#include "support.h"

namespace matmul {

inline const char* cublas_status_name(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
#if defined(CUBLAS_STATUS_NOT_SUPPORTED)
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
#endif
#if defined(CUBLAS_STATUS_LICENSE_ERROR)
        case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
#endif
        default: return "unknown cuBLAS status";
    }
}

inline void check_cublas(cublasStatus_t status, const char* expression,
                         const char* file, int line) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return;
    }
    throw std::runtime_error(std::string("cuBLAS error at ") + file + ":" +
                             std::to_string(line) + " for " + expression + ": " +
                             cublas_status_name(status));
}

#define MATMUL_CUBLAS_CHECK(expression) \
    ::matmul::check_cublas((expression), #expression, __FILE__, __LINE__)

class CublasContext {
public:
    explicit CublasContext(cudaStream_t stream) {
        MATMUL_CUBLAS_CHECK(cublasCreate(&handle_));
        try {
            // Both handle mutations happen once, outside warmups and timing.
            MATMUL_CUBLAS_CHECK(cublasSetStream(handle_, stream));
            MATMUL_CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
            MATMUL_CUBLAS_CHECK(cublasSetAtomicsMode(handle_, CUBLAS_ATOMICS_NOT_ALLOWED));
        } catch (...) {
            (void)cublasDestroy(handle_);
            handle_ = nullptr;
            throw;
        }
    }

    ~CublasContext() {
        if (handle_ != nullptr) {
            (void)cublasDestroy(handle_);
        }
    }

    CublasContext(const CublasContext&) = delete;
    CublasContext& operator=(const CublasContext&) = delete;

    void gemm(DeviceMatrices& device, const Shape& shape) const {
        const float alpha = 1.0f;
        const float beta = 0.0f;

        // cuBLAS is column-major. A row-major buffer is its transpose when
        // viewed column-major, so C^T = B^T * A^T requires no repacking.
        MATMUL_CUBLAS_CHECK(cublasGemmEx(
            handle_, CUBLAS_OP_N, CUBLAS_OP_N,
            /*m=*/shape.n, /*n=*/shape.m, /*k=*/shape.k,
            &alpha,
            device.b.data(), CUDA_R_32F, /*lda=*/shape.n,
            device.a.data(), CUDA_R_32F, /*ldb=*/shape.k,
            &beta,
            device.c.data(), CUDA_R_32F, /*ldc=*/shape.n,
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    }

private:
    cublasHandle_t handle_ = nullptr;
};

}  // namespace matmul
