#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace matmul {

constexpr double kAbsTolerance = 1e-3;
constexpr double kRelTolerance = 1e-2;

struct Shape {
    int m;
    int n;
    int k;
};

struct Inputs {
    std::vector<float> a;
    std::vector<float> b;
};

inline std::size_t checked_count(int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("matrix dimensions must be positive");
    }
    const auto r = static_cast<std::size_t>(rows);
    const auto c = static_cast<std::size_t>(cols);
    if (r > std::numeric_limits<std::size_t>::max() / c) {
        throw std::overflow_error("matrix element count overflows size_t");
    }
    const std::size_t count = r * c;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::overflow_error("matrix byte size overflows size_t");
    }
    return count;
}

// A small, implementation-independent generator keeps identical seed/shape
// inputs stable across standard-library implementations.
inline std::uint64_t splitmix64(std::uint64_t& state) {
    state += UINT64_C(0x9e3779b97f4a7c15);
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27U)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31U);
}

inline std::vector<float> make_matrix(int rows, int cols, std::uint64_t seed) {
    std::vector<float> values(checked_count(rows, cols));
    std::uint64_t state = seed;
    constexpr float scale = 1.0f / 8388608.0f;
    for (float& value : values) {
        const std::uint32_t bits = static_cast<std::uint32_t>(splitmix64(state) >> 40U);
        value = static_cast<float>(bits) * scale - 1.0f;
    }
    return values;
}

inline Inputs make_random_inputs(const Shape& shape, std::uint32_t seed) {
    constexpr std::uint64_t kAStream = UINT64_C(0x243f6a8885a308d3);
    constexpr std::uint64_t kBStream = UINT64_C(0x13198a2e03707344);
    return {make_matrix(shape.m, shape.k, static_cast<std::uint64_t>(seed) ^ kAStream),
            make_matrix(shape.k, shape.n, static_cast<std::uint64_t>(seed) ^ kBStream)};
}

inline Inputs make_tiny_inputs() {
    return {{1, 2, 0, -1,
             0, 1, 3, 2,
             2, -1, 1, 0,
             1, 0, -2, 3},
            {1, 0, 2, 1,
             -1, 3, 0, 2,
             2, 1, 1, 0,
             0, -2, 1, 1}};
}

inline std::vector<float> reference_matmul(const Inputs& inputs, const Shape& shape) {
    if (inputs.a.size() != checked_count(shape.m, shape.k) ||
        inputs.b.size() != checked_count(shape.k, shape.n)) {
        throw std::invalid_argument("input sizes do not match the matrix shape");
    }
    std::vector<float> output(checked_count(shape.m, shape.n));
    for (int row = 0; row < shape.m; ++row) {
        for (int col = 0; col < shape.n; ++col) {
            double sum = 0.0;
            for (int inner = 0; inner < shape.k; ++inner) {
                const std::size_t a_index = static_cast<std::size_t>(row) * shape.k + inner;
                const std::size_t b_index = static_cast<std::size_t>(inner) * shape.n + col;
                sum += static_cast<double>(inputs.a[a_index]) *
                       static_cast<double>(inputs.b[b_index]);
            }
            output[static_cast<std::size_t>(row) * shape.n + col] = static_cast<float>(sum);
        }
    }
    return output;
}

struct Comparison {
    bool passed = true;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    std::size_t worst_index = 0;
    double observed_value = 0.0;
    double reference_value = 0.0;
};

inline Comparison compare(const std::vector<float>& observed,
                          const std::vector<float>& reference,
                          double abs_tolerance = kAbsTolerance,
                          double rel_tolerance = kRelTolerance) {
    if (observed.size() != reference.size() || observed.empty()) {
        throw std::invalid_argument("comparison vectors must have the same non-zero size");
    }

    Comparison result;
    double worst_normalized = -1.0;
    for (std::size_t i = 0; i < observed.size(); ++i) {
        const double obs = observed[i];
        const double ref = reference[i];
        if (!std::isfinite(obs) || !std::isfinite(ref)) {
            result.passed = false;
            result.max_abs_error = std::numeric_limits<double>::infinity();
            result.max_rel_error = std::numeric_limits<double>::infinity();
            result.worst_index = i;
            result.observed_value = obs;
            result.reference_value = ref;
            return result;
        }

        const double difference = std::abs(obs - ref);
        const double relative = difference / std::max(std::abs(ref), 1e-12);
        const double allowed = abs_tolerance + rel_tolerance * std::abs(ref);
        const double normalized = difference / std::max(allowed, 1e-300);
        result.max_abs_error = std::max(result.max_abs_error, difference);
        result.max_rel_error = std::max(result.max_rel_error, relative);
        if (difference > allowed) {
            result.passed = false;
        }
        if (normalized > worst_normalized) {
            worst_normalized = normalized;
            result.worst_index = i;
            result.observed_value = obs;
            result.reference_value = ref;
        }
    }
    return result;
}

inline void verify_nonfinite_rejection() {
    const std::vector<float> observed = {std::numeric_limits<float>::quiet_NaN()};
    const std::vector<float> reference = {0.0f};
    if (compare(observed, reference).passed) {
        throw std::logic_error("internal validation error: NaN was accepted");
    }
}

inline double checksum(const std::vector<float>& values) {
    double sum = 0.0;
    for (float value : values) {
        if (!std::isfinite(value)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        sum += static_cast<double>(value);
    }
    return sum;
}

inline volatile double checksum_sink = 0.0;

inline void consume_checksum(double value) { checksum_sink = value; }

inline void compiler_barrier(const void* pointer) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "g"(pointer) : "memory");
#else
    (void)pointer;
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

template <typename Function>
inline std::vector<double> time_cpu(Function&& function, const void* output,
                                    int warmup, int repetitions) {
    for (int i = 0; i < warmup; ++i) {
        function();
        compiler_barrier(output);
    }

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repetitions));
    for (int rep = 0; rep < repetitions; ++rep) {
        compiler_barrier(output);
        const auto start = std::chrono::steady_clock::now();
        function();
        compiler_barrier(output);
        const auto stop = std::chrono::steady_clock::now();
        const std::chrono::duration<double, std::milli> elapsed = stop - start;
        if (!(elapsed.count() > 0.0) || !std::isfinite(elapsed.count())) {
            throw std::runtime_error("CPU timer returned a non-positive or non-finite sample");
        }
        samples.push_back(elapsed.count());
    }
    return samples;
}

inline void check_cuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status == cudaSuccess) {
        return;
    }
    throw std::runtime_error(std::string("CUDA error at ") + file + ":" +
                             std::to_string(line) + " for " + expression + ": " +
                             cudaGetErrorString(status));
}

#define MATMUL_CUDA_CHECK(expression) \
    ::matmul::check_cuda((expression), #expression, __FILE__, __LINE__)

inline void require_cuda_device() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count == 0) {
        const std::string detail =
            status == cudaSuccess ? "no devices found" : cudaGetErrorString(status);
        throw std::runtime_error("no NVIDIA CUDA device is visible (" + detail +
                                 "). Follow AGENTS.md to run on RunPod when CUDA is unavailable locally");
    }
}

class CudaStream {
public:
    CudaStream() { MATMUL_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    ~CudaStream() {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
        }
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t get() const { return stream_; }
    void synchronize() const { MATMUL_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

private:
    cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() { MATMUL_CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() {
        if (event_ != nullptr) {
            (void)cudaEventDestroy(event_);
        }
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ == 0 || count_ > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("invalid device allocation size");
        }
        MATMUL_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), count_ * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (data_ != nullptr) {
            (void)cudaFree(data_);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data() { return data_; }
    const T* data() const { return data_; }
    std::size_t bytes() const { return count_ * sizeof(T); }

private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

struct DeviceMatrices {
    explicit DeviceMatrices(const Shape& shape)
        : a(checked_count(shape.m, shape.k)),
          b(checked_count(shape.k, shape.n)),
          c(checked_count(shape.m, shape.n)) {}

    DeviceBuffer<float> a;
    DeviceBuffer<float> b;
    DeviceBuffer<float> c;
};

inline void upload_inputs(DeviceMatrices& device, const Inputs& inputs,
                          cudaStream_t stream) {
    if (inputs.a.size() * sizeof(float) != device.a.bytes() ||
        inputs.b.size() * sizeof(float) != device.b.bytes()) {
        throw std::invalid_argument("host and device input sizes differ");
    }
    MATMUL_CUDA_CHECK(cudaMemcpyAsync(device.a.data(), inputs.a.data(), device.a.bytes(),
                                      cudaMemcpyHostToDevice, stream));
    MATMUL_CUDA_CHECK(cudaMemcpyAsync(device.b.data(), inputs.b.data(), device.b.bytes(),
                                      cudaMemcpyHostToDevice, stream));
}

inline void download_output(std::vector<float>& output, DeviceMatrices& device,
                            cudaStream_t stream) {
    if (output.size() * sizeof(float) != device.c.bytes()) {
        throw std::invalid_argument("host and device output sizes differ");
    }
    MATMUL_CUDA_CHECK(cudaMemcpyAsync(output.data(), device.c.data(), device.c.bytes(),
                                      cudaMemcpyDeviceToHost, stream));
}

template <typename Function>
inline std::vector<double> time_gpu(Function&& function, cudaStream_t stream,
                                    int warmup, int repetitions) {
    for (int i = 0; i < warmup; ++i) {
        function();
    }
    MATMUL_CUDA_CHECK(cudaStreamSynchronize(stream));

    CudaEvent start;
    CudaEvent stop;
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repetitions));
    for (int rep = 0; rep < repetitions; ++rep) {
        MATMUL_CUDA_CHECK(cudaEventRecord(start.get(), stream));
        function();
        MATMUL_CUDA_CHECK(cudaEventRecord(stop.get(), stream));
        MATMUL_CUDA_CHECK(cudaEventSynchronize(stop.get()));
        float elapsed_ms = 0.0f;
        MATMUL_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start.get(), stop.get()));
        if (!(elapsed_ms > 0.0f) || !std::isfinite(elapsed_ms)) {
            throw std::runtime_error("CUDA timer returned a non-positive or non-finite sample");
        }
        samples.push_back(static_cast<double>(elapsed_ms));
    }
    return samples;
}

}  // namespace matmul
