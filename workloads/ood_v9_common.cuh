#pragma once
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_OK(call) do { auto status_ = (call); if (status_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status_)); std::exit(1); } } while (0)

inline void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}

__host__ __device__ inline unsigned scramble(unsigned value) {
    value ^= value >> 16; value *= 0x7feb352du;
    value ^= value >> 15; value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

inline int small(size_t index, unsigned salt = 0) {
    return int(scramble(unsigned(index) + salt) % 9) - 4;
}

template<class Value> struct Buffer {
    std::vector<Value> host;
    Value* dev;
    explicit Buffer(size_t count) : host(count) { CUDA_OK(cudaMalloc(&dev, bytes())); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(dev); }
    size_t bytes() const { return host.size() * sizeof(Value); }
    void upload() { CUDA_OK(cudaMemcpy(dev, host.data(), bytes(), cudaMemcpyHostToDevice)); }
    void download() { CUDA_OK(cudaMemcpy(host.data(), dev, bytes(), cudaMemcpyDeviceToHost)); }
    void fill_bytes(int value) { CUDA_OK(cudaMemset(dev, value, bytes())); }
    template<class Generator> void init(Generator gen) {
        for (size_t index = 0; index < host.size(); ++index) host[index] = gen(index);
        upload();
    }
};

struct Trial {
    std::string name;
    const char* domain;
    float ms = 0;
    uint64_t checksum = 14695981039346656037ull;
    unsigned checks = 0;

    template<class Launch, class Reset> void measure(Launch launch, Reset reset) {
        cudaEvent_t begin, end;
        CUDA_OK(cudaEventCreate(&begin)); CUDA_OK(cudaEventCreate(&end));
        reset(); launch(); CUDA_OK(cudaGetLastError()); CUDA_OK(cudaDeviceSynchronize());
        reset(); CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaProfilerStart()); CUDA_OK(cudaEventRecord(begin));
        launch(); CUDA_OK(cudaGetLastError()); CUDA_OK(cudaEventRecord(end));
        CUDA_OK(cudaEventSynchronize(end)); CUDA_OK(cudaProfilerStop());
        CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
        CUDA_OK(cudaEventDestroy(begin)); CUDA_OK(cudaEventDestroy(end));
    }
    void check(double actual, double expected, double tolerance = 0) {
        if (!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual - expected) > tolerance) {
            std::fprintf(stderr, "%s sample %u: got %.12g expected %.12g (+/- %.3g)\n",
                         name.c_str(), checks, actual, expected, tolerance); std::exit(1);
        }
        uint64_t bits; std::memcpy(&bits, &actual, sizeof(bits));
        checksum = (checksum ^ bits) * 1099511628211ull; ++checks;
    }
    void print() const {
        require(checks && ms > 0 && std::isfinite(ms), "missing checks or timing");
        std::printf("{\"case\":\"%s\",\"domain\":\"%s\",\"validated\":true,\"checksum_hex\":\"%016llx\",\"kernel_ms\":%.9g}\n",
                    name.c_str(), domain, (unsigned long long)checksum, ms);
    }
};

template<class Value, class Launch, class Reference>
void sampled(Trial& trial, Buffer<Value>& output, Launch launch, Reference reference, double tolerance = 0) {
    trial.measure(launch, [&]{ output.fill_bytes(0xff); });
    output.download();
    for (unsigned sample = 0; sample < 130; ++sample) {
        size_t index = sample < 2 ? (sample ? output.host.size()-1 : 0) : scramble(sample) % output.host.size();
        trial.check(output.host[index], reference(index), tolerance);
    }
}
