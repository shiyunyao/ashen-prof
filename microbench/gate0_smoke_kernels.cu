#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(call) do { auto status = (call); if (status != 0) { std::fprintf(stderr, "%s: status %d\n", #call, int(status)); std::exit(1); } } while (0)

__global__ void mixed(double* result, unsigned* totals) {
    __shared__ double tile[256];
    __shared__ unsigned sum;
    unsigned lane = threadIdx.x, index = blockIdx.x * 256 + lane;
    if (lane == 0) sum = 0;
    tile[lane] = (index + 1.0) / 17.0;
    __syncthreads();
    double value = tile[(lane + 1) % 256];
    if (lane & 1) {
        value = sqrt(value);
        atomicAdd(&sum, lane);
    } else {
        value = 1.0 / value;
    }
    result[index] = value;
    __syncthreads();
    if (lane == 0) totals[blockIdx.x] = sum;
}

template<class Launch> float measure(Launch launch) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    launch(); CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start)); launch(); CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    return ms;
}

template<class Element> Element* allocate(size_t count) {
    Element* ptr;
    CHECK(cudaMalloc(&ptr, count * sizeof(Element)));
    return ptr;
}

template<class Element> void hash_output(uint64_t& hash, Element* ptr, size_t count) {
    std::vector<unsigned char> bytes(count * sizeof(Element));
    CHECK(cudaMemcpy(bytes.data(), ptr, bytes.size(), cudaMemcpyDeviceToHost));
    for (auto byte : bytes) hash = (hash ^ byte) * UINT64_C(1099511628211);
    CHECK(cudaFree(ptr));
}

int main(int argc, char** argv) {
    if (argc != 3 || std::string(argv[1]) != "--mode") return 2;
    std::string mode = argv[2];
    uint64_t hash = UINT64_C(14695981039346656037);
    float ms;
    if (mode == "custom") {
        constexpr int blocks = 256;
        auto result = allocate<double>(blocks * 256);
        auto sums = allocate<unsigned>(blocks);
        ms = measure([&] { mixed<<<blocks, 256>>>(result, sums); CHECK(cudaGetLastError()); });
        hash_output(hash, result, blocks * 256); hash_output(hash, sums, blocks);
    } else if (mode == "cublas") {
        constexpr int dim = 1024, count = dim * dim;
        std::vector<__half> input(count);
        for (int index = 0; index < count; ++index) input[index] = __float2half((index % 37 - 18) / 32.f);
        auto matrix = allocate<__half>(count);
        auto result = allocate<float>(count);
        CHECK(cudaMemcpy(matrix, input.data(), count * sizeof(__half), cudaMemcpyHostToDevice));
        cublasHandle_t handle;
        CHECK(cublasCreate(&handle));
        float alpha = 1, beta = 0;
        ms = measure([&] { CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
            &alpha, matrix, CUDA_R_16F, dim, matrix, CUDA_R_16F, dim, &beta, result, CUDA_R_32F,
            dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); });
        hash_output(hash, result, count); CHECK(cudaFree(matrix)); CHECK(cublasDestroy(handle));
    } else return 2;
    std::printf("{\"mode\":\"%s\",\"checksum_hex\":\"%016" PRIx64 "\",\"kernel_ms\":%.9g}\n", mode.c_str(), hash, ms);
}
