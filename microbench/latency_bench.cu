#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr int kWarmupIterations = 2;
constexpr std::size_t kCacheLineBytes = 128;
constexpr std::size_t kWordsPerCacheLine =
    kCacheLineBytes / sizeof(uint32_t);
constexpr int kSharedNodes = 32 * 1024 / kCacheLineBytes;

void check_cuda(cudaError_t status, const char* expression) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure at %s: %s\n", expression,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(expression) check_cuda((expression), #expression)

__global__ void pointer_chase_global(const uint32_t* data, int iterations,
                                     uint64_t* cycles, uint32_t* result) {
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }
  uint32_t index = 0;
  const uint64_t begin = clock64();
  for (int iteration = 0; iteration < iterations; ++iteration) {
    index = data[index * kWordsPerCacheLine];
  }
  const uint64_t end = clock64();
  *cycles = end - begin;
  *result = index;
}

__global__ void pointer_chase_shared(const uint32_t* source, int nodes,
                                     int iterations, uint64_t* cycles,
                                     uint32_t* result) {
  extern __shared__ uint32_t shared[];
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }
  for (int index = 0; index < nodes * kWordsPerCacheLine; ++index) {
    shared[index] = source[index];
  }
  __syncthreads();
  uint32_t current = 0;
  const uint64_t begin = clock64();
  for (int iteration = 0; iteration < iterations; ++iteration) {
    current = shared[current * kWordsPerCacheLine];
  }
  const uint64_t end = clock64();
  *cycles = end - begin;
  *result = current;
}

struct Measurement {
  const char* name;
  std::size_t bytes;
  uint64_t cycles;
  double cycles_per_access;
  float event_milliseconds;
  uint32_t result;
};

std::vector<uint32_t> make_cacheline_ring(std::size_t bytes, uint32_t seed) {
  if (bytes % kCacheLineBytes != 0) {
    std::fprintf(stderr, "working set must be aligned to 128 bytes\n");
    std::exit(EXIT_FAILURE);
  }
  const std::size_t nodes = bytes / kCacheLineBytes;
  std::vector<uint32_t> permutation(nodes);
  std::iota(permutation.begin(), permutation.end(), 0U);
  std::mt19937 generator(seed);
  for (std::size_t remaining = nodes; remaining > 1; --remaining) {
    std::uniform_int_distribution<std::size_t> distribution(0, remaining - 1);
    const std::size_t selected = distribution(generator);
    std::swap(permutation[remaining - 1], permutation[selected]);
  }

  std::vector<uint32_t> next(bytes / sizeof(uint32_t), 0U);
  for (std::size_t index = 0; index < nodes; ++index) {
    next[permutation[index] * kWordsPerCacheLine] =
        permutation[(index + 1) % nodes];
  }
  return next;
}

Measurement measure_global(const char* name, std::size_t bytes,
                           int iterations, uint32_t seed,
                           int warmup_iterations = kWarmupIterations) {
  const std::vector<uint32_t> host_ring = make_cacheline_ring(bytes, seed);
  uint32_t* device_data = nullptr;
  uint64_t* device_cycles = nullptr;
  uint32_t* device_result = nullptr;
  CUDA_CHECK(cudaMalloc(&device_data, bytes));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&device_result, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(device_data, host_ring.data(), bytes,
                        cudaMemcpyHostToDevice));

  for (int warmup = 0; warmup < warmup_iterations; ++warmup) {
    pointer_chase_global<<<1, 1>>>(device_data, iterations, device_cycles,
                                   device_result);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t begin_event = nullptr;
  cudaEvent_t end_event = nullptr;
  CUDA_CHECK(cudaEventCreate(&begin_event));
  CUDA_CHECK(cudaEventCreate(&end_event));
  CUDA_CHECK(cudaEventRecord(begin_event));
  pointer_chase_global<<<1, 1>>>(device_data, iterations, device_cycles,
                                 device_result);
  CUDA_CHECK(cudaEventRecord(end_event));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(end_event));
  float milliseconds = 0.0F;
  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin_event, end_event));

  uint64_t cycles = 0;
  uint32_t result = 0;
  CUDA_CHECK(cudaMemcpy(&cycles, device_cycles, sizeof(cycles),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&result, device_result, sizeof(result),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaEventDestroy(begin_event));
  CUDA_CHECK(cudaEventDestroy(end_event));
  CUDA_CHECK(cudaFree(device_data));
  CUDA_CHECK(cudaFree(device_cycles));
  CUDA_CHECK(cudaFree(device_result));
  return {name, bytes, cycles, static_cast<double>(cycles) / iterations,
          milliseconds, result};
}

Measurement measure_shared() {
  constexpr int elements = kSharedNodes;
  constexpr int iterations = 100000;
  const std::vector<uint32_t> host_ring =
      make_cacheline_ring(elements * kCacheLineBytes, 0x1004U);
  uint32_t* device_source = nullptr;
  uint64_t* device_cycles = nullptr;
  uint32_t* device_result = nullptr;
  CUDA_CHECK(cudaMalloc(&device_source, host_ring.size() * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(device_source, host_ring.data(),
                        host_ring.size() * sizeof(uint32_t),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&device_result, sizeof(uint32_t)));

  const std::size_t shared_bytes =
      elements * kWordsPerCacheLine * sizeof(uint32_t);
  for (int warmup = 0; warmup < kWarmupIterations; ++warmup) {
    pointer_chase_shared<<<1, 1, shared_bytes>>>(
        device_source, elements, iterations, device_cycles, device_result);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t begin_event = nullptr;
  cudaEvent_t end_event = nullptr;
  CUDA_CHECK(cudaEventCreate(&begin_event));
  CUDA_CHECK(cudaEventCreate(&end_event));
  CUDA_CHECK(cudaEventRecord(begin_event));
  pointer_chase_shared<<<1, 1, shared_bytes>>>(
      device_source, elements, iterations, device_cycles, device_result);
  CUDA_CHECK(cudaEventRecord(end_event));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(end_event));
  float milliseconds = 0.0F;
  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin_event, end_event));

  uint64_t cycles = 0;
  uint32_t result = 0;
  CUDA_CHECK(cudaMemcpy(&cycles, device_cycles, sizeof(cycles),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&result, device_result, sizeof(result),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaEventDestroy(begin_event));
  CUDA_CHECK(cudaEventDestroy(end_event));
  CUDA_CHECK(cudaFree(device_source));
  CUDA_CHECK(cudaFree(device_cycles));
  CUDA_CHECK(cudaFree(device_result));
  return {"shared_memory", elements * kCacheLineBytes, cycles,
          static_cast<double>(cycles) / iterations, milliseconds, result};
}

void print_measurement(const Measurement& measurement, int iterations) {
  std::printf(
      "%s,bytes=%zu,iterations=%d,clock_cycles=%llu,cycles_per_access=%.3f,event_ms=%.6f,result=%u\n",
      measurement.name, measurement.bytes, iterations,
      static_cast<unsigned long long>(measurement.cycles),
      measurement.cycles_per_access, measurement.event_milliseconds,
      measurement.result);
}

}  // namespace

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  cudaDeviceProp properties{};
  CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
  std::printf(
      "device=%s,compute_capability=%d.%d,global_memory=%zu,l2_bytes=%d,sm_count=%d\n",
      properties.name, properties.major, properties.minor,
      properties.totalGlobalMem, properties.l2CacheSize,
      properties.multiProcessorCount);

  const Measurement l1 = measure_global("l1_pointer_chase", 32 * 1024,
                                        100000, 0x1001U);
  const Measurement l2 = measure_global("l2_pointer_chase", 8 * 1024 * 1024,
                                        200000, 0x1002U);
  const Measurement dram = measure_global("dram_pointer_chase",
                                          256 * 1024 * 1024,
                                          256 * 1024 * 1024 / kCacheLineBytes,
                                          0x1003U, 0);
  const Measurement shared = measure_shared();
  print_measurement(l1, 100000);
  print_measurement(l2, 200000);
  print_measurement(dram, 256 * 1024 * 1024 / kCacheLineBytes);
  print_measurement(shared, 100000);
  return 0;
}
