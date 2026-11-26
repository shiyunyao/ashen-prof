#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kRows = 1024;
constexpr int kColumns = 1024;
constexpr int kScaleGroupSize = 32;

struct Matrix {
  uint32_t* packed;
  __half* scales;
  int packed_columns;
  int scale_groups;
};

void check_cuda(cudaError_t status, const char* expression) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure at %s: %s\n", expression,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(expression) check_cuda((expression), #expression)

__device__ inline float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__global__ void down_proj_wave_kernel(Matrix matrix, const float* input,
                                      float* output,
                                      unsigned long long* clock_value) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * 8 + warp;
  if (row >= kRows) {
    return;
  }
  const unsigned long long begin = clock64();
  float accumulator = 0.0F;
  const std::size_t row_offset =
      static_cast<std::size_t>(row) * matrix.packed_columns;
  const std::size_t scale_offset =
      static_cast<std::size_t>(row) * matrix.scale_groups;
  for (int packed_index = lane; packed_index < matrix.packed_columns;
       packed_index += 32) {
    const uint32_t packed_value = matrix.packed[row_offset + packed_index];
    const int first_column = packed_index * 8;
    const float scale = __half2float(matrix.scales[scale_offset + packed_index / 4]);
#pragma unroll
    for (int nibble = 0; nibble < 8; ++nibble) {
      const int column = first_column + nibble;
      const int quantized = static_cast<int>((packed_value >> (nibble * 4)) &
                                             0xFU) -
                            8;
      accumulator = fmaf(static_cast<float>(quantized) * scale,
                          input[column], accumulator);
    }
  }
  accumulator = warp_sum(accumulator);
  if (lane == 0) {
    output[row] = accumulator;
    if (row == 0) {
      *clock_value = clock64() - begin;
    }
  }
}

}  // namespace

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  Matrix matrix{};
  matrix.packed_columns = (kColumns + 7) / 8;
  matrix.scale_groups = (kColumns + kScaleGroupSize - 1) / kScaleGroupSize;
  const std::size_t packed_bytes = static_cast<std::size_t>(kRows) *
                                   matrix.packed_columns * sizeof(uint32_t);
  const std::size_t scale_bytes = static_cast<std::size_t>(kRows) *
                                  matrix.scale_groups * sizeof(__half);
  CUDA_CHECK(cudaMalloc(&matrix.packed, packed_bytes));
  CUDA_CHECK(cudaMalloc(&matrix.scales, scale_bytes));
  CUDA_CHECK(cudaMemset(matrix.packed, 0x11, packed_bytes));
  CUDA_CHECK(cudaMemset(matrix.scales, 0, scale_bytes));
  float* input = nullptr;
  float* output = nullptr;
  unsigned long long* clock_value = nullptr;
  CUDA_CHECK(cudaMalloc(&input, kColumns * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&output, kRows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&clock_value, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(input, 0, kColumns * sizeof(float)));
  CUDA_CHECK(cudaMemset(output, 0, kRows * sizeof(float)));
  CUDA_CHECK(cudaMemset(clock_value, 0, sizeof(unsigned long long)));
  const int blocks = (kRows + 7) / 8;
  for (int warmup = 0; warmup < 2; ++warmup) {
    down_proj_wave_kernel<<<blocks, 256>>>(matrix, input, output, clock_value);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t begin_event = nullptr;
  cudaEvent_t end_event = nullptr;
  CUDA_CHECK(cudaEventCreate(&begin_event));
  CUDA_CHECK(cudaEventCreate(&end_event));
  CUDA_CHECK(cudaEventRecord(begin_event));
  down_proj_wave_kernel<<<blocks, 256>>>(matrix, input, output, clock_value);
  CUDA_CHECK(cudaEventRecord(end_event));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(end_event));
  float event_ms = 0.0F;
  unsigned long long host_clock = 0;
  CUDA_CHECK(cudaEventElapsedTime(&event_ms, begin_event, end_event));
  CUDA_CHECK(cudaMemcpy(&host_clock, clock_value, sizeof(host_clock),
                        cudaMemcpyDeviceToHost));
  std::printf("down_proj_wave,rows=%d,columns=%d,blocks=%d,clock_cycles=%llu,event_ms=%.6f\n",
              kRows, kColumns, blocks, host_clock, event_ms);
  CUDA_CHECK(cudaEventDestroy(begin_event));
  CUDA_CHECK(cudaEventDestroy(end_event));
  CUDA_CHECK(cudaFree(matrix.packed));
  CUDA_CHECK(cudaFree(matrix.scales));
  CUDA_CHECK(cudaFree(input));
  CUDA_CHECK(cudaFree(output));
  CUDA_CHECK(cudaFree(clock_value));
  return 0;
}
