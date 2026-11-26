#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kAttentionHeads = 2;
constexpr int kAttentionSequence = 64;
constexpr int kAttentionDimension = 32;
constexpr int kAttentionTile = 16;
constexpr int kDequantRows = 1024;
constexpr int kDequantColumns = 1024;
constexpr int kPackedValues = 8;

void check_cuda(cudaError_t status, const char* expression) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure at %s: %s\n", expression,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(expression) check_cuda((expression), #expression)

__global__ void tiled_attention_naive(
    const float* query, const float* key, const float* value, float* scores,
    float* output, int heads, int sequence, int dimension,
    unsigned long long* cycles) {
  const int linear_row = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_rows = heads * sequence;
  if (linear_row >= total_rows) {
    return;
  }
  const int head = linear_row / sequence;
  const int row = linear_row % sequence;
  const float scale = rsqrtf(static_cast<float>(dimension));
  const float* query_row = query + (head * sequence + row) * dimension;
  const float* key_head = key + head * sequence * dimension;
  const float* value_head = value + head * sequence * dimension;
  float* score_row = scores + (head * sequence + row) * sequence;
  float* output_row = output + (head * sequence + row) * dimension;
  const unsigned long long begin = clock64();

  for (int column = 0; column < sequence; ++column) {
    float dot = 0.0F;
    for (int index = 0; index < dimension; ++index) {
      dot = fmaf(query_row[index], key_head[column * dimension + index], dot);
    }
    score_row[column] = dot * scale;
  }

  float maximum = -FLT_MAX;
  for (int column = 0; column < sequence; ++column) {
    maximum = fmaxf(maximum, score_row[column]);
  }
  float denominator = 0.0F;
  for (int column = 0; column < sequence; ++column) {
    const float probability = expf(score_row[column] - maximum);
    score_row[column] = probability;
    denominator += probability;
  }
  for (int index = 0; index < dimension; ++index) {
    float result = 0.0F;
    for (int column = 0; column < sequence; ++column) {
      result = fmaf(score_row[column], value_head[column * dimension + index],
                    result);
    }
    output_row[index] = result / denominator;
  }

  const unsigned long long end = clock64();
  if (linear_row == 0) {
    *cycles = end - begin;
  }
}

__global__ void tiled_attention_optimized(
    const float* query, const float* key, const float* value, float* output,
    int heads, int sequence, int dimension,
    unsigned long long* cycles) {
  const int head = blockIdx.x;
  const int row = threadIdx.x;
  if (head >= heads || row >= sequence) {
    return;
  }

  __shared__ float key_tile[kAttentionTile][kAttentionDimension];
  __shared__ float value_tile[kAttentionTile][kAttentionDimension];
  const float scale = rsqrtf(static_cast<float>(dimension));
  const float* query_row = query + (head * sequence + row) * dimension;
  float output_accumulator[kAttentionDimension] = {};
  float maximum = -FLT_MAX;
  float denominator = 0.0F;
  const unsigned long long begin = clock64();

  for (int tile_start = 0; tile_start < sequence;
       tile_start += kAttentionTile) {
    for (int index = row; index < kAttentionTile * dimension; index += sequence) {
      const int tile_row = index / dimension;
      const int tile_column = index % dimension;
      const int global_row = tile_start + tile_row;
      key_tile[tile_row][tile_column] =
          key[(head * sequence + global_row) * dimension + tile_column];
      value_tile[tile_row][tile_column] =
          value[(head * sequence + global_row) * dimension + tile_column];
    }
    __syncthreads();

    for (int tile_row = 0; tile_row < kAttentionTile; ++tile_row) {
      float score = 0.0F;
      for (int index = 0; index < dimension; ++index) {
        score = fmaf(query_row[index], key_tile[tile_row][index], score);
      }
      score *= scale;
      const float new_max = fmaxf(maximum, score);
      const float old_scale = maximum == -FLT_MAX ? 0.0F
                                                  : expf(maximum - new_max);
      const float score_scale = expf(score - new_max);
      for (int index = 0; index < dimension; ++index) {
        output_accumulator[index] =
            output_accumulator[index] * old_scale +
            score_scale * value_tile[tile_row][index];
      }
      denominator = denominator * old_scale + score_scale;
      maximum = new_max;
    }
    __syncthreads();
  }

  float* output_row = output + (head * sequence + row) * dimension;
  for (int index = 0; index < dimension; ++index) {
    output_row[index] = output_accumulator[index] / denominator;
  }
  const unsigned long long end = clock64();
  if (head == 0 && row == 0) {
    *cycles = end - begin;
  }
}

__device__ float unpack_word_naive(uint32_t word, const float* activation,
                                   int base_index) {
  float result = 0.0F;
  for (int nibble = 0; nibble < kPackedValues; ++nibble) {
    const int value = static_cast<int>((word >> (nibble * 4)) & 0xFU) - 8;
    result = fmaf(static_cast<float>(value), activation[base_index + nibble],
                  result);
  }
  return result;
}

__global__ void dequant_gemv_naive(const uint32_t* packed_weights,
                                   const float* activation, const float* scales,
                                   float* output, int rows, int columns,
                                   unsigned long long* cycles) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const int packed_columns = columns / kPackedValues;
  const uint32_t* row_weights = packed_weights + row * packed_columns;
  const unsigned long long begin = clock64();
  float sum = 0.0F;
  for (int word_index = 0; word_index < packed_columns; ++word_index) {
    sum += unpack_word_naive(row_weights[word_index], activation,
                             word_index * kPackedValues) * scales[row];
  }
  output[row] = sum;
  const unsigned long long end = clock64();
  if (row == 0) {
    *cycles = end - begin;
  }
}

__device__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__device__ float unpack_word_vectorized(uint32_t word, const float* activation,
                                        int base_index, float scale) {
  float result = 0.0F;
#pragma unroll
  for (int nibble = 0; nibble < kPackedValues; ++nibble) {
    const int value = static_cast<int>((word >> (nibble * 4)) & 0xFU) - 8;
    result = fmaf(static_cast<float>(value) * scale,
                  activation[base_index + nibble], result);
  }
  return result;
}

__global__ void dequant_gemv_optimized(const uint32_t* packed_weights,
                                       const float* activation,
                                       const float* scales, float* output,
                                       int rows, int columns,
                                       unsigned long long* cycles) {
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (row >= rows) {
    return;
  }
  const int packed_columns = columns / kPackedValues;
  const int vector_columns = packed_columns / 4;
  const uint4* row_weights = reinterpret_cast<const uint4*>(
      packed_weights + row * packed_columns);
  const float scale = scales[row];
  const unsigned long long begin = clock64();
  float sum = 0.0F;
  for (int vector_index = lane; vector_index < vector_columns;
       vector_index += 32) {
    const uint4 words = row_weights[vector_index];
    const int base_index = vector_index * 4 * kPackedValues;
    sum += unpack_word_vectorized(words.x, activation, base_index, scale);
    sum += unpack_word_vectorized(words.y, activation,
                                  base_index + kPackedValues, scale);
    sum += unpack_word_vectorized(words.z, activation,
                                  base_index + 2 * kPackedValues, scale);
    sum += unpack_word_vectorized(words.w, activation,
                                  base_index + 3 * kPackedValues, scale);
  }
  sum = warp_sum(sum);
  if (lane == 0) {
    output[row] = sum;
  }
  const unsigned long long end = clock64();
  if (row == 0 && lane == 0) {
    *cycles = end - begin;
  }
}

template <typename Launch>
void run_kernel(const char* name, const char* variant, Launch launch,
                unsigned long long* device_cycles,
                unsigned long long* host_cycles, float* event_ms) {
  for (int warmup = 0; warmup < 2; ++warmup) {
    launch();
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t begin_event = nullptr;
  cudaEvent_t end_event = nullptr;
  CUDA_CHECK(cudaEventCreate(&begin_event));
  CUDA_CHECK(cudaEventCreate(&end_event));
  CUDA_CHECK(cudaEventRecord(begin_event));
  launch();
  CUDA_CHECK(cudaEventRecord(end_event));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(end_event));
  CUDA_CHECK(cudaEventElapsedTime(event_ms, begin_event, end_event));
  CUDA_CHECK(cudaMemcpy(host_cycles, device_cycles, sizeof(*host_cycles),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaEventDestroy(begin_event));
  CUDA_CHECK(cudaEventDestroy(end_event));
  std::printf("%s,%s,clock_cycles=%llu,event_ms=%.6f\n", name, variant,
              static_cast<unsigned long long>(*host_cycles), *event_ms);
}

void initialize(std::vector<float>* values, float scale) {
  for (std::size_t index = 0; index < values->size(); ++index) {
    (*values)[index] = scale * static_cast<float>((index % 97) + 1);
  }
}

void run_attention(const char* variant) {
  const std::size_t tensor_elements =
      static_cast<std::size_t>(kAttentionHeads) * kAttentionSequence *
      kAttentionDimension;
  const std::size_t score_elements =
      static_cast<std::size_t>(kAttentionHeads) * kAttentionSequence *
      kAttentionSequence;
  std::vector<float> host_query(tensor_elements);
  std::vector<float> host_key(tensor_elements);
  std::vector<float> host_value(tensor_elements);
  initialize(&host_query, 0.001F);
  initialize(&host_key, 0.002F);
  initialize(&host_value, 0.003F);
  float* device_query = nullptr;
  float* device_key = nullptr;
  float* device_value = nullptr;
  float* device_scores = nullptr;
  float* device_output = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned long long host_cycles = 0;
  float event_ms = 0.0F;
  CUDA_CHECK(cudaMalloc(&device_query, tensor_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_key, tensor_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_value, tensor_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_output, tensor_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(device_query, host_query.data(),
                        tensor_elements * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_key, host_key.data(),
                        tensor_elements * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_value, host_value.data(),
                        tensor_elements * sizeof(float), cudaMemcpyHostToDevice));
  if (std::strcmp(variant, "naive") == 0) {
    CUDA_CHECK(cudaMalloc(&device_scores, score_elements * sizeof(float)));
    run_kernel(
        "tiled_attention", variant,
        [&] {
          tiled_attention_naive<<<kAttentionHeads, kAttentionSequence>>>(
              device_query, device_key, device_value, device_scores,
              device_output, kAttentionHeads, kAttentionSequence,
              kAttentionDimension, device_cycles);
        },
        device_cycles, &host_cycles, &event_ms);
  } else {
    run_kernel(
        "tiled_attention", variant,
        [&] {
          tiled_attention_optimized<<<kAttentionHeads, kAttentionSequence>>>(
              device_query, device_key, device_value, device_output,
              kAttentionHeads, kAttentionSequence, kAttentionDimension,
              device_cycles);
        },
        device_cycles, &host_cycles, &event_ms);
  }
  CUDA_CHECK(cudaFree(device_query));
  CUDA_CHECK(cudaFree(device_key));
  CUDA_CHECK(cudaFree(device_value));
  CUDA_CHECK(cudaFree(device_scores));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_cycles));
}

void run_dequant_gemv(const char* variant) {
  const int packed_columns = kDequantColumns / kPackedValues;
  const std::size_t packed_elements =
      static_cast<std::size_t>(kDequantRows) * packed_columns;
  std::vector<uint32_t> host_weights(packed_elements);
  for (std::size_t index = 0; index < host_weights.size(); ++index) {
    uint32_t word = 0;
    for (int nibble = 0; nibble < kPackedValues; ++nibble) {
      word |= static_cast<uint32_t>((index + nibble) & 0xF) << (nibble * 4);
    }
    host_weights[index] = word;
  }
  std::vector<float> host_activation(kDequantColumns);
  std::vector<float> host_scales(kDequantRows, 0.01F);
  initialize(&host_activation, 0.001F);
  uint32_t* device_weights = nullptr;
  float* device_activation = nullptr;
  float* device_scales = nullptr;
  float* device_output = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned long long host_cycles = 0;
  float event_ms = 0.0F;
  CUDA_CHECK(cudaMalloc(&device_weights, packed_elements * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&device_activation, kDequantColumns * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_scales, kDequantRows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_output, kDequantRows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(device_weights, host_weights.data(),
                        packed_elements * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_activation, host_activation.data(),
                        kDequantColumns * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_scales, host_scales.data(),
                        kDequantRows * sizeof(float), cudaMemcpyHostToDevice));
  if (std::strcmp(variant, "naive") == 0) {
    run_kernel(
        "dequant_gemv", variant,
        [&] {
          dequant_gemv_naive<<<(kDequantRows + 255) / 256, 256>>>(
              device_weights, device_activation, device_scales, device_output,
              kDequantRows, kDequantColumns, device_cycles);
        },
        device_cycles, &host_cycles, &event_ms);
  } else {
    run_kernel(
        "dequant_gemv", variant,
        [&] {
          dequant_gemv_optimized<<<(kDequantRows * 32 + 255) / 256, 256>>>(
              device_weights, device_activation, device_scales, device_output,
              kDequantRows, kDequantColumns, device_cycles);
        },
        device_cycles, &host_cycles, &event_ms);
  }
  CUDA_CHECK(cudaFree(device_weights));
  CUDA_CHECK(cudaFree(device_activation));
  CUDA_CHECK(cudaFree(device_scales));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_cycles));
}

}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr,
                 "usage: %s <tiled_attention|dequant_gemv> <naive|optimized>\n",
                 argv[0]);
    return EXIT_FAILURE;
  }
  CUDA_CHECK(cudaSetDevice(0));
  const std::string workload = argv[1];
  const std::string variant = argv[2];
  if (workload == "tiled_attention") {
    run_attention(variant.c_str());
  } else if (workload == "dequant_gemv") {
    run_dequant_gemv(variant.c_str());
  } else {
    std::fprintf(stderr, "unknown workload: %s\n", workload.c_str());
    return EXIT_FAILURE;
  }
  return 0;
}
