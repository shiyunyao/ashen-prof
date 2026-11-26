#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kNumLayers = 28;
constexpr int kHiddenSize = 3584;
constexpr int kIntermediateSize = 18944;
constexpr int kQueryHeads = 28;
constexpr int kKvHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kQkvSize = (kQueryHeads + 2 * kKvHeads) * kHeadDim;
constexpr int kVocabSize = 152064;
constexpr int kMaxSequenceLength = 4096;
constexpr int kScaleGroupSize = 32;
constexpr int kGraphKernelCount = kNumLayers * 9 + 1;
constexpr int kAttentionSplits512 = 4;
constexpr int kAttentionSplits4096 = 16;
constexpr int kMaxAttentionSplits = kAttentionSplits4096;
constexpr std::size_t kFlushBytes = 256ULL * 1024ULL * 1024ULL;

struct DeviceMatrix {
  uint32_t* packed = nullptr;
  __half* scales = nullptr;
  int rows = 0;
  int columns = 0;
  int packed_columns = 0;
  int scale_groups = 0;
};

struct LayerWeights {
  DeviceMatrix qkv;
  DeviceMatrix o_proj;
  DeviceMatrix gate_up;
  DeviceMatrix down;
  __half* norm_attn = nullptr;
  __half* norm_mlp = nullptr;
};

struct DeviceBuffers {
  float* input = nullptr;
  float* norm = nullptr;
  float* qkv = nullptr;
  float* attention = nullptr;
  float* projected = nullptr;
  float* gate_up = nullptr;
  float* mlp = nullptr;
  float* down = nullptr;
  float* logits = nullptr;
  float* attention_partial_max = nullptr;
  float* attention_partial_sum = nullptr;
  float* attention_partial_output = nullptr;
  __half* kv_cache = nullptr;
  uint32_t* flush_buffer = nullptr;
  unsigned long long* flush_sink = nullptr;
};

struct HarnessContext {
  std::vector<LayerWeights> layers;
  DeviceMatrix lm_head;
  DeviceBuffers buffers;
  std::size_t matrix_bytes = 0;
  std::size_t kv_bytes = 0;
  std::size_t auxiliary_bytes = 0;
};

void check_cuda(cudaError_t status, const char* expression) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure at %s: %s\n", expression,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(expression) check_cuda((expression), #expression)

__global__ void fill_half_kernel(__half* values, std::size_t count,
                                 __half value) {
  const std::size_t global_index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global_index < count) {
    values[global_index] = value;
  }
}

__global__ void cache_flush_kernel(const uint32_t* values, std::size_t count,
                                   unsigned long long* sink) {
  unsigned long long local_sum = 0;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
       index < count; index += stride) {
    local_sum += values[index];
  }
  atomicAdd(sink, local_sum);
}

__device__ inline float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__device__ inline void w4a16_gemv_body(const DeviceMatrix& matrix,
                                       const float* input, float* output) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int output_row = blockIdx.x * 8 + warp;
  if (output_row >= matrix.rows) {
    return;
  }
  float accumulator = 0.0F;
  const std::size_t row_offset =
      static_cast<std::size_t>(output_row) * matrix.packed_columns;
  const std::size_t scale_offset =
      static_cast<std::size_t>(output_row) * matrix.scale_groups;
  for (int packed_index = lane; packed_index < matrix.packed_columns;
       packed_index += 32) {
    const uint32_t packed_value = matrix.packed[row_offset + packed_index];
    const int first_column = packed_index * 8;
    const int scale_index = packed_index / 4;
    const float scale = __half2float(matrix.scales[scale_offset + scale_index]);
#pragma unroll
    for (int nibble = 0; nibble < 8; ++nibble) {
      const int column = first_column + nibble;
      if (column < matrix.columns) {
        const int quantized = static_cast<int>((packed_value >> (nibble * 4)) &
                                               0xFU) -
                              8;
        accumulator = fmaf(static_cast<float>(quantized) * scale,
                            input[column], accumulator);
      }
    }
  }
  accumulator = warp_sum(accumulator);
  if (lane == 0) {
    output[output_row] = accumulator;
  }
}

__global__ void qkv_proj_kernel(DeviceMatrix matrix, const float* input,
                                float* output) {
  w4a16_gemv_body(matrix, input, output);
}

__global__ void o_proj_kernel(DeviceMatrix matrix, const float* input,
                              float* output) {
  w4a16_gemv_body(matrix, input, output);
}

__global__ void gate_up_proj_kernel(DeviceMatrix matrix, const float* input,
                                    float* output) {
  w4a16_gemv_body(matrix, input, output);
}

__global__ void down_proj_kernel(DeviceMatrix matrix, const float* input,
                                 float* output) {
  w4a16_gemv_body(matrix, input, output);
}

__global__ void lm_head_kernel(DeviceMatrix matrix, const float* input,
                               float* output) {
  w4a16_gemv_body(matrix, input, output);
}

__device__ inline void reduce_block_sum(float* values) {
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (threadIdx.x < stride) {
      values[threadIdx.x] += values[threadIdx.x + stride];
    }
  }
  __syncthreads();
}

__global__ void rmsnorm_attn_kernel(const float* input, float* output,
                                    const __half* scale) {
  __shared__ float partial[256];
  float sum = 0.0F;
  for (int index = threadIdx.x; index < kHiddenSize; index += blockDim.x) {
    const float value = input[index];
    sum = fmaf(value, value, sum);
  }
  partial[threadIdx.x] = sum;
  reduce_block_sum(partial);
  const float inverse = rsqrtf(partial[0] / kHiddenSize + 1.0e-5F);
  for (int index = threadIdx.x; index < kHiddenSize; index += blockDim.x) {
    output[index] = input[index] * inverse * __half2float(scale[index]);
  }
}

__global__ void rmsnorm_mlp_kernel(const float* input, float* output,
                                   const __half* scale) {
  __shared__ float partial[256];
  float sum = 0.0F;
  for (int index = threadIdx.x; index < kHiddenSize; index += blockDim.x) {
    const float value = input[index];
    sum = fmaf(value, value, sum);
  }
  partial[threadIdx.x] = sum;
  reduce_block_sum(partial);
  const float inverse = rsqrtf(partial[0] / kHiddenSize + 1.0e-5F);
  for (int index = threadIdx.x; index < kHiddenSize; index += blockDim.x) {
    output[index] = input[index] * inverse * __half2float(scale[index]);
  }
}

__global__ void silu_mul_kernel(const float* gate_up, float* output) {
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < kIntermediateSize; index += blockDim.x * gridDim.x) {
    const float gate = gate_up[index];
    const float up = gate_up[kIntermediateSize + index];
    output[index] = (gate / (1.0F + expf(-gate))) * up;
  }
}

__host__ __device__ inline int attention_splits(int sequence_length) {
  return sequence_length == 512 ? kAttentionSplits512 : kAttentionSplits4096;
}

__host__ __device__ inline int attention_split_tokens(int sequence_length) {
  return sequence_length / attention_splits(sequence_length);
}

__global__ void decode_attention_splitk_kernel(
    const float* qkv, const __half* cache_key, const __half* cache_value,
    float* partial_maximum, float* partial_denominator,
    float* partial_output, int sequence_length, int num_splits) {
  extern __shared__ float scores[];
  __shared__ float warp_partials[4];
  const int split_index = blockIdx.x % num_splits;
  const int query_head = blockIdx.x / num_splits;
  const int lane = threadIdx.x;
  const int warp = lane >> 5;
  const int warp_lane = lane & 31;
  const int split_tokens = attention_split_tokens(sequence_length);
  const int token_begin = split_index * split_tokens;
  const int token_end = min(token_begin + split_tokens, sequence_length);
  const int kv_head = query_head / (kQueryHeads / kKvHeads);
  const float* query = qkv + query_head * kHeadDim;
  const float* current_key = qkv + kHiddenSize + kv_head * kHeadDim;
  const float* current_value = qkv + kHiddenSize + kKvHeads * kHeadDim +
                               kv_head * kHeadDim;
  const std::size_t cache_head_offset =
      static_cast<std::size_t>(kv_head) * kMaxSequenceLength * kHeadDim;
  const int partial_index = query_head * kMaxAttentionSplits + split_index;

  for (int token = token_begin; token < token_end; ++token) {
    float partial = 0.0F;
    const __half* key_base =
        cache_key + cache_head_offset + static_cast<std::size_t>(token) *
                                          kHeadDim;
    if (lane < kHeadDim) {
      const float key_value =
          token == sequence_length - 1
              ? current_key[lane]
              : __half2float(key_base[lane]);
      partial = query[lane] * key_value;
    }
    partial = warp_sum(partial);
    if (warp_lane == 0) {
      warp_partials[warp] = partial;
    }
    __syncthreads();
    if (lane == 0) {
      float dot = 0.0F;
      for (int partial_index = 0; partial_index < 4; ++partial_index) {
        dot += warp_partials[partial_index];
      }
      scores[token - token_begin] =
          dot * rsqrtf(static_cast<float>(kHeadDim));
    }
    __syncthreads();
  }

  float local_maximum = -FLT_MAX;
  if (lane == 0) {
    for (int token = 0; token < token_end - token_begin; ++token) {
      local_maximum = fmaxf(local_maximum, scores[token]);
    }
    float local_denominator = 0.0F;
    for (int token = 0; token < token_end - token_begin; ++token) {
      local_denominator += expf(scores[token] - local_maximum);
    }
    partial_maximum[partial_index] = local_maximum;
    partial_denominator[partial_index] = local_denominator;
  }
  __syncthreads();

  if (lane < kHeadDim) {
    float result = 0.0F;
    const __half* value_base =
        cache_value + cache_head_offset + static_cast<std::size_t>(token_begin) *
                                           kHeadDim;
    for (int token = token_begin; token < token_end; ++token) {
      const float value =
          token == sequence_length - 1
              ? current_value[lane]
              : __half2float(value_base[static_cast<std::size_t>(token -
                                                                  token_begin) *
                                             kHeadDim + lane]);
      result = fmaf(expf(scores[token - token_begin] - local_maximum), value,
                    result);
    }
    partial_output[static_cast<std::size_t>(partial_index) * kHeadDim + lane] =
        result;
  }
}

__global__ void decode_attention_reduce_kernel(
    const float* partial_maximum, const float* partial_denominator,
    const float* partial_output, float* output, int num_splits) {
  __shared__ float global_maximum;
  __shared__ float global_denominator;
  const int query_head = blockIdx.x;
  const int lane = threadIdx.x;
  if (lane == 0) {
    float maximum = -FLT_MAX;
    for (int split = 0; split < num_splits; ++split) {
      maximum = fmaxf(maximum, partial_maximum[query_head *
                                                 kMaxAttentionSplits + split]);
    }
    float denominator = 0.0F;
    for (int split = 0; split < num_splits; ++split) {
      const int index = query_head * kMaxAttentionSplits + split;
      denominator += expf(partial_maximum[index] - maximum) *
                     partial_denominator[index];
    }
    global_maximum = maximum;
    global_denominator = denominator;
  }
  __syncthreads();
  if (lane < kHeadDim) {
    float result = 0.0F;
    for (int split = 0; split < num_splits; ++split) {
      const int index = query_head * kMaxAttentionSplits + split;
      const float weight = expf(partial_maximum[index] - global_maximum) /
                           global_denominator;
      result = fmaf(weight,
                    partial_output[static_cast<std::size_t>(index) *
                                  kHeadDim + lane],
                    result);
    }
    output[query_head * kHeadDim + lane] = result;
  }
}

void allocate_matrix(DeviceMatrix* matrix, int rows, int columns,
                     std::size_t* total_bytes) {
  matrix->rows = rows;
  matrix->columns = columns;
  matrix->packed_columns = (columns + 7) / 8;
  matrix->scale_groups = (columns + kScaleGroupSize - 1) / kScaleGroupSize;
  const std::size_t packed_count = static_cast<std::size_t>(rows) *
                                   matrix->packed_columns;
  const std::size_t scale_count = static_cast<std::size_t>(rows) *
                                  matrix->scale_groups;
  const std::size_t packed_bytes = packed_count * sizeof(uint32_t);
  const std::size_t scale_bytes = scale_count * sizeof(__half);
  CUDA_CHECK(cudaMalloc(&matrix->packed, packed_bytes));
  CUDA_CHECK(cudaMalloc(&matrix->scales, scale_bytes));
  CUDA_CHECK(cudaMemset(matrix->packed, 0x11, packed_bytes));
  CUDA_CHECK(cudaMemset(matrix->scales, 0, scale_bytes));
  *total_bytes += packed_bytes + scale_bytes;
}

void allocate_norm(__half** values, std::size_t* total_bytes) {
  const std::size_t element_count = kHiddenSize;
  CUDA_CHECK(cudaMalloc(values, element_count * sizeof(__half)));
  const int blocks = static_cast<int>((element_count + 255) / 256);
  fill_half_kernel<<<blocks, 256>>>(*values, element_count, __float2half(1.0F));
  CUDA_CHECK(cudaGetLastError());
  *total_bytes += element_count * sizeof(__half);
}

void allocate_context(HarnessContext* context) {
  context->layers.resize(kNumLayers);
  for (LayerWeights& layer : context->layers) {
    allocate_matrix(&layer.qkv, kQkvSize, kHiddenSize, &context->matrix_bytes);
    allocate_matrix(&layer.o_proj, kHiddenSize, kHiddenSize,
                    &context->matrix_bytes);
    allocate_matrix(&layer.gate_up, 2 * kIntermediateSize, kHiddenSize,
                    &context->matrix_bytes);
    allocate_matrix(&layer.down, kHiddenSize, kIntermediateSize,
                    &context->matrix_bytes);
    allocate_norm(&layer.norm_attn, &context->matrix_bytes);
    allocate_norm(&layer.norm_mlp, &context->matrix_bytes);
  }
  allocate_matrix(&context->lm_head, kVocabSize, kHiddenSize,
                  &context->matrix_bytes);

  DeviceBuffers& buffers = context->buffers;
  CUDA_CHECK(cudaMalloc(&buffers.input, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.norm, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.qkv, kQkvSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.attention, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.projected, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.gate_up, 2 * kIntermediateSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.mlp, kIntermediateSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.down, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.logits, kVocabSize * sizeof(float)));
  const std::size_t partial_count =
      static_cast<std::size_t>(kQueryHeads) * kMaxAttentionSplits;
  CUDA_CHECK(cudaMalloc(&buffers.attention_partial_max,
                        partial_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.attention_partial_sum,
                        partial_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buffers.attention_partial_output,
                        partial_count * kHeadDim * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.input, 0, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.norm, 0, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.qkv, 0, kQkvSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.attention, 0, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.projected, 0, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.gate_up, 0,
                        2 * kIntermediateSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.mlp, 0, kIntermediateSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.down, 0, kHiddenSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.logits, 0, kVocabSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.attention_partial_max, 0,
                        partial_count * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.attention_partial_sum, 0,
                        partial_count * sizeof(float)));
  CUDA_CHECK(cudaMemset(buffers.attention_partial_output, 0,
                        partial_count * kHeadDim * sizeof(float)));

  context->kv_bytes = static_cast<std::size_t>(kNumLayers) * kKvHeads *
                      kMaxSequenceLength * kHeadDim * 2 * sizeof(__half);
  CUDA_CHECK(cudaMalloc(&buffers.kv_cache, context->kv_bytes));
  CUDA_CHECK(cudaMemset(buffers.kv_cache, 0, context->kv_bytes));
  CUDA_CHECK(cudaMalloc(&buffers.flush_buffer, kFlushBytes));
  CUDA_CHECK(cudaMemset(buffers.flush_buffer, 0x5A, kFlushBytes));
  CUDA_CHECK(cudaMalloc(&buffers.flush_sink, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(buffers.flush_sink, 0, sizeof(unsigned long long)));
  context->auxiliary_bytes = context->kv_bytes + kFlushBytes;
  CUDA_CHECK(cudaDeviceSynchronize());
}

void free_matrix(DeviceMatrix* matrix) {
  if (matrix->packed != nullptr) {
    CUDA_CHECK(cudaFree(matrix->packed));
  }
  if (matrix->scales != nullptr) {
    CUDA_CHECK(cudaFree(matrix->scales));
  }
  *matrix = DeviceMatrix{};
}

void free_context(HarnessContext* context) {
  for (LayerWeights& layer : context->layers) {
    free_matrix(&layer.qkv);
    free_matrix(&layer.o_proj);
    free_matrix(&layer.gate_up);
    free_matrix(&layer.down);
    if (layer.norm_attn != nullptr) {
      CUDA_CHECK(cudaFree(layer.norm_attn));
    }
    if (layer.norm_mlp != nullptr) {
      CUDA_CHECK(cudaFree(layer.norm_mlp));
    }
  }
  free_matrix(&context->lm_head);
  DeviceBuffers& buffers = context->buffers;
  if (buffers.input != nullptr) cudaFree(buffers.input);
  if (buffers.norm != nullptr) cudaFree(buffers.norm);
  if (buffers.qkv != nullptr) cudaFree(buffers.qkv);
  if (buffers.attention != nullptr) cudaFree(buffers.attention);
  if (buffers.projected != nullptr) cudaFree(buffers.projected);
  if (buffers.gate_up != nullptr) cudaFree(buffers.gate_up);
  if (buffers.mlp != nullptr) cudaFree(buffers.mlp);
  if (buffers.down != nullptr) cudaFree(buffers.down);
  if (buffers.logits != nullptr) cudaFree(buffers.logits);
  if (buffers.attention_partial_max != nullptr)
    cudaFree(buffers.attention_partial_max);
  if (buffers.attention_partial_sum != nullptr)
    cudaFree(buffers.attention_partial_sum);
  if (buffers.attention_partial_output != nullptr)
    cudaFree(buffers.attention_partial_output);
  if (buffers.kv_cache != nullptr) cudaFree(buffers.kv_cache);
  if (buffers.flush_buffer != nullptr) cudaFree(buffers.flush_buffer);
  if (buffers.flush_sink != nullptr) cudaFree(buffers.flush_sink);
  context->buffers = DeviceBuffers{};
}

__host__ __device__ inline int gemv_blocks(int rows) {
  return (rows + 7) / 8;
}

void launch_decode(const HarnessContext& context, int sequence_length,
                   cudaStream_t stream) {
  float* current = context.buffers.input;
  for (int layer_index = 0; layer_index < kNumLayers; ++layer_index) {
    const LayerWeights& layer = context.layers[layer_index];
    const std::size_t layer_cache_elements =
        static_cast<std::size_t>(kKvHeads) * kMaxSequenceLength * kHeadDim;
    __half* cache_key = context.buffers.kv_cache +
                        static_cast<std::size_t>(layer_index) *
                            layer_cache_elements * 2;
    __half* cache_value = cache_key + layer_cache_elements;
    rmsnorm_attn_kernel<<<1, 256, 0, stream>>>(current, context.buffers.norm,
                                               layer.norm_attn);
    qkv_proj_kernel<<<gemv_blocks(layer.qkv.rows), 256, 0, stream>>>(
        layer.qkv, context.buffers.norm, context.buffers.qkv);
    const int num_splits = attention_splits(sequence_length);
    const int split_tokens = attention_split_tokens(sequence_length);
    decode_attention_splitk_kernel<<<kQueryHeads * num_splits, kHeadDim,
                                     split_tokens * sizeof(float), stream>>>(
        context.buffers.qkv, cache_key, cache_value,
        context.buffers.attention_partial_max,
        context.buffers.attention_partial_sum,
        context.buffers.attention_partial_output, sequence_length, num_splits);
    decode_attention_reduce_kernel<<<kQueryHeads, kHeadDim, 0, stream>>>(
        context.buffers.attention_partial_max,
        context.buffers.attention_partial_sum,
        context.buffers.attention_partial_output, context.buffers.attention,
        num_splits);
    o_proj_kernel<<<gemv_blocks(layer.o_proj.rows), 256, 0, stream>>>(
        layer.o_proj, context.buffers.attention, context.buffers.projected);
    rmsnorm_mlp_kernel<<<1, 256, 0, stream>>>(context.buffers.projected,
                                              context.buffers.norm,
                                              layer.norm_mlp);
    gate_up_proj_kernel<<<gemv_blocks(layer.gate_up.rows), 256, 0, stream>>>(
        layer.gate_up, context.buffers.norm, context.buffers.gate_up);
    silu_mul_kernel<<<(kIntermediateSize + 255) / 256, 256, 0, stream>>>(
        context.buffers.gate_up, context.buffers.mlp);
    down_proj_kernel<<<gemv_blocks(layer.down.rows), 256, 0, stream>>>(
        layer.down, context.buffers.mlp, context.buffers.down);
    current = context.buffers.down;
  }
  lm_head_kernel<<<gemv_blocks(context.lm_head.rows), 256, 0, stream>>>(
      context.lm_head, current, context.buffers.logits);
}

void launch_single(const HarnessContext& context, const std::string& operation,
                   int sequence_length, int layer_index, cudaStream_t stream) {
  const LayerWeights& layer = context.layers[layer_index];
  const std::size_t layer_cache_elements =
      static_cast<std::size_t>(kKvHeads) * kMaxSequenceLength * kHeadDim;
  __half* cache_key = context.buffers.kv_cache +
                      static_cast<std::size_t>(layer_index) *
                          layer_cache_elements * 2;
  __half* cache_value = cache_key + layer_cache_elements;
  if (operation == "rmsnorm_attn") {
    rmsnorm_attn_kernel<<<1, 256, 0, stream>>>(context.buffers.input,
                                               context.buffers.norm,
                                               layer.norm_attn);
  } else if (operation == "qkv_proj") {
    qkv_proj_kernel<<<gemv_blocks(layer.qkv.rows), 256, 0, stream>>>(
        layer.qkv, context.buffers.input, context.buffers.qkv);
  } else if (operation == "decode_attention_splitk") {
    const int num_splits = attention_splits(sequence_length);
    const int split_tokens = attention_split_tokens(sequence_length);
    decode_attention_splitk_kernel<<<kQueryHeads * num_splits, kHeadDim,
                                     split_tokens * sizeof(float), stream>>>(
        context.buffers.qkv, cache_key, cache_value,
        context.buffers.attention_partial_max,
        context.buffers.attention_partial_sum,
        context.buffers.attention_partial_output, sequence_length, num_splits);
  } else if (operation == "decode_attention_reduce") {
    decode_attention_reduce_kernel<<<kQueryHeads, kHeadDim, 0, stream>>>(
        context.buffers.attention_partial_max,
        context.buffers.attention_partial_sum,
        context.buffers.attention_partial_output, context.buffers.attention,
        attention_splits(sequence_length));
  } else if (operation == "o_proj") {
    o_proj_kernel<<<gemv_blocks(layer.o_proj.rows), 256, 0, stream>>>(
        layer.o_proj, context.buffers.input, context.buffers.projected);
  } else if (operation == "rmsnorm_mlp") {
    rmsnorm_mlp_kernel<<<1, 256, 0, stream>>>(context.buffers.input,
                                              context.buffers.norm,
                                              layer.norm_mlp);
  } else if (operation == "gate_up_proj") {
    gate_up_proj_kernel<<<gemv_blocks(layer.gate_up.rows), 256, 0, stream>>>(
        layer.gate_up, context.buffers.input, context.buffers.gate_up);
  } else if (operation == "silu_mul") {
    silu_mul_kernel<<<(kIntermediateSize + 255) / 256, 256, 0, stream>>>(
        context.buffers.gate_up, context.buffers.mlp);
  } else if (operation == "down_proj") {
    down_proj_kernel<<<gemv_blocks(layer.down.rows), 256, 0, stream>>>(
        layer.down, context.buffers.input, context.buffers.down);
  } else if (operation == "lm_head") {
    lm_head_kernel<<<gemv_blocks(context.lm_head.rows), 256, 0, stream>>>(
        context.lm_head, context.buffers.input, context.buffers.logits);
  } else {
    std::fprintf(stderr, "unknown operation: %s\n", operation.c_str());
    std::exit(EXIT_FAILURE);
  }
}

void run_graph(HarnessContext* context, int sequence_length) {
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  launch_decode(*context, sequence_length, stream);
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int warmup = 0; warmup < 5; ++warmup) {
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t begin_event = nullptr;
  cudaEvent_t end_event = nullptr;
  CUDA_CHECK(cudaEventCreate(&begin_event));
  CUDA_CHECK(cudaEventCreate(&end_event));
  CUDA_CHECK(cudaEventRecord(begin_event, stream));
  constexpr int kMeasuredRuns = 20;
  for (int run = 0; run < kMeasuredRuns; ++run) {
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
  }
  CUDA_CHECK(cudaEventRecord(end_event, stream));
  CUDA_CHECK(cudaEventSynchronize(end_event));
  float elapsed_ms = 0.0F;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, begin_event, end_event));
  const double average_ms = elapsed_ms / kMeasuredRuns;
  const double weight_bytes = static_cast<double>(context->matrix_bytes);
  const double attention_bytes =
      static_cast<double>(kNumLayers) * kQueryHeads * sequence_length *
      kHeadDim * 2.0 * sizeof(__half);
  const double effective_bytes = weight_bytes + attention_bytes;
  const double effective_bandwidth =
      effective_bytes / (average_ms * 1.0e-3) / 1.0e9;
  std::printf(
      "graph,seq_len=%d,kernels=%d,warmup=%d,runs=%d,average_ms=%.6f,"
      "effective_bytes=%0.f,effective_gb_s=%.3f\n",
      sequence_length, kGraphKernelCount, 5, kMeasuredRuns, average_ms,
      effective_bytes, effective_bandwidth);
  CUDA_CHECK(cudaEventDestroy(begin_event));
  CUDA_CHECK(cudaEventDestroy(end_event));
  CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void run_ncu(HarnessContext* context, int sequence_length,
             const std::string& operation, int layer_index) {
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  const std::size_t flush_count = kFlushBytes / sizeof(uint32_t);
  CUDA_CHECK(cudaMemsetAsync(context->buffers.flush_sink, 0,
                             sizeof(unsigned long long), stream));
  cache_flush_kernel<<<256, 256, 0, stream>>>(context->buffers.flush_buffer,
                                              flush_count,
                                              context->buffers.flush_sink);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  launch_single(*context, operation, sequence_length, layer_index, stream);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::printf("ncu_target,seq_len=%d,operation=%s,layer=%d\n", sequence_length,
              operation.c_str(), layer_index);
  CUDA_CHECK(cudaStreamDestroy(stream));
}

int parse_sequence(const char* value) {
  const int sequence_length = std::atoi(value);
  if (sequence_length != 512 && sequence_length != 4096) {
    std::fprintf(stderr, "sequence length must be 512 or 4096\n");
    std::exit(EXIT_FAILURE);
  }
  return sequence_length;
}

}  

int main(int argc, char** argv) {
  if (argc < 3 || argc > 5) {
    std::fprintf(stderr,
                 "usage: %s graph <512|4096> | %s ncu <512|4096> <operation> "
                 "[layer]\n",
                 argv[0], argv[0]);
    return EXIT_FAILURE;
  }
  CUDA_CHECK(cudaSetDevice(0));
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  HarnessContext context;
  allocate_context(&context);
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  std::printf(
      "device=%d,layers=%d,hidden=%d,intermediate=%d,q_heads=%d,kv_heads=%d,"
      "head_dim=%d,vocab=%d,weight_bytes=%zu,kv_bytes=%zu,free_bytes=%zu,"
      "total_bytes=%zu\n",
      device, kNumLayers, kHiddenSize, kIntermediateSize, kQueryHeads, kKvHeads,
      kHeadDim, kVocabSize, context.matrix_bytes, context.kv_bytes, free_bytes,
      total_bytes);
  const std::string mode = argv[1];
  const int sequence_length = parse_sequence(argv[2]);
  if (mode == "graph") {
    run_graph(&context, sequence_length);
  } else if (mode == "ncu") {
    const std::string operation = argv[3];
    const int layer_index = argc >= 5 ? std::atoi(argv[4]) : 0;
    if (layer_index < 0 || layer_index >= kNumLayers) {
      std::fprintf(stderr, "layer index out of range\n");
      free_context(&context);
      return EXIT_FAILURE;
    }
    run_ncu(&context, sequence_length, operation, layer_index);
  } else {
    std::fprintf(stderr, "mode must be graph or ncu\n");
    free_context(&context);
    return EXIT_FAILURE;
  }
  free_context(&context);
  return 0;
}
