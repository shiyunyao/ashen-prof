#include <cuda_runtime.h>

#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void check_cuda(cudaError_t status, const char* expression) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure at %s: %s\n", expression,
                 cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(expression) check_cuda((expression), #expression)

__global__ void vec_add_naive(const float* input, float* output, int elements,
                              int stride, unsigned long long* cycles) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const unsigned long long begin = clock64();
  const int source = (index * stride) & (elements - 1);
  output[index] = input[source] + 1.0F;
  const unsigned long long end = clock64();
  if (index == 0) {
    *cycles = end - begin;
  }
}

__global__ void vec_add_optimized(const float4* input, float4* output,
                                  int vectors, unsigned long long* cycles) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= vectors) {
    return;
  }
  const unsigned long long begin = clock64();
  float4 value = input[index];
  value.x += 1.0F;
  value.y += 1.0F;
  value.z += 1.0F;
  value.w += 1.0F;
  output[index] = value;
  const unsigned long long end = clock64();
  if (index == 0) {
    *cycles = end - begin;
  }
}

__global__ void gemv_naive(const float* matrix, const float* vector,
                           float* output, int rows, int columns,
                           unsigned long long* cycles) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const unsigned long long begin = clock64();
  float sum = 0.0F;
  for (int column = 0; column < columns; ++column) {
    sum = fmaf(matrix[row * columns + column], vector[column], sum);
  }
  output[row] = sum;
  const unsigned long long end = clock64();
  if (row == 0) {
    *cycles = end - begin;
  }
}

__inline__ __device__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__global__ void gemv_optimized(const float* matrix, const float* vector,
                               float* output, int rows, int columns,
                               unsigned long long* cycles) {
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (row >= rows) {
    return;
  }
  const unsigned long long begin = clock64();
  float sum = 0.0F;
  const float4* matrix_row = reinterpret_cast<const float4*>(
      matrix + row * columns);
  const float4* vector_values = reinterpret_cast<const float4*>(vector);
  for (int index = lane; index < columns / 4; index += 32) {
    const float4 matrix_value = matrix_row[index];
    const float4 vector_value = vector_values[index];
    sum = fmaf(matrix_value.x, vector_value.x, sum);
    sum = fmaf(matrix_value.y, vector_value.y, sum);
    sum = fmaf(matrix_value.z, vector_value.z, sum);
    sum = fmaf(matrix_value.w, vector_value.w, sum);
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

__global__ void gemm_naive(const float* left, const float* right, float* output,
                           int dimension, unsigned long long* cycles) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= dimension || column >= dimension) {
    return;
  }
  const unsigned long long begin = clock64();
  float sum = 0.0F;
  for (int inner = 0; inner < dimension; ++inner) {
    sum = fmaf(left[row * dimension + inner],
               right[inner * dimension + column], sum);
  }
  output[row * dimension + column] = sum;
  const unsigned long long end = clock64();
  if (row == 0 && column == 0) {
    *cycles = end - begin;
  }
}

template <int Tile>
__global__ void gemm_optimized(const float* left, const float* right,
                               float* output, int dimension,
                               unsigned long long* cycles) {
  __shared__ float left_tile[Tile][Tile];
  __shared__ float right_tile[Tile][Tile];
  const int row = blockIdx.y * Tile + threadIdx.y;
  const int column = blockIdx.x * Tile + threadIdx.x;
  const unsigned long long begin = clock64();
  float sum = 0.0F;
  for (int tile = 0; tile < dimension; tile += Tile) {
    left_tile[threadIdx.y][threadIdx.x] =
        left[row * dimension + tile + threadIdx.x];
    right_tile[threadIdx.y][threadIdx.x] =
        right[(tile + threadIdx.y) * dimension + column];
    __syncthreads();
    for (int inner = 0; inner < Tile; ++inner) {
      sum = fmaf(left_tile[threadIdx.y][inner],
                 right_tile[inner][threadIdx.x], sum);
    }
    __syncthreads();
  }
  if (row < dimension && column < dimension) {
    output[row * dimension + column] = sum;
  }
  const unsigned long long end = clock64();
  if (row == 0 && column == 0) {
    *cycles = end - begin;
  }
}

__global__ void rmsnorm_naive(const float* input, float* output, int rows,
                              int columns, float epsilon,
                              unsigned long long* cycles) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const unsigned long long begin = clock64();
  float sum = 0.0F;
  for (int column = 0; column < columns; ++column) {
    const float value = input[row * columns + column];
    sum = fmaf(value, value, sum);
  }
  const float inverse_norm = rsqrtf(sum / columns + epsilon);
  for (int column = 0; column < columns; ++column) {
    output[row * columns + column] =
        input[row * columns + column] * inverse_norm;
  }
  const unsigned long long end = clock64();
  if (row == 0) {
    *cycles = end - begin;
  }
}

__global__ void rmsnorm_optimized(const float* input, float* output, int rows,
                                  int columns, float epsilon,
                                  unsigned long long* cycles) {
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (row >= rows) {
    return;
  }
  const unsigned long long begin = clock64();
  float sum = 0.0F;
  const float4* input_row = reinterpret_cast<const float4*>(
      input + row * columns);
  float4* output_row = reinterpret_cast<float4*>(output + row * columns);
  for (int index = lane; index < columns / 4; index += 32) {
    const float4 value = input_row[index];
    sum = fmaf(value.x, value.x, sum);
    sum = fmaf(value.y, value.y, sum);
    sum = fmaf(value.z, value.z, sum);
    sum = fmaf(value.w, value.w, sum);
  }
  sum = warp_sum(sum);
  const float inverse_norm = rsqrtf(sum / columns + epsilon);
  for (int index = lane; index < columns / 4; index += 32) {
    float4 value = input_row[index];
    value.x *= inverse_norm;
    value.y *= inverse_norm;
    value.z *= inverse_norm;
    value.w *= inverse_norm;
    output_row[index] = value;
  }
  const unsigned long long end = clock64();
  if (row == 0 && lane == 0) {
    *cycles = end - begin;
  }
}

__global__ void transpose_naive(const float* input, float* output,
                                int dimension, unsigned long long* cycles) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= dimension || column >= dimension) {
    return;
  }
  const unsigned long long begin = clock64();
  output[column * dimension + row] = input[row * dimension + column];
  const unsigned long long end = clock64();
  if (row == 0 && column == 0) {
    *cycles = end - begin;
  }
}

__global__ void transpose_optimized(const float* input, float* output,
                                    int dimension,
                                    unsigned long long* cycles) {
  __shared__ float tile[16][17];
  const int row = blockIdx.y * 16 + threadIdx.y;
  const int column = blockIdx.x * 16 + threadIdx.x;
  const unsigned long long begin = clock64();
  if (row < dimension && column < dimension) {
    tile[threadIdx.y][threadIdx.x] = input[row * dimension + column];
  }
  __syncthreads();
  const int transposed_row = blockIdx.x * 16 + threadIdx.y;
  const int transposed_column = blockIdx.y * 16 + threadIdx.x;
  if (transposed_row < dimension && transposed_column < dimension) {
    output[transposed_row * dimension + transposed_column] =
        tile[threadIdx.x][threadIdx.y];
  }
  __syncthreads();
  const unsigned long long end = clock64();
  if (row == 0 && column == 0) {
    *cycles = end - begin;
  }
}

__global__ void softmax_naive(const float* input, float* output, int rows,
                              int columns, unsigned long long* cycles) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const unsigned long long begin = clock64();
  const float* input_row = input + row * columns;
  float maximum = -FLT_MAX;
  for (int column = 0; column < columns; ++column) {
    maximum = fmaxf(maximum, input_row[column]);
  }
  float denominator = 0.0F;
  for (int column = 0; column < columns; ++column) {
    denominator += expf(input_row[column] - maximum);
  }
  for (int column = 0; column < columns; ++column) {
    output[row * columns + column] =
        expf(input_row[column] - maximum) / denominator;
  }
  const unsigned long long end = clock64();
  if (row == 0) {
    *cycles = end - begin;
  }
}

__global__ void softmax_optimized(const float* input, float* output, int rows,
                                  int columns,
                                  unsigned long long* cycles) {
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (row >= rows) {
    return;
  }
  const unsigned long long begin = clock64();
  const float* input_row = input + row * columns;
  float maximum = -FLT_MAX;
  for (int column = lane; column < columns; column += 32) {
    maximum = fmaxf(maximum, input_row[column]);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
  }
  maximum = __shfl_sync(0xffffffff, maximum, 0);
  float denominator = 0.0F;
  for (int column = lane; column < columns; column += 32) {
    denominator += expf(input_row[column] - maximum);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    denominator += __shfl_down_sync(0xffffffff, denominator, offset);
  }
  denominator = __shfl_sync(0xffffffff, denominator, 0);
  for (int column = lane; column < columns; column += 32) {
    output[row * columns + column] =
        expf(input_row[column] - maximum) / denominator;
  }
  const unsigned long long end = clock64();
  if (row == 0 && lane == 0) {
    *cycles = end - begin;
  }
}

struct WorkloadConfig {
  const char* name;
  int rows;
  int columns;
  int elements;
};

constexpr WorkloadConfig kVecAdd{"vec_add", 1, 1, 1 << 16};
constexpr WorkloadConfig kGemv{"gemv", 640, 1024, 0};
constexpr WorkloadConfig kGemm{"gemm_simt", 128, 128, 0};
constexpr WorkloadConfig kRmsnorm{"rmsnorm", 128, 1024, 0};
constexpr WorkloadConfig kTranspose{"transpose", 2048, 2048, 0};
constexpr WorkloadConfig kSoftmax{"softmax", 128, 1024, 0};

void initialize(float* values, std::size_t count, float scale) {
  for (std::size_t index = 0; index < count; ++index) {
    values[index] = scale * static_cast<float>((index % 97) + 1);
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

void run_vec_add(const char* variant) {
  const int elements = kVecAdd.elements;
  float* host_input = static_cast<float*>(std::malloc(elements * sizeof(float)));
  initialize(host_input, elements, 0.001F);
  float* device_input = nullptr;
  float* device_output = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned long long host_cycles = 0;
  float event_ms = 0.0F;
  CUDA_CHECK(cudaMalloc(&device_input, elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_output, elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(device_input, host_input, elements * sizeof(float),
                        cudaMemcpyHostToDevice));
  if (std::strcmp(variant, "naive") == 0) {
    run_kernel("vec_add", variant,
               [&] { vec_add_naive<<<(elements + 255) / 256, 256>>>(
                         device_input, device_output, elements, 4096,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  } else {
    run_kernel("vec_add", variant,
               [&] { vec_add_optimized<<<(elements / 4 + 255) / 256, 256>>>(
                         reinterpret_cast<const float4*>(device_input),
                         reinterpret_cast<float4*>(device_output), elements / 4,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  }
  CUDA_CHECK(cudaFree(device_input));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_cycles));
  std::free(host_input);
}

void run_gemv(const char* variant) {
  const int rows = kGemv.rows;
  const int columns = kGemv.columns;
  const std::size_t matrix_bytes = static_cast<std::size_t>(rows) * columns *
                                   sizeof(float);
  float* host_matrix = static_cast<float*>(std::malloc(matrix_bytes));
  float* host_vector = static_cast<float*>(std::malloc(columns * sizeof(float)));
  initialize(host_matrix, static_cast<std::size_t>(rows) * columns, 0.0001F);
  initialize(host_vector, columns, 0.001F);
  float* device_matrix = nullptr;
  float* device_vector = nullptr;
  float* device_output = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned long long host_cycles = 0;
  float event_ms = 0.0F;
  CUDA_CHECK(cudaMalloc(&device_matrix, matrix_bytes));
  CUDA_CHECK(cudaMalloc(&device_vector, columns * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_output, rows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(device_matrix, host_matrix, matrix_bytes,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_vector, host_vector, columns * sizeof(float),
                        cudaMemcpyHostToDevice));
  if (std::strcmp(variant, "naive") == 0) {
    run_kernel("gemv", variant,
               [&] { gemv_naive<<<(rows + 255) / 256, 256>>>(
                         device_matrix, device_vector, device_output, rows,
                         columns, device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  } else {
    run_kernel("gemv", variant,
               [&] { gemv_optimized<<<(rows * 32 + 255) / 256, 256>>>(
                         device_matrix, device_vector, device_output, rows,
                         columns, device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  }
  CUDA_CHECK(cudaFree(device_matrix));
  CUDA_CHECK(cudaFree(device_vector));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_cycles));
  std::free(host_matrix);
  std::free(host_vector);
}

void run_gemm(const char* variant) {
  const int dimension = kGemm.rows;
  const std::size_t matrix_bytes = static_cast<std::size_t>(dimension) *
                                   dimension * sizeof(float);
  float* host_left = static_cast<float*>(std::malloc(matrix_bytes));
  float* host_right = static_cast<float*>(std::malloc(matrix_bytes));
  initialize(host_left, static_cast<std::size_t>(dimension) * dimension,
             0.0001F);
  initialize(host_right, static_cast<std::size_t>(dimension) * dimension,
             0.0002F);
  float* device_left = nullptr;
  float* device_right = nullptr;
  float* device_output = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned long long host_cycles = 0;
  float event_ms = 0.0F;
  CUDA_CHECK(cudaMalloc(&device_left, matrix_bytes));
  CUDA_CHECK(cudaMalloc(&device_right, matrix_bytes));
  CUDA_CHECK(cudaMalloc(&device_output, matrix_bytes));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(device_left, host_left, matrix_bytes,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_right, host_right, matrix_bytes,
                        cudaMemcpyHostToDevice));
  if (std::strcmp(variant, "naive") == 0) {
    run_kernel("gemm_simt", variant,
               [&] { gemm_naive<<<dim3(dimension / 16, dimension / 16),
                                    dim3(16, 16)>>>(
                         device_left, device_right, device_output, dimension,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  } else {
    run_kernel("gemm_simt", variant,
               [&] { gemm_optimized<16><<<dim3(dimension / 16, dimension / 16),
                                          dim3(16, 16)>>>(
                         device_left, device_right, device_output, dimension,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  }
  CUDA_CHECK(cudaFree(device_left));
  CUDA_CHECK(cudaFree(device_right));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_cycles));
  std::free(host_left);
  std::free(host_right);
}

void run_rmsnorm(const char* variant) {
  const int rows = kRmsnorm.rows;
  const int columns = kRmsnorm.columns;
  const std::size_t bytes = static_cast<std::size_t>(rows) * columns *
                            sizeof(float);
  float* host_input = static_cast<float*>(std::malloc(bytes));
  initialize(host_input, static_cast<std::size_t>(rows) * columns, 0.0001F);
  float* device_input = nullptr;
  float* device_output = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned long long host_cycles = 0;
  float event_ms = 0.0F;
  CUDA_CHECK(cudaMalloc(&device_input, bytes));
  CUDA_CHECK(cudaMalloc(&device_output, bytes));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(device_input, host_input, bytes,
                        cudaMemcpyHostToDevice));
  if (std::strcmp(variant, "naive") == 0) {
    run_kernel("rmsnorm", variant,
               [&] { rmsnorm_naive<<<(rows + 255) / 256, 256>>>(
                         device_input, device_output, rows, columns, 1e-5F,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  } else {
    run_kernel("rmsnorm", variant,
               [&] { rmsnorm_optimized<<<(rows * 32 + 255) / 256, 256>>>(
                         device_input, device_output, rows, columns, 1e-5F,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  }
  CUDA_CHECK(cudaFree(device_input));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_cycles));
  std::free(host_input);
}

void run_transpose(const char* variant) {
  const int dimension = kTranspose.rows;
  const std::size_t bytes = static_cast<std::size_t>(dimension) * dimension *
                            sizeof(float);
  float* host_input = static_cast<float*>(std::malloc(bytes));
  initialize(host_input, static_cast<std::size_t>(dimension) * dimension,
             0.0001F);
  float* device_input = nullptr;
  float* device_output = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned long long host_cycles = 0;
  float event_ms = 0.0F;
  CUDA_CHECK(cudaMalloc(&device_input, bytes));
  CUDA_CHECK(cudaMalloc(&device_output, bytes));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(device_input, host_input, bytes,
                        cudaMemcpyHostToDevice));
  if (std::strcmp(variant, "naive") == 0) {
    run_kernel("transpose", variant,
               [&] { transpose_naive<<<dim3(dimension / 16, dimension / 16),
                                         dim3(16, 16)>>>(
                         device_input, device_output, dimension,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  } else {
    run_kernel("transpose", variant,
               [&] { transpose_optimized<<<dim3(dimension / 16,
                                                 dimension / 16), dim3(16, 16)>>>(
                         device_input, device_output, dimension,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  }
  CUDA_CHECK(cudaFree(device_input));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_cycles));
  std::free(host_input);
}

void run_softmax(const char* variant) {
  const int rows = kSoftmax.rows;
  const int columns = kSoftmax.columns;
  const std::size_t bytes = static_cast<std::size_t>(rows) * columns *
                            sizeof(float);
  float* host_input = static_cast<float*>(std::malloc(bytes));
  initialize(host_input, static_cast<std::size_t>(rows) * columns, 0.0001F);
  float* device_input = nullptr;
  float* device_output = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned long long host_cycles = 0;
  float event_ms = 0.0F;
  CUDA_CHECK(cudaMalloc(&device_input, bytes));
  CUDA_CHECK(cudaMalloc(&device_output, bytes));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpy(device_input, host_input, bytes,
                        cudaMemcpyHostToDevice));
  if (std::strcmp(variant, "naive") == 0) {
    run_kernel("softmax", variant,
               [&] { softmax_naive<<<(rows + 255) / 256, 256>>>(
                         device_input, device_output, rows, columns,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  } else {
    run_kernel("softmax", variant,
               [&] { softmax_optimized<<<(rows * 32 + 255) / 256, 256>>>(
                         device_input, device_output, rows, columns,
                         device_cycles); },
               device_cycles, &host_cycles, &event_ms);
  }
  CUDA_CHECK(cudaFree(device_input));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_cycles));
  std::free(host_input);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr,
                 "usage: %s <vec_add|gemv|gemm_simt|rmsnorm|transpose|softmax> <naive|optimized>\n",
                 argv[0]);
    return EXIT_FAILURE;
  }
  CUDA_CHECK(cudaSetDevice(0));
  const std::string workload = argv[1];
  const std::string variant = argv[2];
  if (workload == "vec_add") {
    run_vec_add(variant.c_str());
  } else if (workload == "gemv") {
    run_gemv(variant.c_str());
  } else if (workload == "gemm_simt") {
    run_gemm(variant.c_str());
  } else if (workload == "rmsnorm") {
    run_rmsnorm(variant.c_str());
  } else if (workload == "transpose") {
    run_transpose(variant.c_str());
  } else if (workload == "softmax") {
    run_softmax(variant.c_str());
  } else {
    std::fprintf(stderr, "unknown workload: %s\n", workload.c_str());
    return EXIT_FAILURE;
  }
  return 0;
}
