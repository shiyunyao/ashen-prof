#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

namespace {

constexpr int threads = 256;
constexpr int chains = 4;
constexpr int iterations = 4096;
constexpr int vectors_per_thread = 4;

void check(cudaError_t status, const char* call) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
    std::exit(1);
  }
}
#define CUDA(call) check((call), #call)

template <typename Value>
Value* allocate(size_t count) {
  Value* ptr;
  CUDA(cudaMalloc(&ptr, count * sizeof(Value)));
  return ptr;
}

__device__ __forceinline__ void mma(float4& acc, unsigned packed) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"
               : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w) : "r"(packed));
}

__global__ void hmma_throughput(float4* output, unsigned* sm_ids, unsigned packed) {
  float4 acc[chains];
#pragma unroll
  for (int chain = 0; chain < chains; ++chain) {
    float seed = float(chain);
    acc[chain] = make_float4(seed, seed, seed, seed);
  }
#pragma unroll 4
  for (int step = 0; step < iterations; ++step) {
#pragma unroll
    for (int chain = 0; chain < chains; ++chain) mma(acc[chain], packed);
  }
#pragma unroll
  for (int chain = 0; chain < chains; ++chain)
    output[(chain * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x] = acc[chain];
  if (!threadIdx.x) {
    unsigned sm_id;
    asm("mov.u32 %0, %%smid;" : "=r"(sm_id));
    sm_ids[blockIdx.x] = sm_id;
  }
}

__global__ void hmma_latency(float4* output, unsigned long long* cycles, unsigned packed) {
  float4 acc{};
  auto start = clock64();
#pragma unroll 16
  for (int step = 0; step < iterations; ++step) mma(acc, packed);
  output[threadIdx.x] = acc;
  unsigned long long stop;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(stop) :: "memory");
  if (!threadIdx.x) *cycles = stop - start;
}

__global__ void initialize(float4* data, int count) {
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += blockDim.x * gridDim.x) {
    unsigned hash = index;
    float components[4];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      hash ^= hash >> 16;
      hash = hash * 0x85ebca6bU + 0x9e3779b9U;
      components[item] = __uint_as_float(0x3f800000U | (hash & 0x007fffffU));
    }
    data[index] = make_float4(components[0], components[1], components[2], components[3]);
  }
}

template <bool modify>
__global__ void stream_sweep(float4* data, int count, float* sink) {
  float sums[vectors_per_thread]{};
  const int tile = blockDim.x * vectors_per_thread;
  for (int base = blockIdx.x * tile + threadIdx.x; base < count; base += gridDim.x * tile) {
#pragma unroll
    for (int item = 0; item < vectors_per_thread; ++item) {
      float4* address = data + base + item * blockDim.x;
      float4 value = __ldcg(address);
      sums[item] += (value.x + value.y) + (value.z + value.w);
      if (modify) __stcg(address, make_float4(-value.x, -value.y, -value.z, -value.w));
    }
  }
  float sum = sums[0] + sums[1] + sums[2] + sums[3];
  for (int offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(0xffffffff, sum, offset);
  if (!(threadIdx.x % 32)) sink[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = sum;
}

template <typename Launch, typename Report>
void measure(bool profile, int batch, Launch launch, Report report) {
  for (int warm = 0; warm < 8; ++warm) launch();
  CUDA(cudaGetLastError());
  CUDA(cudaDeviceSynchronize());
  if (profile) {
    CUDA(cudaProfilerStart());
    launch();
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaProfilerStop());
    return;
  }
  cudaEvent_t start, stop;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  for (int trial = 0; trial < 5; ++trial) {
    CUDA(cudaEventRecord(start));
    for (int sweep = 0; sweep < batch; ++sweep) launch();
    CUDA(cudaEventRecord(stop));
    CUDA(cudaGetLastError());
    CUDA(cudaEventSynchronize(stop));
    float elapsed;
    CUDA(cudaEventElapsedTime(&elapsed, start, stop));
    report(trial, elapsed / batch);
  }
  CUDA(cudaEventDestroy(stop));
  CUDA(cudaEventDestroy(start));
}

void tensor(bool latency, bool profile, int sms) {
  const int blocks = latency ? 1 : 12 * sms;
  const int lanes = latency ? 32 : threads;
  const int accumulators = latency ? 1 : chains;
  const int lane_count = blocks * lanes;
  float4* output = allocate<float4>(lane_count * accumulators);
  auto* cycles = allocate<unsigned long long>(1);
  auto* sm_ids = allocate<unsigned>(blocks);
  auto launch = [&] {
    constexpr unsigned ones = 0x3c003c00;
    if (latency) hmma_latency<<<1, 32>>>(output, cycles, ones);
    else hmma_throughput<<<blocks, lanes>>>(output, sm_ids, ones);
  };
  measure(profile, 1, launch, [&](int trial, float elapsed) {
    for (int chain = 0; chain < accumulators; ++chain) {
      float4 result;
      CUDA(cudaMemcpy(&result, output + chain * lane_count, sizeof(result), cudaMemcpyDeviceToHost));
      float expected = iterations * 16 + chain;
      if (result.x != expected || result.y != expected || result.z != expected || result.w != expected) {
        std::fprintf(stderr, "Incorrect MMA accumulator %d\n", chain);
        std::exit(1);
      }
    }
    unsigned long long ticks = 0;
    if (latency) CUDA(cudaMemcpy(&ticks, cycles, sizeof(ticks), cudaMemcpyDeviceToHost));
    else {
      std::vector<unsigned> ids(blocks);
      CUDA(cudaMemcpy(ids.data(), sm_ids, blocks * sizeof(unsigned), cudaMemcpyDeviceToHost));
      if (std::set<unsigned>(ids.begin(), ids.end()).size() != size_t(sms)) {
        std::fprintf(stderr, "Throughput sample did not cover every SM\n");
        std::exit(1);
      }
    }
    std::printf("{\"case\":\"%s\",\"trial\":%d,\"event_ms\":%.9g,\"warp_mmas\":%lld,\"chain_cycles\":%llu}\n",
                latency ? "latency" : "tensor", trial, elapsed,
                1LL * lane_count / 32 * accumulators * iterations, ticks);
  });
  CUDA(cudaFree(sm_ids));
  CUDA(cudaFree(cycles));
  CUDA(cudaFree(output));
}

void memory(bool modify, int mib, bool profile, int sms) {
  int count = mib * (1024 * 1024 / sizeof(float4));
  int blocks = std::min(8 * sms, count / (threads * vectors_per_thread));
  float4* data = allocate<float4>(count);
  float* sink = allocate<float>(blocks * threads / 32);
  initialize<<<blocks, threads>>>(data, count);
  CUDA(cudaGetLastError());
  auto launch = [&] {
    if (modify) stream_sweep<true><<<blocks, threads>>>(data, count, sink);
    else stream_sweep<false><<<blocks, threads>>>(data, count, sink);
  };
  measure(profile, 32, launch, [&](int trial, float elapsed) {
    float sample;
    CUDA(cudaMemcpy(&sample, sink, sizeof(sample), cudaMemcpyDeviceToHost));
    if (!std::isfinite(sample) || sample == 0) {
      std::fprintf(stderr, "Invalid sweep checksum\n");
      std::exit(1);
    }
    std::printf("{\"case\":\"%s\",\"mib\":%d,\"trial\":%d,\"event_ms\":%.9g,\"checksum\":%.9g}\n",
                modify ? "rmw" : "read", mib, trial, elapsed, sample);
  });
  CUDA(cudaFree(sink));
  CUDA(cudaFree(data));
}
}  // namespace

int main(int argc, char** argv) {
  bool profile = argc == 4 && !std::strcmp(argv[3], "profile");
  if ((argc != 3 && !profile) || (std::strcmp(argv[1], "tensor") && std::strcmp(argv[1], "latency") &&
      std::strcmp(argv[1], "read") && std::strcmp(argv[1], "rmw"))) {
    std::fprintf(stderr, "Usage: %s {tensor|latency|read|rmw} MiB [profile]\n", argv[0]);
    return 2;
  }
  CUDA(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CUDA(cudaGetDeviceProperties(&prop, 0));
  if (!std::strstr(prop.name, "RTX 4090") || prop.major != 8 || prop.minor != 9 ||
      prop.multiProcessorCount != 128 || prop.l2CacheSize != 72 * 1024 * 1024) {
    std::fprintf(stderr, "Refusing to characterize %s as the target RTX 4090\n", prop.name);
    return 1;
  }
  if (!std::strcmp(argv[1], "tensor") || !std::strcmp(argv[1], "latency")) {
    tensor(!std::strcmp(argv[1], "latency"), profile, prop.multiProcessorCount);
  } else {
    char* end;
    long mib = std::strtol(argv[2], &end, 10);
    if (*end || mib < 1 || mib > 1024) return 2;
    memory(!std::strcmp(argv[1], "rmw"), int(mib), profile, prop.multiProcessorCount);
  }
}
