#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace wmma = nvcuda::wmma;
constexpr int side = 1024, stream_blocks = 512, threads = 256, mib = 1 << 20;
constexpr int slices = 256, hidden = 4096, rows = 64;
constexpr int heads = 128, tokens = 4096, dims = 128, page_tokens = 16;

void check(cudaError_t status, const char* expr) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", expr, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA(expr) check((expr), #expr)

template<class Value> struct Buffer {
    Value* ptr;
    explicit Buffer(size_t count) { CUDA(cudaMalloc(&ptr, count * sizeof(Value))); }
    explicit Buffer(const std::vector<Value>& host) : Buffer(host.size()) {
        CUDA(cudaMemcpy(ptr, host.data(), host.size() * sizeof(Value), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { CUDA(cudaFree(ptr)); }
};

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

extern "C" __global__ void prefill_gemm_naive(const half* lhs, const half* rhs, float* out) {
    __shared__ half left[16][16], right[16][16];
    int col_lane = threadIdx.x % 16, row_lane = threadIdx.x / 16;
    int row = 16 * blockIdx.y + row_lane, col = 16 * blockIdx.x + col_lane;
    float acc = 0;
    for (int base = 0; base < side; base += 16) {
        left[row_lane][col_lane] = lhs[row * side + base + col_lane];
        right[row_lane][col_lane] = rhs[(base + row_lane) * side + col];
        __syncthreads();
#pragma unroll
        for (int inner = 0; inner < 16; ++inner)
            acc = fmaf(__half2float(left[row_lane][inner]), __half2float(right[inner][col_lane]), acc);
        __syncthreads();
    }
    out[row * side + col] = acc;
}

extern "C" __global__ void prefill_gemm_optimized(const half* lhs, const half* rhs, float* out) {
    __shared__ __align__(32) half left[64][16], right[16][32];
    int local_row = (threadIdx.x / 64) * 16, local_col = ((threadIdx.x / 32) % 2) * 16;
    int row = 64 * blockIdx.y, col = 32 * blockIdx.x;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int base = 0; base < side; base += 16) {
        for (int index = threadIdx.x; index < 64 * 16; index += threads)
            left[index / 16][index % 16] = lhs[(row + index / 16) * side + base + index % 16];
        for (int index = threadIdx.x; index < 16 * 32; index += threads)
            right[index / 32][index % 32] = rhs[(base + index / 32) * side + col + index % 32];
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> left_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> right_frag;
        wmma::load_matrix_sync(left_frag, &left[local_row][0], 16);
        wmma::load_matrix_sync(right_frag, &right[0][local_col], 32);
        wmma::mma_sync(acc, left_frag, right_frag, acc);
        __syncthreads();
    }
    wmma::store_matrix_sync(out + (row + local_row) * side + col + local_col, acc, side, wmma::mem_row_major);
}

template<int size_mib, int passes>
__device__ __forceinline__ void sweep(const float4* input, float* out) {
    constexpr int count = size_mib * mib / sizeof(float4);
    float4 acc{};
    int tid = blockIdx.x * threads + threadIdx.x;
#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass) {
#pragma unroll 4
        for (int index = tid; index < count; index += threads * stream_blocks) {
            float4 val;
            asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(val.x), "=f"(val.y),
                         "=f"(val.z), "=f"(val.w) : "l"(input + index));
            acc.x = fmaf(val.x, 0.5f, acc.x);
            acc.y = fmaf(val.y, 1.5f, acc.y);
            acc.z = fmaf(val.z, -0.25f, acc.z);
            acc.w = fmaf(val.w, 0.75f, acc.w);
        }
    }
    float total = warp_sum((acc.x + acc.y) + (acc.z + acc.w));
    if (!(tid % 32)) out[tid / 32] = total;
}

extern "C" __global__ void l2_residency_naive(const float4* input, float* out) { sweep<160, 2>(input, out); }
extern "C" __global__ void l2_residency_optimized(const float4* input, float* out) { sweep<32, 10>(input, out); }

__device__ __forceinline__ void expert_gemv(const int2* route, const half* weights, const half* inputs, float* out) {
    __shared__ half activation[hidden];
    __shared__ int2 assignment;
    if (!threadIdx.x) assignment = route[blockIdx.x];
    __syncthreads();
    for (int item = 0; item < assignment.y; ++item) {
        int slice = assignment.x + item;
        for (int col = threadIdx.x; col < hidden; col += blockDim.x)
            activation[col] = inputs[slice * hidden + col];
        __syncthreads();
        for (int row = threadIdx.x / 32; row < rows; row += 32) {
            float acc = 0;
            for (int col = threadIdx.x % 32; col < hidden; col += 32)
                acc = fmaf(__half2float(weights[(slice * rows + row) * hidden + col]),
                           __half2float(activation[col]), acc);
            acc = warp_sum(acc);
            if (!(threadIdx.x % 32)) out[slice * rows + row] = acc;
        }
        __syncthreads();
    }
}

extern "C" __global__ void moe_routing_naive(const int2* route, const half* weights, const half* inputs, float* out) {
    expert_gemv(route, weights, inputs, out);
}
extern "C" __global__ void moe_routing_optimized(const int2* route, const half* weights, const half* inputs, float* out) {
    expert_gemv(route, weights, inputs, out);
}

struct __align__(16) Half8 { half component[8]; };

template<bool blocked>
__device__ __forceinline__ void decode(const half* query, const half* pool, const int* pages, float* out) {
    constexpr int warps = threads / 32;
    __shared__ float query_tile[dims], numer[warps][dims], denom[warps];
    __shared__ half keys[32][dims + 2], values[32][dims + 2];
    __shared__ int physical[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, head = blockIdx.x;
    if (threadIdx.x < dims) query_tile[threadIdx.x] = __half2float(query[head * dims + threadIdx.x]);
    for (int dim = lane; dim < dims; dim += 32) numer[warp][dim] = 0;
    if (!lane) denom[warp] = 0;
    constexpr int page_size = blocked ? page_tokens : 1;
    int component = (lane % 16) * 8;
    float accum[8]{};
    float denominator = 0;
    for (int base = 0; base < tokens; base += 32) {
        if (threadIdx.x < 32 / page_size)
            physical[threadIdx.x] = pages[(head * tokens + base) / page_size + threadIdx.x];
        __syncthreads();
        if constexpr (blocked) {
            for (int token = 2 * warp + lane / 16; token < 32; token += 2 * warps) {
                int address = physical[token / page_size] * page_size + token % page_size;
                const half* key = pool + address * (2 * dims) + component;
                Half8 key_vec = *reinterpret_cast<const Half8*>(key);
                Half8 value_vec = *reinterpret_cast<const Half8*>(key + dims);
#pragma unroll
                for (int elem = 0; elem < 8; ++elem) {
                    keys[token][component + elem] = key_vec.component[elem];
                    values[token][component + elem] = value_vec.component[elem];
                }
            }
        } else {
            const half* key = pool + physical[lane] * (2 * dims);
            for (int dim = warp; dim < dims; dim += warps) {
                keys[lane][dim] = key[dim];
                values[lane][dim] = key[dims + dim];
            }
        }
        __syncthreads();
        for (int token = 2 * warp + lane / 16; token < 32; token += 2 * warps) {
            float score = 0;
#pragma unroll
            for (int elem = 0; elem < 8; ++elem)
                score = fmaf(query_tile[component + elem], __half2float(keys[token][component + elem]), score);
            for (int offset = 8; offset; offset /= 2)
                score += __shfl_xor_sync(0xffffffff, score, offset, 16);
            float weight = expf(score * rsqrtf(float(dims)));
            denominator += weight;
#pragma unroll
            for (int elem = 0; elem < 8; ++elem)
                accum[elem] = fmaf(weight, __half2float(values[token][component + elem]), accum[elem]);
        }
        __syncthreads();
    }
    for (int elem = 0; elem < 8; ++elem) {
        float sum = accum[elem] + __shfl_xor_sync(0xffffffff, accum[elem], 16);
        if (lane < 16) numer[warp][component + elem] = sum;
    }
    denominator += __shfl_xor_sync(0xffffffff, denominator, 16);
    if (!lane) denom[warp] = denominator;
    __syncthreads();
    if (threadIdx.x < dims) {
        float sum = 0, normalizer = 0;
        for (int src = 0; src < warps; ++src) {
            sum += numer[src][threadIdx.x];
            normalizer += denom[src];
        }
        out[head * dims + threadIdx.x] = sum / normalizer;
    }
}

extern "C" __global__ void paged_kv_naive(const half* query, const half* pool, const int* pages, float* out) {
    decode<false>(query, pool, pages, out);
}
extern "C" __global__ void paged_kv_optimized(const half* query, const half* pool, const int* pages, float* out) {
    decode<true>(query, pool, pages, out);
}

unsigned mix(unsigned value) {
    value ^= value >> 16;
    value *= 0x85ebca6bU;
    value ^= value >> 13;
    return value * 0xc2b2ae35U;
}

float sample(unsigned index) { return (int(mix(index) >> 27) - 15) / 32.0f; }

template<class Launch>
void measure(bool profile, const std::vector<double>& reference, double tolerance, Launch launch) {
    Buffer<float> output(reference.size());
    CUDA(cudaMemset(output.ptr, 0xff, reference.size() * sizeof(float)));
    launch(output.ptr);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    if (profile) CUDA(cudaProfilerStart());
    launch(output.ptr);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    if (profile) CUDA(cudaProfilerStop());
    std::vector<float> result(reference.size());
    CUDA(cudaMemcpy(result.data(), output.ptr, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double checksum = 0;
    for (size_t index = 0; index < result.size(); ++index) {
        if (!std::isfinite(result[index]) || std::abs(result[index] - reference[index]) > tolerance) {
            std::fprintf(stderr, "output[%zu]: got %.9g, expected %.12g\n", index, result[index], reference[index]);
            std::exit(1);
        }
        checksum += result[index];
    }
    if (!std::isfinite(checksum) || checksum == 0) std::exit(1);
    if (const char* path = std::getenv("VAAI_OUTPUT_FILE")) {
        FILE* file = std::fopen(path, "wb");
        if (!file || std::fwrite(result.data(), sizeof(float), result.size(), file) != result.size() ||
            std::fclose(file) != 0) {
            std::perror(path);
            std::exit(1);
        }
    }
    std::printf("validated=%zu checksum=%.17g\n", result.size(), checksum);
}

void gemm(bool opt, bool profile) {
    constexpr int period = 32;
    std::vector<half> lhs(side * side), rhs(side * side);
    std::vector<double> ref(side * side);
    for (int row = 0; row < side; ++row) {
        for (int col = 0; col < side; ++col) {
            lhs[row * side + col] = __float2half(sample(row * period + col % period));
            rhs[row * side + col] = __float2half(sample(123456 + row % period * side + col));
        }
    }
    for (int row = 0; row < side; ++row)
        for (int inner = 0; inner < period; ++inner)
            for (int col = 0; col < side; ++col)
                ref[row * side + col] += (side / period) * __half2float(lhs[row * side + inner]) *
                                         __half2float(rhs[inner * side + col]);
    Buffer<half> left(lhs), right(rhs);
    measure(profile, ref, 0.002, [&](float* out) {
        if (opt) prefill_gemm_optimized<<<dim3(side / 32, side / 64), threads>>>(left.ptr, right.ptr, out);
        else prefill_gemm_naive<<<dim3(side / 16, side / 16), threads>>>(left.ptr, right.ptr, out);
    });
}

void residency(bool opt, bool profile) {
    const int count = (opt ? 32 : 160) * mib / sizeof(float4);
    std::vector<float4> input(count);
    std::vector<double> ref(stream_blocks * threads / 32);
    for (int index = 0; index < count; ++index) {
        unsigned seed = 4 * (index % (32 * mib / sizeof(float4)));
        auto value = [](unsigned key) { return float(1 + (mix(key) >> 22)) / 1024; };
        auto val = make_float4(value(seed), value(seed + 1), value(seed + 2), value(seed + 3));
        input[index] = val;
        ref[index % (stream_blocks * threads) / 32] += (opt ? 10 : 2) *
            (0.5 * val.x + 1.5 * val.y - 0.25 * val.z + 0.75 * val.w);
    }
    Buffer<float4> data(input);
    measure(profile, ref, 0.002, [&](float* out) {
        if (opt) l2_residency_optimized<<<stream_blocks, threads>>>(data.ptr, out);
        else l2_residency_naive<<<stream_blocks, threads>>>(data.ptr, out);
    });
}

void moe(bool opt, bool profile) {
    std::vector<int2> route(slices);
    int next = 0;
    for (int cta = 0; cta < slices; ++cta) {
        int count = opt || cta < 192 ? 1 : (cta < 248 ? 0 : 8);
        route[cta] = make_int2(next, count);
        next += count;
    }
    if (next != slices) std::abort();
    std::vector<half> inputs(slices * hidden), weights(slices * rows * hidden);
    std::vector<double> ref(slices * rows);
    for (int index = 0; index < slices * hidden; ++index) inputs[index] = __float2half(sample(index));
    for (int index = 0; index < slices * rows * hidden; ++index) {
        float weight = sample(index + 76543);
        weights[index] = __float2half(weight);
        ref[index / hidden] += __half2float(weights[index]) *
            __half2float(inputs[index / (rows * hidden) * hidden + index % hidden]);
    }
    Buffer<int2> assignments(route);
    Buffer<half> matrix(weights), vectors(inputs);
    measure(profile, ref, 0.03, [&](float* out) {
        if (opt) moe_routing_optimized<<<slices, 1024>>>(assignments.ptr, matrix.ptr, vectors.ptr, out);
        else moe_routing_naive<<<slices, 1024>>>(assignments.ptr, matrix.ptr, vectors.ptr, out);
    });
}

void attention(bool opt, bool profile) {
    int per_page = opt ? page_tokens : 1;
    std::vector<int> pages(heads * tokens / per_page);
    std::iota(pages.begin(), pages.end(), 0);
    std::mt19937 rng(4090);
    std::shuffle(pages.begin(), pages.end(), rng);
    std::vector<half> query(heads * dims), pool(heads * tokens * 2 * dims);
    std::vector<double> ref(heads * dims);
    for (int head = 0; head < heads; ++head) {
        for (int dim = 0; dim < dims; ++dim) query[head * dims + dim] = __float2half(sample(head * dims + dim));
        double denominator = 0;
        for (int token = 0; token < tokens; ++token) {
            int logical = head * tokens + token;
            int physical = pages[logical / per_page] * per_page + logical % per_page;
            half* key = pool.data() + physical * (2 * dims);
            double score = 0;
            for (int dim = 0; dim < dims; ++dim) {
                key[dim] = __float2half(sample(logical * (2 * dims) + dim + 3571));
                score += __half2float(key[dim]) * __half2float(query[head * dims + dim]);
            }
            double weight = std::exp(score / std::sqrt(double(dims)));
            denominator += weight;
            for (int dim = 0; dim < dims; ++dim) {
                key[dims + dim] = __float2half(sample(logical * (2 * dims) + dims + dim + 3571));
                ref[head * dims + dim] += weight * __half2float(key[dims + dim]);
            }
        }
        for (int dim = 0; dim < dims; ++dim) ref[head * dims + dim] /= denominator;
    }
    Buffer<int> table(pages);
    Buffer<half> queries(query), cache(pool);
    measure(profile, ref, 1e-6, [&](float* out) {
        if (opt) paged_kv_optimized<<<heads, threads>>>(queries.ptr, cache.ptr, table.ptr, out);
        else paged_kv_naive<<<heads, threads>>>(queries.ptr, cache.ptr, table.ptr, out);
    });
}

int main(int argc, char** argv) {
    std::string workload = argc > 1 ? argv[1] : "", variant = argc > 2 ? argv[2] : "";
    bool profile = argc == 4 && std::string(argv[3]) == "profile", opt = variant == "optimized";
    if ((argc != 3 && !profile) || (!opt && variant != "naive") ||
        (workload != "prefill_gemm" && workload != "l2_residency" && workload != "moe_routing" && workload != "paged_kv")) {
        std::fprintf(stderr, "usage: %s {prefill_gemm|l2_residency|moe_routing|paged_kv} {naive|optimized} [profile]\n", argv[0]);
        return 2;
    }
    CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    if (std::string(prop.name).find("RTX 4090") == std::string::npos || prop.major != 8 || prop.minor != 9 ||
        prop.multiProcessorCount != 128 || prop.l2CacheSize != 72 * mib) {
        std::fprintf(stderr, "expected desktop RTX 4090 on visible device 0, found %s\n", prop.name);
        return 1;
    }
    if (workload == "prefill_gemm") gemm(opt, profile);
    else if (workload == "l2_residency") residency(opt, profile);
    else if (workload == "moe_routing") moe(opt, profile);
    else attention(opt, profile);
}
