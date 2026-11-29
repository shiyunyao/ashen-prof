#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../.sota_src/marlin/marlin/marlin_cuda_kernel.cu"

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

static float value(size_t i, unsigned salt) {
  return 0.12f * std::sin(float((i * 29 + salt * 47) % 997) * 0.027f);
}

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) { std::fprintf(stderr, "usage: %s {b1|b16|b64} [profile]\n", argv[0]); return 2; }
  const std::string shape = argv[1];
  const bool profile = argc == 3 && std::string(argv[2]) == "profile";
  if (argc == 3 && !profile) { std::fprintf(stderr, "unknown mode: %s\n", argv[2]); return 2; }
  const int m = shape == "b1" ? 1 : shape == "b16" ? 16 : shape == "b64" ? 64 : 0;
  constexpr int k = 4096, n = 11008, group = 128, tile = 16;
  if (!m) { std::fprintf(stderr, "unknown shape: %s\n", argv[1]); return 2; }

  std::vector<half> a(size_t(m) * k), linear(size_t(n) * k), scales(size_t(k / group) * n);
  std::vector<uint8_t> quant(size_t(k) * n);
  for (size_t i = 0; i < a.size(); ++i) a[i] = __float2half(value(i, 3));
  for (size_t i = 0; i < linear.size(); ++i) linear[i] = __float2half(value(i, 11));
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = __float2half(0.025f + 0.005f * float(i % 13));
  for (int row = 0; row < k; ++row) for (int col = 0; col < n; ++col) {
    const float scale = __half2float(scales[size_t(row / group) * n + col]);
    const float q = std::max(0.0f, std::min(15.0f, std::nearbyint(__half2float(linear[size_t(col) * k + row]) / scale) + 8.0f));
    quant[size_t(row) * n + col] = static_cast<uint8_t>(q);
  }

  std::vector<int> perm;
  perm.reserve(1024);
  for (int i = 0; i < 32; ++i) {
    const int col = i / 4;
    const int rows[] = {2 * (i % 4), 2 * (i % 4) + 1, 2 * (i % 4 + 4), 2 * (i % 4 + 4) + 1};
    std::vector<int> perm1;
    for (int block : {0, 1}) for (int row : rows) perm1.push_back(16 * row + col + 8 * block);
    for (int j = 0; j < 4; ++j) for (int p : perm1) perm.push_back(p + 256 * j);
  }
  const int interleave[] = {0, 2, 4, 6, 1, 3, 5, 7};
  std::vector<int> shuffled_perm(perm.size());
  for (size_t base = 0; base < perm.size(); base += 8)
    for (int j = 0; j < 8; ++j) shuffled_perm[base + j] = perm[base + interleave[j]];
  perm.swap(shuffled_perm);

  const size_t packed_rows = k / tile, packed_cols = size_t(n) * tile;
  std::vector<uint8_t> tiled(packed_rows * packed_cols);
  for (int kr = 0; kr < k / tile; ++kr) for (int nc = 0; nc < n / tile; ++nc)
    for (int ki = 0; ki < tile; ++ki) for (int ni = 0; ni < tile; ++ni)
      tiled[size_t(kr) * packed_cols + nc * tile * tile + ki * tile + ni] = quant[size_t(kr * tile + ki) * n + nc * tile + ni];
  std::vector<uint8_t> reordered(tiled.size());
  for (size_t base = 0; base < tiled.size(); base += perm.size())
    for (size_t j = 0; j < perm.size(); ++j) reordered[base + j] = tiled[base + perm[j]];
  std::vector<int32_t> packed(reordered.size() / 8);
  for (size_t i = 0; i < reordered.size(); i += 8) {
    uint32_t word = 0;
    for (unsigned bit = 0; bit < 8; ++bit) word |= uint32_t(reordered[i + bit]) << (4 * bit);
    packed[i / 8] = static_cast<int32_t>(word);
  }
  std::vector<half> packed_scales(scales.size());
  const int scale_perm[] = {0,8,16,24,32,40,48,56, 1,9,17,25,33,41,49,57,
    2,10,18,26,34,42,50,58, 3,11,19,27,35,43,51,59,
    4,12,20,28,36,44,52,60, 5,13,21,29,37,45,53,61,
    6,14,22,30,38,46,54,62, 7,15,23,31,39,47,55,63};
  for (size_t base = 0; base < scales.size(); base += 64)
    for (int j = 0; j < 64; ++j) packed_scales[base + j] = scales[base + scale_perm[j]];

  std::vector<half> output(size_t(m) * n);
  std::vector<int> workspace(n / 128 * 16, 0);
  half *da = nullptr, *dc = nullptr, *ds = nullptr;
  int32_t *db = nullptr, *dw = nullptr;
  CUDA_CHECK(cudaMalloc(&da, a.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&db, packed.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&dc, output.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&ds, packed_scales.size() * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&dw, workspace.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(da, a.data(), a.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, packed.data(), packed.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds, packed_scales.data(), packed_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dw, 0, workspace.size() * sizeof(int)));
  constexpr int tile_k = 128, tile_n = 128;
  constexpr int heldout_smem = STAGES * (64 * tile_k * sizeof(half) + tile_k * tile_n / 2 + tile_n * sizeof(half));
  int blocks = 0;
  if (m == 64) {
    CUDA_CHECK(cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaFuncSetAttribute((Marlin<256, 4, 8, 8, 4, 8>), cudaFuncAttributeMaxDynamicSharedMemorySize, heldout_smem));
  }
  auto launch = [&]() -> int {
    if (m != 64) return marlin_cuda(da, db, dc, ds, m, n, k, dw, group);
    Marlin<256, 4, 8, 8, 4, 8><<<blocks, 256, heldout_smem>>>(
        reinterpret_cast<const int4*>(da), reinterpret_cast<const int4*>(db),
        reinterpret_cast<int4*>(dc), reinterpret_cast<const int4*>(ds), m, n, k, dw);
    return cudaGetLastError();
  };
  const int launch_status = launch();
  if (launch_status) { std::fprintf(stderr, "marlin_cuda returned %d\n", launch_status); return 1; }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(output.data(), dc, output.size() * sizeof(half), cudaMemcpyDeviceToHost));
  double checksum = 0.0;
  for (int sample = 0; sample < 16; ++sample) {
    const int row = sample % m, col = (sample * 137) % n;
    float expected = 0.0f;
    for (int x = 0; x < k; ++x) {
      const float s = __half2float(scales[size_t(x / group) * n + col]);
      const float q = std::max(0.0f, std::min(15.0f, std::nearbyint(__half2float(linear[size_t(col) * k + x]) / s) + 8.0f));
      expected += __half2float(a[size_t(row) * k + x]) * ((q - 8.0f) * s);
    }
    const float actual = __half2float(output[size_t(row) * n + col]);
    const float tolerance = 0.03f + 0.02f * std::fabs(expected);
    if (!std::isfinite(actual) || !std::isfinite(expected) || !(std::fabs(actual - expected) <= tolerance)) {
      std::fprintf(stderr, "validation failed at (%d,%d): got %.7g expected %.7g\n", row, col, actual, expected); return 1;
    }
    checksum += actual;
  }
  if (!std::isfinite(checksum)) { std::fprintf(stderr, "validation failed: non-finite checksum\n"); return 1; }
  std::printf("validated=16 checksum=%.9g shape=%s\n", checksum, shape.c_str());
  for (int i = 0; i < 3; ++i) {
    std::fill(workspace.begin(), workspace.end(), 0);
    CUDA_CHECK(cudaMemcpy(dw, workspace.data(), workspace.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (launch()) return 1;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  if (profile) CUDA_CHECK(cudaProfilerStart());
  const int measured_status = launch();
  if (profile) CUDA_CHECK(cudaProfilerStop());
  if (measured_status) { std::fprintf(stderr, "measured marlin_cuda returned %d\n", measured_status); return 1; }
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(ds); cudaFree(dw);
  return 0;
}
