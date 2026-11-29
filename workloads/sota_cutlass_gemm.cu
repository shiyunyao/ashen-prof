#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <cutlass/gemm/device/gemm.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

using Gemm = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::RowMajor,
    float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 8, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 4>;

static float input_value(size_t i, unsigned salt) {
  return 0.15f * std::sin(float((i * 17 + salt * 31) % 1009) * 0.031f);
}

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) { std::fprintf(stderr, "usage: %s {m1024|m2048} [profile]\n", argv[0]); return 2; }
  const std::string shape = argv[1];
  const bool profile = argc == 3 && std::string(argv[2]) == "profile";
  if (argc == 3 && !profile) { std::fprintf(stderr, "unknown mode: %s\n", argv[2]); return 2; }
  const int m = shape == "m1024" ? 1024 : shape == "m2048" ? 2048 : 0;
  const int k = shape == "m2048" ? 4096 : 1024;
  const int n = shape == "m2048" ? 4096 : 1024;
  if (!m) { std::fprintf(stderr, "unknown shape: %s\n", argv[1]); return 2; }
  std::vector<cutlass::half_t> a(size_t(m) * k), b(size_t(k) * n), c(size_t(m) * n);
  for (size_t i = 0; i < a.size(); ++i) a[i] = cutlass::half_t(input_value(i, 1));
  for (size_t i = 0; i < b.size(); ++i) b[i] = cutlass::half_t(input_value(i, 7));
  cutlass::half_t *da = nullptr, *db = nullptr, *dc = nullptr;
  CUDA_CHECK(cudaMalloc(&da, a.size() * sizeof(*da)));
  CUDA_CHECK(cudaMalloc(&db, b.size() * sizeof(*db)));
  CUDA_CHECK(cudaMalloc(&dc, c.size() * sizeof(*dc)));
  CUDA_CHECK(cudaMemcpy(da, a.data(), a.size() * sizeof(*da), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), b.size() * sizeof(*db), cudaMemcpyHostToDevice));
  Gemm gemm;
  typename Gemm::Arguments args({m, n, k}, {da, k}, {db, n}, {dc, n}, {dc, n}, {1.0f, 0.0f});
  cutlass::Status status = gemm(args);
  if (status != cutlass::Status::kSuccess) { std::fprintf(stderr, "CUTLASS launch failed: %s\n", cutlass::cutlassGetStatusString(status)); return 1; }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(c.data(), dc, c.size() * sizeof(*dc), cudaMemcpyDeviceToHost));
  double checksum = 0.0;
  for (int sample = 0; sample < 16; ++sample) {
    const int row = (sample * 67) % m, col = (sample * 131) % n;
    float expected = 0.0f;
    for (int x = 0; x < k; ++x) expected += float(a[size_t(row) * k + x]) * float(b[size_t(x) * n + col]);
    const float actual = float(c[size_t(row) * n + col]);
    const float tolerance = 0.02f + 0.003f * std::fabs(expected);
    if (!std::isfinite(actual) || !std::isfinite(expected) || !(std::fabs(actual - expected) <= tolerance)) {
      std::fprintf(stderr, "validation failed at (%d,%d): got %.7g expected %.7g\n", row, col, actual, expected); return 1;
    }
    checksum += actual;
  }
  if (!std::isfinite(checksum)) { std::fprintf(stderr, "validation failed: non-finite checksum\n"); return 1; }
  std::printf("validated=16 checksum=%.9g shape=%s\n", checksum, shape.c_str());
  for (int i = 0; i < 3; ++i) {
    status = gemm(args);
    if (status != cutlass::Status::kSuccess) { std::fprintf(stderr, "warmup failed\n"); return 1; }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  if (profile) CUDA_CHECK(cudaProfilerStart());
  status = gemm(args);
  if (profile) CUDA_CHECK(cudaProfilerStop());
  if (status != cutlass::Status::kSuccess) { std::fprintf(stderr, "measured launch failed\n"); return 1; }
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(da); cudaFree(db); cudaFree(dc);
  return 0;
}
