#include "ood_v9_common.cuh"
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/version.h>

static_assert(CUTLASS_MAJOR == 3 && CUTLASS_MINOR == 6 && CUTLASS_PATCH == 0);
using Product = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor, int8_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::RowMajor, int32_t, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, cutlass::gemm::GemmShape<16, 8, 32>>;

int main() {
    constexpr int rows = 1536, cols = 3072, depth = 2048;
    Trial trial{"ood_17_cutlass_imma_rect", "closed_modern"};
    Buffer<int8_t> left(rows * depth), right(cols * depth);
    Buffer<int32_t> output(rows * cols);
    left.init([](size_t index){ return small(index); });
    right.init([](size_t index){ return small(index, 71); });
    Product product;
    Product::Arguments args({rows, cols, depth}, {left.dev, depth}, {right.dev, depth},
                            {output.dev, cols}, {output.dev, cols}, {1, 0});
    require(product.initialize(args) == cutlass::Status::kSuccess, "CUTLASS initialization failed");
    sampled(trial, output, [&]{ require(product.run() == cutlass::Status::kSuccess, "CUTLASS launch failed"); },
        [&](size_t index){
            int sum = 0;
            for (int inner = 0; inner < depth; ++inner)
                sum += left.host[index/cols*depth+inner] * right.host[index%cols*depth+inner];
            return sum;
        });
    trial.print();
}
