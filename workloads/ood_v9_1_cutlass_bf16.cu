#include "ood_v9_common.cuh"
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/version.h>

static_assert(CUTLASS_MAJOR == 3 && CUTLASS_MINOR == 6 && CUTLASS_PATCH == 0);
using Scalar = cutlass::bfloat16_t;
using Gemm = cutlass::gemm::device::Gemm<Scalar, cutlass::layout::RowMajor,
    Scalar, cutlass::layout::ColumnMajor, float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<128,128,32>,
    cutlass::gemm::GemmShape<64,64,32>, cutlass::gemm::GemmShape<16,8,16>>;

int main() {
    constexpr int rows = 1024, cols = 3072, depth = 1536;
    Trial trial{"blind_03_cutlass_bf16_gemm", "closed_modern"};
    Buffer<Scalar> left(rows*depth), right(cols*depth);
    Buffer<float> output(rows*cols);
    left.init([](size_t index){ return Scalar(small(index)*0.25f); });
    right.init([](size_t index){ return Scalar(small(index, 311)*0.5f); });
    Gemm product;
    Gemm::Arguments args({rows,cols,depth}, {left.dev,depth}, {right.dev,depth},
                         {output.dev,cols}, {output.dev,cols}, {1,0});
    require(product.initialize(args) == cutlass::Status::kSuccess, "CUTLASS initialization failed");
    sampled(trial, output, [&]{ require(product.run() == cutlass::Status::kSuccess, "CUTLASS launch failed"); },
        [&](size_t index){
            double sum = 0;
            for (int inner = 0; inner < depth; ++inner)
                sum += float(left.host[index/cols*depth+inner])*float(right.host[index%cols*depth+inner]);
            return sum;
        });
    trial.print();
}
