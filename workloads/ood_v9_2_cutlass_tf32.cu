#include "ood_v9_common.cuh"
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/version.h>

static_assert(CUTLASS_MAJOR==3 && CUTLASS_MINOR==6 && CUTLASS_PATCH==0);
using Gemm=cutlass::gemm::device::Gemm<float,cutlass::layout::RowMajor,float,cutlass::layout::ColumnMajor,
    float,cutlass::layout::RowMajor,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128,128,16>,cutlass::gemm::GemmShape<64,64,16>,cutlass::gemm::GemmShape<16,8,8>,
    cutlass::epilogue::thread::LinearCombination<float,4,float,float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,3,4,4,false,cutlass::arch::OpMultiplyAddFastF32>;

int main(){
    constexpr int side=2048;
    Trial trial{"blind12_05_cutlass_tf32_gemm","closed_modern"};
    Buffer<float> left(side*side),right(side*side),output(side*side);
    left.init([](unsigned pos){return (int(scramble(pos)%20001)-10000)*1e-5f;});
    right.init([](unsigned pos){return (int(scramble(pos+931)%20001)-10000)*1e-5f;});
    Gemm product;
    Gemm::Arguments args({side,side,side},{left.dev,side},{right.dev,side},{output.dev,side},{output.dev,side},{1,0});
    require(product.initialize(args)==cutlass::Status::kSuccess,"CUTLASS initialization failed");
    sampled(trial,output,[&]{require(product.run()==cutlass::Status::kSuccess,"CUTLASS launch failed");},[&](int pos){
        double sum=0;
        for(int inner=0;inner<side;++inner) sum+=double(left.host[pos/side*side+inner])*right.host[pos%side*side+inner];
        return sum;
    },1e-4);
    trial.print();
}
