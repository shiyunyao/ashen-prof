#include "ood_v9_common.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template<class Scalar> void gemm(Trial& trial, int rows, int cols, int depth, cudaDataType_t type) {
    Buffer<Scalar> left(rows*depth), right(depth*cols);
    Buffer<float> output(rows*cols);
    left.init([](size_t index){ return Scalar(small(index, 159)*0.25f); });
    right.init([](size_t index){ return Scalar(small(index, 815)*0.5f); });
    cublasHandle_t handle;
    require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
    const float alpha = 1, beta = 0;
    sampled(trial, output, [&]{
        require(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, depth, &alpha,
                left.dev, type, rows, right.dev, type, depth, &beta, output.dev, CUDA_R_32F,
                rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS, "GemmEx failed");
    }, [&](size_t index){
        double sum = 0;
        for (int inner = 0; inner < depth; ++inner)
            sum += float(left.host[index%rows+rows*inner])*float(right.host[index/rows*depth+inner]);
        return sum;
    });
    require(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS, "cublasDestroy failed");
}

extern "C" __global__ void blind_06_stencil3d(const float* input, float* output) {
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    int col = index%128, row = index/128%128, plane = index/16384;
    float center = input[index];
    if (col && row && plane && col < 127 && row < 127 && plane < 127)
        center = 0.25f*center + 0.125f*(input[index-1]+input[index+1]+input[index-128]+input[index+128]
                                         +input[index-16384]+input[index+16384]);
    output[index] = center;
}

extern "C" __global__ void blind_07_fp64_matmul(const double* left, const double* right, double* output) {
    __shared__ double lhs[16][16], rhs[16][16];
    int lane = threadIdx.x, stripe = threadIdx.y;
    int row = blockIdx.y*16+stripe, col = blockIdx.x*16+lane;
    double sum = 0;
    for (int base = 0; base < 512; base += 16) {
        lhs[stripe][lane] = left[row*512+base+lane];
        rhs[stripe][lane] = right[(base+stripe)*512+col];
        __syncthreads();
        for (int inner = 0; inner < 16; ++inner) sum = fma(lhs[stripe][inner], rhs[inner][lane], sum);
        __syncthreads();
    }
    output[row*512+col] = sum;
}

extern "C" __global__ void blind_08_spmv_ellpack(const int* columns, const float* values,
                                                const float* vector, float* output) {
    int row = blockIdx.x*blockDim.x+threadIdx.x;
    float sum = 0;
    for (int slot = 0; slot < 32; ++slot) {
        int index = slot*65536+row;
        sum += values[index]*vector[columns[index]];
    }
    output[row] = sum;
}

int main(int argc, char** argv) {
    require(argc == 2, "expected blind case name");
    Trial trial{argv[1], "closed_modern"};
    if (trial.name == "blind_01_cublas_fp16_tall") gemm<__half>(trial, 4096, 768, 1536, CUDA_R_16F);
    else if (trial.name == "blind_02_cublas_bf16_gemm") gemm<__nv_bfloat16>(trial, 2048, 2048, 1024, CUDA_R_16BF);
    else if (trial.name == "blind_06_stencil3d") {
        trial.domain = "mainstream";
        constexpr int size = 128*128*128;
        Buffer<float> input(size), output(size);
        input.init([](size_t index){ return small(index, 621); });
        sampled(trial, output, [&]{ blind_06_stencil3d<<<size/256,256>>>(input.dev, output.dev); }, [&](int index){
            for (int stride : {1,128,16384})
                if (index/stride%128 == 0 || index/stride%128 == 127) return input.host[index];
            float sum = 2*input.host[index];
            for (int stride : {1,128,16384}) sum += input.host[index-stride]+input.host[index+stride];
            return sum/8;
        });
    } else if (trial.name == "blind_07_fp64_matmul") {
        trial.domain = "hard_irregular";
        Buffer<double> left(512*512), right(512*512), output(512*512);
        left.init([](size_t index){ return small(index)*0.125; });
        right.init([](size_t index){ return small(index, 918)*0.25; });
        sampled(trial, output, [&]{ blind_07_fp64_matmul<<<dim3(32,32),dim3(16,16)>>>(left.dev,right.dev,output.dev); },
            [&](int index){
                double sum = 0;
                for (int inner = 0; inner < 512; ++inner) sum += left.host[index/512*512+inner]*right.host[inner*512+index%512];
                return sum;
            });
    } else if (trial.name == "blind_08_spmv_ellpack") {
        trial.domain = "hard_irregular";
        constexpr int rows = 65536;
        Buffer<int> columns(rows*32);
        Buffer<float> values(rows*32), vector(rows), output(rows);
        columns.init([](size_t index){ return (index%rows+257*(index/rows))%rows; });
        values.init([](size_t index){ return small(index, 532)*0.25f; });
        vector.init([](size_t index){ return small(index, 747)*0.5f; });
        sampled(trial, output, [&]{ blind_08_spmv_ellpack<<<rows/256,256>>>(columns.dev,values.dev,vector.dev,output.dev); },
            [&](int row){
                double sum = 0;
                for (int slot = 0; slot < 32; ++slot) sum += values.host[slot*rows+row]*vector.host[(row+257*slot)%rows];
                return sum;
            });
    } else require(false, "unknown blind case");
    trial.print();
}
