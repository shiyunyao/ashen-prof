#include "ood_v9_common.cuh"
#include <cuda_bf16.h>
#include <mma.h>
#include <cublas_v2.h>
#include <cufft.h>
#include <numeric>

constexpr int Mi = 1 << 20;
__device__ inline int lane_index() { return blockIdx.x * blockDim.x + threadIdx.x; }

extern "C" __global__ void ood_01_stencil2d(const float* input, float* output) {
    __shared__ float tile[18][18];
    int col = threadIdx.x, row = threadIdx.y;
    for (int slot = row*16+col; slot < 324; slot += 256) {
        int src_row = (blockIdx.y*16+slot/18-1) & 2047;
        int src_col = (blockIdx.x*16+slot%18-1) & 2047;
        tile[slot/18][slot%18] = input[src_row*2048+src_col];
    }
    __syncthreads();
    float sum = 0;
    for (int dy = 0; dy < 3; ++dy) for (int dx = 0; dx < 3; ++dx)
        sum += tile[row+dy][col+dx] * (1+3*dy+dx);
    output[(blockIdx.y*16+row)*2048+blockIdx.x*16+col] = sum;
}

extern "C" __global__ void ood_02_dw_conv2d(const float* input, const float* weights, float* output) {
    int pos = lane_index(), plane = pos/(112*112), row = pos/112%112, col = pos%112;
    float sum = 0;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
        if (unsigned(row+dy)<112 && unsigned(col+dx)<112)
            sum += input[pos+112*dy+dx]*weights[(plane%128)*9+3*(dy+1)+dx+1];
    output[pos] = sum;
}

extern "C" __global__ void ood_03_implicit_gemm_conv2d(const float* input, const float* weights, float* output) {
    __shared__ float patch[16][16], filter[16][16];
    int col = threadIdx.x, row = threadIdx.y, pixel = blockIdx.x*16+row;
    int channel = blockIdx.y*16+col;
    float sum = 0;
    for (int base = 0; base < 576; base += 16) {
        int tap = (base+col)/64;
        int py = pixel/56+tap/3-1, px = pixel%56+tap%3-1;
        patch[row][col] = unsigned(py)<56 && unsigned(px)<56 ?
            input[((blockIdx.z*56+py)*56+px)*64+(base+col)%64] : 0;
        filter[row][col] = weights[(base+row)*128+channel];
        __syncthreads();
        for (int inner = 0; inner < 16; ++inner) sum += patch[row][inner]*filter[inner][col];
        __syncthreads();
    }
    output[(blockIdx.z*3136+pixel)*128+channel] = sum;
}

extern "C" __global__ void ood_04_hist_shared(const unsigned char* input, unsigned* bins, unsigned* tickets) {
    __shared__ unsigned local[256];
    local[threadIdx.x] = 0; __syncthreads();
    for (int pos = lane_index(); pos < 8*Mi; pos += gridDim.x*256) atomicAdd(local+input[pos], 1u);
    __syncthreads(); tickets[lane_index()] = atomicAdd(bins+threadIdx.x, local[threadIdx.x]);
}

extern "C" __global__ void ood_05_hist_global_hotspot(const unsigned char* input, unsigned* bins, unsigned* tickets) {
    int pos = lane_index(); tickets[pos] = atomicAdd(bins+input[pos], 1u);
}

extern "C" __global__ void ood_06_blelloch_scan(const float* input, float* output) {
    __shared__ float tree[512];
    int lane = threadIdx.x, base = blockIdx.x*512;
    tree[lane] = input[base+lane]; tree[lane+256] = input[base+lane+256];
    for (int stride = 1; stride < 512; stride *= 2) {
        __syncthreads(); int right = (lane+1)*2*stride-1;
        if (right < 512) tree[right] += tree[right-stride];
    }
    __syncthreads(); if (!lane) tree[511] = 0;
    for (int stride = 256; stride; stride /= 2) {
        __syncthreads(); int right = (lane+1)*2*stride-1;
        if (right < 512) { float left = tree[right-stride]; tree[right-stride] = tree[right]; tree[right] += left; }
    }
    __syncthreads(); output[base+lane] = tree[lane]; output[base+lane+256] = tree[lane+256];
}

extern "C" __global__ void ood_07_bitonic_sort(const float* input, float* output) {
    __shared__ float tile[512];
    int lane = threadIdx.x, base = blockIdx.x*512;
    tile[lane] = input[base+lane]; tile[lane+256] = input[base+lane+256];
    for (int size = 2; size <= 512; size *= 2) for (int stride = size/2; stride; stride /= 2) {
        __syncthreads(); int left = 2*lane-(lane&(stride-1)), right = left+stride;
        float first = tile[left], second = tile[right];
        if ((left & size) ? first < second : first > second) { tile[left] = second; tile[right] = first; }
    }
    __syncthreads(); output[base+lane] = tile[lane]; output[base+lane+256] = tile[lane+256];
}

extern "C" __global__ void ood_08_csr_spmv_powerlaw(const int* offsets, const int* columns,
        const float* values, const float* vector, float* output) {
    int row = lane_index()/32, lane = threadIdx.x%32;
    float sum = 0;
    for (int entry = offsets[row]+lane; entry < offsets[row+1]; entry += 32)
        sum += values[entry] * vector[columns[entry]];
    for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (!lane) output[row] = sum;
}

extern "C" __global__ void ood_09_random_gather_l2spill(const float* table, const unsigned* indices, float* output) {
    int pos = lane_index(); output[pos] = table[indices[pos]];
}

struct alignas(16) Body { double x, y, z, w; };
extern "C" __global__ void ood_10_fp64_nbody(const Body* bodies, double* force) {
    __shared__ Body tile[256];
    int pos = lane_index(); Body body = bodies[pos]; double acc = 0;
    for (int base = 0; base < 8192; base += 256) {
        tile[threadIdx.x] = bodies[base+threadIdx.x]; __syncthreads();
        for (int other = 0; other < 256; ++other) {
            Body src = tile[other]; double dx = src.x-body.x, dy = src.y-body.y, dz = src.z-body.z;
            double inv = rsqrt(dx*dx+dy*dy+dz*dz+0.03125);
            acc += dx*src.w*inv*inv*inv;
        }
        __syncthreads();
    }
    force[pos] = acc;
}

extern "C" __global__ void ood_11_sfu_blackscholes(const float* spot, const float* term, float* call) {
    int pos = lane_index(); float years = term[pos], stock = spot[pos];
    float inv = rsqrtf(years), first = (logf(stock/100.f)+0.05f*years)*inv/0.2f;
    float second = first-0.2f*years*inv;
    call[pos] = 0.5f*(stock*erfcf(-first*0.70710678f)-100.f*expf(-0.03f*years)*erfcf(-second*0.70710678f));
}

extern "C" __global__ void ood_12_dp4a_gemm(const int* left, const int* right, int* output) {
    __shared__ int lhs[16][16], rhs[16][16];
    int row = threadIdx.y, col = threadIdx.x, dest_row = blockIdx.y*16+row, dest_col = blockIdx.x*16+col, sum = 0;
    for (int base = 0; base < 256; base += 16) {
        lhs[row][col] = left[dest_row*256+base+col]; rhs[row][col] = right[dest_col*256+base+row];
        __syncthreads();
        for (int inner = 0; inner < 16; ++inner) sum = __dp4a(lhs[row][inner], rhs[inner][col], sum);
        __syncthreads();
    }
    output[dest_row*1024+dest_col] = sum;
}

extern "C" __global__ void ood_13_bf16_wmma_tallskinny(const __nv_bfloat16* left, const __nv_bfloat16* right, float* output) {
    using namespace nvcuda::wmma;
    int row = blockIdx.x*16, col = (threadIdx.x/32)*16;
    fragment<accumulator,16,16,16,float> acc; fill_fragment(acc,0.f);
    for (int inner = 0; inner < 1024; inner += 16) {
        fragment<matrix_a,16,16,16,__nv_bfloat16,row_major> lhs;
        fragment<matrix_b,16,16,16,__nv_bfloat16,col_major> rhs;
        load_matrix_sync(lhs,left+row*1024+inner,1024); load_matrix_sync(rhs,right+col*1024+inner,1024);
        mma_sync(acc,lhs,rhs,acc);
    }
    store_matrix_sync(output+row*128+col,acc,128,mem_row_major);
}

extern "C" __global__ void ood_14_reg_spill_local(const float* input, float* output) {
    int pos = lane_index(); float seed = input[pos], local[64];
    for (int slot = 0; slot < 64; ++slot) local[slot] = seed*(slot+1)+(slot%7);
    unsigned state = scramble(pos); float sum = 0;
    for (int step = 0; step < 16; ++step) {
        state = state*1664525u+1013904223u; int slot = state >> 26;
        sum += local[slot]; local[slot] += seed;
    }
    output[pos] = sum;
}

extern "C" __global__ void ood_15_mandelbrot_div(int* output) {
    int pos = lane_index(), steps = 0;
    float real = (pos%1024)*(3.f/1024)-2.f, imag = (pos/1024)*(2.f/1024)-1.f, zr = 0, zi = 0;
    while (steps < 256 && __fadd_rn(zr*zr,zi*zi) < 4.f) {
        float next = __fadd_rn(__fsub_rn(zr*zr,zi*zi),real);
        zi = __fadd_rn(__fmul_rn(2*zr,zi),imag); zr = next; ++steps;
    }
    output[pos] = steps;
}

extern "C" __global__ void ood_16_small_grid_latency(const unsigned* links, unsigned* output) {
    __shared__ unsigned partial[2];
    unsigned node = scramble(lane_index()) & (8*Mi-1);
    for (int hop = 0; hop < 256; ++hop) node = links[node];
    for (int delta = 16; delta; delta /= 2) node += __shfl_down_sync(0xffffffff,node,delta);
    if (!(threadIdx.x%32)) partial[threadIdx.x/32] = node;
    __syncthreads(); if (!threadIdx.x) output[blockIdx.x] = partial[0]+partial[1];
}

extern "C" __global__ void ood_23_persistent_queue(unsigned* counter, unsigned* lock, unsigned* output, unsigned* completed) {
    __shared__ unsigned task;
    unsigned count = 0;
    while (true) {
        if (!threadIdx.x) {
            while (atomicCAS(lock,0u,1u) != 0u) __nanosleep(32);
            task = atomicAdd(counter,1u); atomicExch(lock,0u);
        }
        __syncthreads(); unsigned ticket = task; if (ticket >= 4096) break;
        unsigned value = ticket*256+threadIdx.x;
        for (unsigned step = 0; step <= ticket%17; ++step) value = scramble(value);
        output[ticket*256+threadIdx.x] = value; ++count; __syncthreads();
    }
    if (!threadIdx.x) completed[blockIdx.x] = count;
}

static void spatial(Trial& trial, int id) {
    int pixels = id == 1 ? 2048*2048 : id == 2 ? 16*128*112*112 : 8*56*56*64;
    Buffer<float> input(pixels), weights(id == 3 ? 576*128 : 9*128);
    Buffer<float> output(id == 3 ? 8*3136*128 : pixels);
    input.init([](size_t pos){return small(pos);}); weights.init([](size_t pos){return small(pos,37);});
    sampled(trial, output, [&]{
        if (id == 1) ood_01_stencil2d<<<dim3(128,128),dim3(16,16)>>>(input.dev,output.dev);
        if (id == 2) ood_02_dw_conv2d<<<pixels/256,256>>>(input.dev,weights.dev,output.dev);
        if (id == 3) ood_03_implicit_gemm_conv2d<<<dim3(196,8,8),dim3(16,16)>>>(input.dev,weights.dev,output.dev);
    }, [&](int pos){
        float sum = 0;
        int width = id == 1 ? 2048 : id == 2 ? 112 : 56;
        int pixel = id == 3 ? pos/128 : pos, row = pixel/width%width, col = pixel%width;
        for (int tap = 0; tap < 9; ++tap) {
            int py = row+tap/3-1, px = col+tap%3-1;
            if (id == 1) sum += input.host[(py&2047)*2048+(px&2047)]*(tap+1);
            else if (unsigned(py)<width && unsigned(px)<width) {
                int src = (pixel/(width*width)*width+py)*width+px;
                if (id == 2) sum += input.host[src]*weights.host[(pos/(112*112)%128)*9+tap];
                else for (int channel = 0; channel < 64; ++channel)
                    sum += input.host[src*64+channel]*weights.host[(tap*64+channel)*128+pos%128];
            }
        }
        return sum;
    });
}

static void histogram(Trial& trial, bool hotspot) {
    int size = (hotspot ? 2 : 8)*Mi;
    Buffer<unsigned char> input(size); Buffer<unsigned> bins(256), tickets(hotspot ? size : 4096*256);
    unsigned expected[256]{};
    input.init([&](unsigned pos){ unsigned bits = scramble(pos);
        unsigned bin = hotspot ? (pos%5 ? bits%4 : 4+bits%252) : bits%256;
        ++expected[bin]; return bin; });
    trial.measure([&]{
        if (hotspot) ood_05_hist_global_hotspot<<<size/256,256>>>(input.dev,bins.dev,tickets.dev);
        else ood_04_hist_shared<<<4096,256>>>(input.dev,bins.dev,tickets.dev);
    }, [&]{ bins.fill_bytes(0); });
    bins.download(); for (int bin = 0; bin < 256; ++bin) trial.check(bins.host[bin],expected[bin]);
}

static void blockwise(Trial& trial, bool sort) {
    int blocks = sort ? 2048 : 8192;
    Buffer<float> input(blocks*512), output(blocks*512);
    input.init([](unsigned pos){ return int(scramble(pos)%16384)-8192; });
    sampled(trial,output,[&]{
        if (sort) ood_07_bitonic_sort<<<blocks,256>>>(input.dev,output.dev);
        else ood_06_blelloch_scan<<<blocks,256>>>(input.dev,output.dev);
    }, [&](int pos){
        auto begin = input.host.begin()+(pos/512)*512;
        if (!sort) return std::accumulate(begin,begin+pos%512,0.f);
        std::vector<float> ordered(begin,begin+512); std::sort(ordered.begin(),ordered.end()); return ordered[pos%512];
    });
}

static void spmv(Trial& trial) {
    constexpr int rows = 32768;
    Buffer<int> offsets(rows+1); Buffer<float> vector(rows), output(rows);
    for (int row = 0; row < rows; ++row)
        offsets.host[row+1] = offsets.host[row]+std::max(4,4096/(1+row/8));
    offsets.upload(); Buffer<int> columns(offsets.host.back()); Buffer<float> values(columns.host.size());
    columns.init([](unsigned pos){return scramble(pos)%rows;}); values.init([](unsigned pos){return small(pos,53);});
    vector.init([](unsigned pos){return small(pos);});
    sampled(trial,output,[&]{ood_08_csr_spmv_powerlaw<<<rows/8,256>>>(offsets.dev,columns.dev,values.dev,vector.dev,output.dev);},
        [&](int row){float sum = 0; for (int entry = offsets.host[row]; entry < offsets.host[row+1]; ++entry)
            sum += values.host[entry]*vector.host[columns.host[entry]]; return sum;});
}

static void gather(Trial& trial) {
    Buffer<float> table(40*Mi), output(8*Mi); Buffer<unsigned> indices(8*Mi);
    table.init([](unsigned pos){return float(scramble(pos)&0xffffff);});
    indices.init([](unsigned pos){return scramble(pos+73)%(40*Mi);});
    sampled(trial,output,[&]{ood_09_random_gather_l2spill<<<8*Mi/256,256>>>(table.dev,indices.dev,output.dev);},
        [&](int pos){return table.host[indices.host[pos]];});
}

static void nbody(Trial& trial) {
    Buffer<Body> bodies(8192); Buffer<double> output(8192);
    bodies.init([](unsigned pos){return Body{scramble(4*pos)*0x1p-32,scramble(4*pos+1)*0x1p-32,
        scramble(4*pos+2)*0x1p-32,0.5+scramble(4*pos+3)*0x1p-32};});
    sampled(trial,output,[&]{ood_10_fp64_nbody<<<32,256>>>(bodies.dev,output.dev);}, [&](int pos){
        auto center = bodies.host[pos]; double sum = 0;
        for (auto src : bodies.host) {
            double dx = src.x-center.x, dy = src.y-center.y, dz = src.z-center.z;
            double squared = dx*dx+dy*dy+dz*dz+0.03125; sum += src.w*dx/(squared*std::sqrt(squared));
        }
        return sum;
    }, 1e-8);
}

static void pricing(Trial& trial) {
    Buffer<float> spot(4*Mi), term(4*Mi), output(4*Mi);
    spot.init([](unsigned pos){return 60.f+float(scramble(pos)%8000)/100;});
    term.init([](unsigned pos){return 0.1f+float(scramble(pos+73)%3000)/1000;});
    sampled(trial,output,[&]{ood_11_sfu_blackscholes<<<4*Mi/256,256>>>(spot.dev,term.dev,output.dev);}, [&](int pos){
        double years = term.host[pos], stock = spot.host[pos], vol = 0.2*std::sqrt(years);
        double first = (std::log(stock/100)+0.05*years)/vol;
        return 0.5*(stock*std::erfc(-first/std::sqrt(2.))-100*std::exp(-0.03*years)*std::erfc((vol-first)/std::sqrt(2.)));
    }, 3e-5);
}

static void dp4a(Trial& trial) {
    Buffer<int8_t> left(Mi), right(Mi); Buffer<int> output(Mi);
    left.init([](int pos){return small(pos);}); right.init([](int pos){return small(pos,83);});
    sampled(trial,output,[&]{ood_12_dp4a_gemm<<<dim3(64,64),dim3(16,16)>>>(reinterpret_cast<int*>(left.dev),
        reinterpret_cast<int*>(right.dev),output.dev);}, [&](int pos){
        int sum = 0; for (int inner = 0; inner < 1024; ++inner)
            sum += left.host[pos/1024*1024+inner]*right.host[pos%1024*1024+inner]; return sum;});
}

static void bfloat(Trial& trial) {
    Buffer<__nv_bfloat16> left(2304*1024), right(128*1024); Buffer<float> output(2304*128);
    left.init([](int pos){return __float2bfloat16(small(pos));}); right.init([](int pos){return __float2bfloat16(small(pos,87));});
    sampled(trial,output,[&]{ood_13_bf16_wmma_tallskinny<<<144,256>>>(left.dev,right.dev,output.dev);}, [&](int pos){
        int sum = 0; for (int inner = 0; inner < 1024; ++inner)
            sum += int(left.host[pos/128*1024+inner])*int(right.host[pos%128*1024+inner]); return sum;});
}

static void spill(Trial& trial) {
    Buffer<float> input(Mi), output(Mi); input.init([](int pos){return small(pos);});
    sampled(trial,output,[&]{ood_14_reg_spill_local<<<Mi/256,256>>>(input.dev,output.dev);}, [&](int pos){
        int visits[64]{}, sum = 0; unsigned state = scramble(pos);
        for (int step = 0; step < 16; ++step) {state = state*1664525u+1013904223u; int slot = state >> 26;
            sum += int(input.host[pos])*(slot+1+visits[slot]++)+slot%7;}
        return sum;});
}

static void mandelbrot(Trial& trial) {
    Buffer<int> output(Mi);
    sampled(trial,output,[&]{ood_15_mandelbrot_div<<<Mi/256,256>>>(output.dev);}, [](int pos){
        float real = (pos%1024)*(3.f/1024)-2, imag = (pos/1024)*(2.f/1024)-1, zr = 0, zi = 0;
        int count = 0; while (count < 256 && zr*zr+zi*zi < 4) {float next = (zr*zr-zi*zi)+real;
            zi = (2*zr)*zi+imag; zr = next; ++count; } return count;});
}

static void latency(Trial& trial) {
    Buffer<unsigned> links(8*Mi), output(16);
    links.init([](unsigned pos){return scramble(pos)&(8*Mi-1);});
    sampled(trial,output,[&]{ood_16_small_grid_latency<<<16,64>>>(links.dev,output.dev);}, [&](int block){
        unsigned sum = 0; for (int lane = 0; lane < 64; ++lane) {unsigned node = scramble(block*64+lane)&(8*Mi-1);
            for (int hop = 0; hop < 256; ++hop) node = links.host[node]; sum += node;} return sum;});
}

static void library_gemm(Trial& trial, bool batched) {
    int rows = batched ? 512 : 1536, cols = batched ? 512 : 4096, depth = batched ? 512 : 2048, batch = batched ? 32 : 1;
    Buffer<__half> left(batch*rows*depth), right(batch*cols*depth); Buffer<float> output(batch*rows*cols);
    left.init([](int pos){return __float2half(small(pos));}); right.init([](int pos){return __float2half(small(pos,47));});
    cublasHandle_t handle; require(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"cublasCreate failed");
    float alpha = 1, beta = 0;
    sampled(trial,output,[&]{ auto status = batched ? cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,rows,cols,depth,
        &alpha,left.dev,CUDA_R_16F,rows,rows*depth,right.dev,CUDA_R_16F,depth,depth*cols,&beta,
        output.dev,CUDA_R_32F,rows,rows*cols,batch,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT) :
        cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,rows,cols,depth,&alpha,left.dev,CUDA_R_16F,rows,
        right.dev,CUDA_R_16F,depth,&beta,output.dev,CUDA_R_32F,rows,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
        require(status==CUBLAS_STATUS_SUCCESS,"cuBLAS GEMM failed"); }, [&](int pos){
            int member = pos/(rows*cols), row = pos%rows, col = pos/rows%cols, sum = 0;
            for (int inner = 0; inner < depth; ++inner) sum += int(__half2float(left.host[(member*depth+inner)*rows+row]))*
                int(__half2float(right.host[(member*cols+col)*depth+inner])); return sum;});
    cublasDestroy(handle);
}

static void fft(Trial& trial) {
    Buffer<cufftComplex> input(4*Mi), output(4*Mi);
    input.init([](unsigned pos){return make_float2(small(pos),small(pos,83));});
    cufftHandle plan; require(cufftPlan1d(&plan,4096,CUFFT_C2C,1024)==CUFFT_SUCCESS,"FFT plan failed");
    trial.measure([&]{require(cufftExecC2C(plan,input.dev,output.dev,CUFFT_FORWARD)==CUFFT_SUCCESS,"FFT failed");},
                  [&]{output.fill_bytes(0xff);});
    output.download();
    for (unsigned sample = 0; sample < 64; ++sample) {
        int pos = scramble(sample)%(4*Mi); double real = 0, imag = 0;
        for (int inner = 0; inner < 4096; ++inner) {
            auto value = input.host[(pos/4096)*4096+inner]; double phase = -6.283185307179586*((pos%4096)*inner%4096)/4096;
            real += value.x*std::cos(phase)-value.y*std::sin(phase); imag += value.x*std::sin(phase)+value.y*std::cos(phase);
        }
        trial.check(output.host[pos].x,real,0.001); trial.check(output.host[pos].y,imag,0.001);
    }
    cufftDestroy(plan);
}

static void queue(Trial& trial) {
    Buffer<unsigned> counter(1), lock(1), output(4096*256), completed(128);
    trial.measure([&]{ood_23_persistent_queue<<<128,256>>>(counter.dev,lock.dev,output.dev,completed.dev);},
        [&]{counter.fill_bytes(0); lock.fill_bytes(0); completed.fill_bytes(0xff); output.fill_bytes(0xff);});
    completed.download(); trial.check(std::accumulate(completed.host.begin(),completed.host.end(),0ull),4096);
    output.download(); counter.download(); trial.check(counter.host[0],4096+128);
    for (unsigned pos = 0; pos < output.host.size(); ++pos) {unsigned value = pos;
        for (unsigned step = 0; step <= (pos/256)%17; ++step) value = scramble(value);
        trial.check(output.host[pos],value);}
}

int main(int argc, char** argv) {
    const char* names[] = {"", "ood_01_stencil2d", "ood_02_dw_conv2d", "ood_03_implicit_gemm_conv2d", "ood_04_hist_shared",
        "ood_05_hist_global_hotspot", "ood_06_blelloch_scan", "ood_07_bitonic_sort", "ood_08_csr_spmv_powerlaw",
        "ood_09_random_gather_l2spill", "ood_10_fp64_nbody", "ood_11_sfu_blackscholes", "ood_12_dp4a_gemm",
        "ood_13_bf16_wmma_tallskinny", "ood_14_reg_spill_local", "ood_15_mandelbrot_div", "ood_16_small_grid_latency",
        "", "ood_18_cublas_rect_gemm", "ood_19_cublas_batched_gemm", "ood_20_cufft_1d", "", "", "ood_23_persistent_queue"};
    require(argc == 2 && *argv[1], "expected full OOD case name");
    int id = std::find(std::begin(names),std::end(names),std::string(argv[1]))-std::begin(names);
    Trial trial{argv[1], (id==5 || (id>=8 && id<=10) || (id>=14 && id<=16)) ? "hard_irregular" :
        id==23 ? "refusal" : id>=18 ? "closed_modern" : "mainstream"};
    switch (id) {
        case 1: case 2: case 3: spatial(trial,id); break;
        case 4: case 5: histogram(trial,id==5); break;
        case 6: case 7: blockwise(trial,id==7); break;
        case 8: spmv(trial); break; case 9: gather(trial); break; case 10: nbody(trial); break;
        case 11: pricing(trial); break; case 12: dp4a(trial); break; case 13: bfloat(trial); break;
        case 14: spill(trial); break; case 15: mandelbrot(trial); break; case 16: latency(trial); break;
        case 18: case 19: library_gemm(trial,id==19); break; case 20: fft(trial); break; case 23: queue(trial); break;
        default: require(false,"unknown case");
    }
    trial.print();
}
