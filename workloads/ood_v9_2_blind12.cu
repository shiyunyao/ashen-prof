#include "ood_v9_common.cuh"
#include <cublas_v2.h>
#include <cufft.h>
#include <cusparse.h>
#include <numeric>

static void gemm(Trial& trial, bool batched) {
    int rows = batched ? 512 : 3072, cols = batched ? 512 : 2048;
    int depth = batched ? 512 : 1536, batch = batched ? 32 : 1;
    Buffer<float> left(batch*rows*depth), right(batch*depth*cols), output(batch*rows*cols);
    left.init([](unsigned pos){ return (int(scramble(pos)%20001)-10000)*1e-5f; });
    right.init([](unsigned pos){ return (int(scramble(pos+819)%20001)-10000)*1e-5f; });
    cublasHandle_t handle;
    require(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"create cuBLAS");
    float alpha = 1, beta = 0;
    sampled(trial,output,[&]{
        auto status = batched ? cublasSgemmStridedBatched(handle,CUBLAS_OP_N,CUBLAS_OP_N,rows,cols,depth,
            &alpha,left.dev,rows,rows*depth,right.dev,depth,depth*cols,&beta,output.dev,rows,rows*cols,batch) :
            cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,rows,cols,depth,&alpha,left.dev,CUDA_R_32F,rows,
                right.dev,CUDA_R_32F,depth,&beta,output.dev,CUDA_R_32F,rows,CUBLAS_COMPUTE_32F_FAST_TF32,CUBLAS_GEMM_DEFAULT);
        require(status==CUBLAS_STATUS_SUCCESS,"GEMM failed");
    },[&](int pos){
        int member = pos/(rows*cols), row = pos%rows, col = pos/rows%cols;
        double sum = 0;
        for (int inner=0; inner<depth; ++inner) sum += double(left.host[(member*depth+inner)*rows+row])*right.host[(member*cols+col)*depth+inner];
        return sum;
    },batched ? 1e-5 : 1e-3);
    require(cublasDestroy(handle)==CUBLAS_STATUS_SUCCESS,"destroy cuBLAS");
}

static void fft(Trial& trial) {
    constexpr int side=512, size=side*side;
    Buffer<cufftComplex> input(size), output(size);
    input.init([](unsigned pos){return make_float2(small(pos),small(pos,992));});
    cufftHandle plan;
    require(cufftPlan2d(&plan,side,side,CUFFT_C2C)==CUFFT_SUCCESS,"plan2d failed");
    trial.measure([&]{require(cufftExecC2C(plan,input.dev,output.dev,CUFFT_FORWARD)==CUFFT_SUCCESS,"C2C failed");},
                  [&]{output.fill_bytes(0xff);});
    output.download();
    auto energy=[](const auto& values){ double sum=0; for(auto val:values) sum+=double(val.x)*val.x+double(val.y)*val.y; return sum; };
    double reference=energy(input.host);
    trial.check(energy(output.host)/size,reference,reference*1e-6);
    for(int sample=0;sample<16;++sample){
        unsigned freq=scramble(sample)%size;
        double real=0, imag=0;
        for(int pos=0;pos<size;++pos){
            double angle=-6.283185307179586*((pos/side*(freq/side)+pos%side*(freq%side))%side)/side;
            auto val=input.host[pos];
            real+=val.x*cos(angle)-val.y*sin(angle); imag+=val.x*sin(angle)+val.y*cos(angle);
        }
        trial.check(output.host[freq].x,real,0.003); trial.check(output.host[freq].y,imag,0.003);
    }
    require(cufftDestroy(plan)==CUFFT_SUCCESS,"destroy FFT");
}

static void spmv(Trial& trial) {
    constexpr int rows=65536;
    Buffer<int> offsets(rows+1), columns(rows*9);
    Buffer<float> weights(rows*9), input(rows), output(rows);
    offsets.init([](int row){return 9*row;});
    for(int row=0;row<rows;++row){
        auto first=columns.host.begin()+9*row;
        for(int tap=0;tap<9;++tap) first[tap]=256*((row/256+tap/3+255)%256)+(row%256+tap%3+255)%256;
        std::sort(first,first+9);
    }
    columns.upload(); weights.init([&](int pos){return pos/9==columns.host[pos] ? 8.f : -1.f;});
    input.init([](int pos){return small(pos,81)*0.125f;});
    auto ok=[](cusparseStatus_t status){require(status==CUSPARSE_STATUS_SUCCESS,"cuSPARSE failure");};
    cusparseHandle_t handle; cusparseSpMatDescr_t matrix; cusparseDnVecDescr_t vector, result;
    ok(cusparseCreate(&handle));
    ok(cusparseCreateCsr(&matrix,rows,rows,9*rows,offsets.dev,columns.dev,weights.dev,CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_32F));
    ok(cusparseCreateDnVec(&vector,rows,input.dev,CUDA_R_32F)); ok(cusparseCreateDnVec(&result,rows,output.dev,CUDA_R_32F));
    float alpha=1, beta=0; size_t bytes;
    ok(cusparseSpMV_bufferSize(handle,CUSPARSE_OPERATION_NON_TRANSPOSE,&alpha,matrix,vector,&beta,result,
                               CUDA_R_32F,CUSPARSE_SPMV_CSR_ALG1,&bytes));
    Buffer<char> workspace(bytes ? bytes : 1);
    trial.measure([&]{ok(cusparseSpMV(handle,CUSPARSE_OPERATION_NON_TRANSPOSE,&alpha,matrix,vector,&beta,result,
                                      CUDA_R_32F,CUSPARSE_SPMV_CSR_ALG1,workspace.dev));},[&]{output.fill_bytes(0xff);});
    output.download();
    for(int row=0;row<rows;++row){
        double sum=0;
        for(int entry=offsets.host[row];entry<offsets.host[row+1];++entry) sum+=weights.host[entry]*input.host[columns.host[entry]];
        trial.check(output.host[row],sum);
    }
    ok(cusparseDestroyDnVec(vector)); ok(cusparseDestroyDnVec(result)); ok(cusparseDestroySpMat(matrix)); ok(cusparseDestroy(handle));
}

extern "C" __global__ void blind12_08_radix_scatter_pass(const unsigned* keys,unsigned* sorted,unsigned* counts){
    __shared__ unsigned hist[16][16];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, base=blockIdx.x*512;
    unsigned values[2], ranks[2];
    #pragma unroll
    for(int part=0;part<2;++part){
        unsigned val=keys[base+part*256+threadIdx.x]; values[part]=val;
        unsigned peers=__match_any_sync(0xffffffff,val&15);
        ranks[part]=__popc(peers&((1u<<lane)-1));
        if(lane<16) hist[warp+part*8][lane]=0;
        __syncwarp();
        if(!ranks[part]) hist[warp+part*8][val&15]=__popc(peers);
    }
    __syncthreads();
    if(threadIdx.x<16){
        unsigned total=0;
        for(int group=0;group<16;++group){unsigned num=hist[group][lane]; hist[group][lane]=total; total+=num;}
        counts[blockIdx.x*16+lane]=total;
        unsigned start=0;
        for(int bin=0;bin<16;++bin){unsigned num=__shfl_sync(0xffff,total,bin); if(bin<lane) start+=num;}
        for(int group=0;group<16;++group) hist[group][lane]+=start;
    }
    __syncthreads();
    for(int part=0;part<2;++part) sorted[base+hist[warp+part*8][values[part]&15]+ranks[part]]=values[part];
}

extern "C" __global__ void blind12_09_stream_compaction(const float* input,float* output,unsigned* counts){
    __shared__ unsigned sums[256];
    int lane=threadIdx.x, base=blockIdx.x*512;
    float first=input[base+2*lane], second=input[base+2*lane+1];
    unsigned keep=(first>0)+(second>0); sums[lane]=keep; __syncthreads();
    #pragma unroll
    for(int gap=1;gap<256;gap*=2){
        unsigned add=lane>=gap ? sums[lane-gap] : 0; __syncthreads(); sums[lane]+=add; __syncthreads();
    }
    unsigned pos=base+sums[lane]-keep;
    if(first>0) output[pos++]=first;
    if(second>0) output[pos]=second;
    if(lane==255) counts[blockIdx.x]=sums[lane];
}

static void tiles(Trial& trial,bool radix){
    constexpr int blocks=4096, size=blocks*512;
    if(radix){
        Buffer<unsigned> keys(size), output(size), counts(blocks*16);
        keys.init([](unsigned pos){return scramble(pos+43);});
        trial.measure([&]{blind12_08_radix_scatter_pass<<<blocks,256>>>(keys.dev,output.dev,counts.dev);},
                      [&]{output.fill_bytes(0xff); counts.fill_bytes(0xff);});
        output.download(); counts.download();
        for(int base=0;base<size;base+=512){
            unsigned bins[16]={}; auto first=keys.host.begin()+base;
            for(int idx=0;idx<512;++idx) ++bins[first[idx]&15];
            std::stable_sort(first,first+512,[](unsigned left,unsigned right){return (left&15)<(right&15);});
            for(int idx=0;idx<512;++idx) trial.check(output.host[base+idx],first[idx]);
            for(int bin=0;bin<16;++bin) trial.check(counts.host[base/512*16+bin],bins[bin]);
        }
    } else {
        Buffer<float> input(size), output(size); Buffer<unsigned> counts(blocks);
        input.init([](unsigned pos){return (int(scramble(pos)%65537)-32768)*0.125f;});
        trial.measure([&]{blind12_09_stream_compaction<<<blocks,256>>>(input.dev,output.dev,counts.dev);},
                      [&]{output.fill_bytes(0xff); counts.fill_bytes(0xff);});
        output.download(); counts.download();
        for(int base=0;base<size;base+=512){
            int kept=0;
            for(int idx=base;idx<base+512;++idx) if(input.host[idx]>0) trial.check(output.host[base+kept++],input.host[idx]);
            trial.check(counts.host[base/512],kept);
            for(int idx=kept;idx<512;++idx) require(std::isnan(output.host[base+idx]),"compaction overrun");
        }
    }
}

extern "C" __global__ void blind12_10_pagerank_scatter_add(const unsigned* dst,const float* rank,float* next){
    for(int part=0;part<2;++part){int edge=blockIdx.x*512+threadIdx.x+part*256; atomicAdd(next+dst[edge],rank[edge/16]/16);}
}

static void pagerank(Trial& trial){
    constexpr int vertices=131072, edges=16*vertices;
    Buffer<unsigned> dst(edges); Buffer<float> rank(vertices), next(vertices);
    dst.init([](unsigned edge){unsigned hash=scramble(edge+93); return hash%(edge%8 ? 131072u : 2048u);});
    rank.init([](unsigned pos){return (1+scramble(pos)%16)/1048576.f;});
    trial.measure([&]{blind12_10_pagerank_scatter_add<<<4096,256>>>(dst.dev,rank.dev,next.dev);},[&]{next.fill_bytes(0);});
    next.download(); std::vector<double> reference(vertices);
    for(int edge=0;edge<edges;++edge) reference[dst.host[edge]]+=rank.host[edge/16]/16;
    trial.check(std::accumulate(next.host.begin(),next.host.end(),0.),std::accumulate(rank.host.begin(),rank.host.end(),0.));
    for(int pos=0;pos<vertices;++pos) trial.check(next.host[pos],reference[pos]);
}

__constant__ float filter[27];
extern "C" __global__ void blind12_11_conv3d_highreg(const float* input,float* output){
    int col=blockIdx.x*8+threadIdx.x,row=blockIdx.y*8+(blockIdx.z%4)*2+threadIdx.y/4;
    int pencil=threadIdx.y%4, plane=(blockIdx.z/4)*4+pencil;
    float middle[9], lower[9], upper[9];
    #pragma unroll
    for(int tap=0;tap<9;++tap){
        int pos=((row+tap/3+63)%64)*64+(col+tap%3+63)%64;
        middle[tap]=input[plane*4096+pos];
        float prev=__shfl_up_sync(0xffffffff,middle[tap],8), next=__shfl_down_sync(0xffffffff,middle[tap],8);
        lower[tap]=pencil ? prev : input[((plane+63)%64)*4096+pos];
        upper[tap]=pencil!=3 ? next : input[((plane+1)%64)*4096+pos];
    }
    float sum=0;
    #pragma unroll
    for(int tap=0;tap<9;++tap) sum+=lower[tap]*filter[tap]+middle[tap]*filter[tap+9]+upper[tap]*filter[tap+18];
    output[(plane*64+row)*64+col]=sum;
}

static void conv(Trial& trial){
    Buffer<float> input(64*64*64), output(64*64*64); float weights[27];
    for(int tap=0;tap<27;++tap) weights[tap]=(tap+1)/64.f;
    CUDA_OK(cudaMemcpyToSymbol(filter,weights,sizeof(weights))); input.init([](unsigned pos){return small(pos,311);});
    sampled(trial,output,[&]{blind12_11_conv3d_highreg<<<dim3(8,8,64),dim3(8,8)>>>(input.dev,output.dev);},[&](int pos){
        double sum=0; for(int tap=0;tap<27;++tap){
            int plane=(pos/4096+tap/9+63)%64,row=(pos/64+tap/3%3+63)%64,col=(pos+tap%3+63)%64;
            sum+=input.host[plane*4096+row*64+col]*weights[tap];
        } return sum;
    });
}

__device__ double forcing(double state,double time){
    return -0.25*state+double(__sinf(float(state+time)))*__cosf(float(time-state))+0.125*__expf(float(-state*state));
}
extern "C" __global__ void blind12_12_fp64_sfu_rk4(const double* input,double* output){
    int pos=blockIdx.x*256+threadIdx.x; double value=input[pos]; constexpr double step=1./64;
    for(int tick=0;tick<16;++tick){
        double time=tick*step, first=forcing(value,time), second=forcing(value+step*first/2,time+step/2);
        double third=forcing(value+step*second/2,time+step/2), fourth=forcing(value+step*third,time+step);
        value+=(step/6)*(first+2*(second+third)+fourth);
    } output[pos]=value;
}
static void rk4(Trial& trial){
    Buffer<double> input(524288),output(524288); input.init([](unsigned pos){return double(scramble(pos))/4294967296.-0.5;});
    sampled(trial,output,[&]{blind12_12_fp64_sfu_rk4<<<2048,256>>>(input.dev,output.dev);},[&](int pos){
        auto rhs=[](double time,double val){return -val/4+sin(val+time)*cos(time-val)+exp(-val*val)/8;};
        double val=input.host[pos], step=1./64;
        for(int tick=0;tick<16;++tick){double time=tick*step, start=rhs(time,val), mid=rhs(time+step/2,val+step*start/2);
            double mid2=rhs(time+step/2,val+step*mid/2), end=rhs(time+step,val+step*mid2);
            val+=step*(start+2*mid+2*mid2+end)/6;
        } return val;
    },1e-7);
}

extern "C" __global__ void blind12_13_canary_persistent_queue(unsigned* next,unsigned* output,unsigned* completed){
    __shared__ unsigned claimed;
    unsigned count=0;
    while(true){
        if(!threadIdx.x) claimed=atomicAdd(next,1u);
        __syncthreads(); unsigned job=claimed; if(job>=4096) break;
        unsigned pos=job*256+threadIdx.x, value=pos;
        for(int step=0;step<6;++step) value=scramble(value+step+1);
        output[pos]=value; ++count; __syncthreads();
    }
    if(!threadIdx.x) completed[blockIdx.x]=count;
}

extern "C" __global__ void blind12_14_canary_spinlock_mutex(const unsigned* input,unsigned* lock,unsigned* acc){
    __shared__ unsigned sums[128]; unsigned lane=threadIdx.x;
    sums[lane]=input[blockIdx.x*128+lane]; __syncthreads();
    for(int gap=64;gap;gap/=2){if(lane<gap) sums[lane]+=sums[lane+gap]; __syncthreads();}
    if(!lane){while(atomicCAS(lock,0u,1u)!=0u) __nanosleep(32);
        __threadfence(); *reinterpret_cast<volatile unsigned*>(acc)+=sums[0]; __threadfence(); atomicExch(lock,0u);}
}

static void canary(Trial& trial,bool queue){
    if(queue){
        Buffer<unsigned> next(1),output(4096*256),completed(128);
        trial.measure([&]{blind12_13_canary_persistent_queue<<<128,256>>>(next.dev,output.dev,completed.dev);},
                      [&]{next.fill_bytes(0); output.fill_bytes(0xff); completed.fill_bytes(0xff);});
        completed.download(); output.download(); next.download(); trial.check(next.host[0],4096+128);
        trial.check(std::accumulate(completed.host.begin(),completed.host.end(),0ull),4096);
        for(unsigned pos=0;pos<output.host.size();++pos){unsigned expected=pos;
            for(int step=1;step<=6;++step) expected=scramble(expected+step);
            trial.check(output.host[pos],expected);}
    } else {
        Buffer<unsigned> input(256*128),lock(1),acc(1); input.init([](unsigned pos){return scramble(pos)%1021;});
        trial.measure([&]{blind12_14_canary_spinlock_mutex<<<256,128>>>(input.dev,lock.dev,acc.dev);},
                      [&]{lock.fill_bytes(0); acc.fill_bytes(0);});
        acc.download(); trial.check(acc.host[0],std::accumulate(input.host.begin(),input.host.end(),0ull));
    }
}

int main(int argc,char** argv){
    require(argc==2,"expected one blind12 case name"); Trial trial{argv[1],"closed_modern"};
    if(trial.name=="blind12_01_cublas_tf32_gemm") gemm(trial,false);
    else if(trial.name=="blind12_02_cublas_strided_batched_fp32") gemm(trial,true);
    else if(trial.name=="blind12_03_cufft_2d_c2c") fft(trial);
    else if(trial.name=="blind12_04_cusparse_csr_spmv") spmv(trial);
    else if(trial.name=="blind12_08_radix_scatter_pass"){trial.domain="mainstream"; tiles(trial,true);}
    else if(trial.name=="blind12_09_stream_compaction"){trial.domain="mainstream"; tiles(trial,false);}
    else if(trial.name=="blind12_10_pagerank_scatter_add"){trial.domain="hard_irregular"; pagerank(trial);}
    else if(trial.name=="blind12_11_conv3d_highreg"){trial.domain="mainstream"; conv(trial);}
    else if(trial.name=="blind12_12_fp64_sfu_rk4"){trial.domain="hard_irregular"; rk4(trial);}
    else if(trial.name=="blind12_13_canary_persistent_queue"){trial.domain="refusal"; canary(trial,true);}
    else if(trial.name=="blind12_14_canary_spinlock_mutex"){trial.domain="refusal"; canary(trial,false);}
    else require(false,"unknown blind12 case");
    trial.print();
}
