#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using U = unsigned;
using Tick = unsigned long long;
using std::string;
constexpr int KiB=1024, MiB=1024*KiB;
#define CHECK(expr) do { auto error=(expr); if(error!=cudaSuccess) throw std::runtime_error(string(#expr)+": "+cudaGetErrorString(error)); } while(0)
struct Args { U *data,*out; Tick *ticks; int iters,words,param; cudaTextureObject_t tex; };
__device__ U tid() { return blockIdx.x*blockDim.x+threadIdx.x; }
__device__ U width() { return gridDim.x*blockDim.x; }
__device__ U mad(U value,U factor,U add) { asm volatile("mad.lo.s32 %0,%0,%1,%2;":"+r"(value):"r"(factor),"r"(add)); return value; }
__device__ float fma32(float value,float factor) { asm volatile("fma.rn.f32 %0,%0,%1,%1;":"+f"(value):"f"(factor)); return value; }
__device__ float ex2(float value) { asm volatile("ex2.approx.ftz.f32 %0,%0;":"+f"(value)); return value; }
enum Op { FP,DF,INT,DP,SFU,HF,HB,HT,IS,QF };
struct Frag { U x,y,z,w; };
#define MMA(inst) asm volatile(inst " {%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};":"+r"(acc.x),"+r"(acc.y),"+r"(acc.z),"+r"(acc.w):"r"(operand))
template<int op> __device__ void tensor(Frag &acc,U operand) {
    if constexpr(op==HF) MMA("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32");
    if constexpr(op==HB) MMA("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32");
    if constexpr(op==HT) MMA("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32");
    if constexpr(op==IS) MMA("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32");
    if constexpr(op==QF) MMA("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32");
}
template<int op,int ilp,int mix=-1> struct Compute {
    __device__ static U run(Args args) {
        __shared__ volatile U scratch[1024];
        U seed=tid()+1, operand=op==HT ? 0x3f000000u+((seed&7)<<13) : 0x30303030u+(seed&7);
        float factor=__uint_as_float(0x3f7fff00+(seed&127)), other=0.5f;
        U extra=seed; if constexpr(mix==10) scratch[threadIdx.x]=seed;
        Frag frag[ilp]; double wide[ilp]; float scalar[ilp]; U integer[ilp];
        #pragma unroll
        for(int slot=0;slot<ilp;++slot) { frag[slot]={U(slot),seed,seed,seed}; wide[slot]=scalar[slot]=float(slot+1); integer[slot]=seed+slot; }
        for(int iter=0;iter<args.iters;++iter) {
            #pragma unroll
            for(int slot=0;slot<ilp;++slot) {
                if constexpr(op>=HF) tensor<op>(frag[slot],operand);
                if constexpr(op==FP) scalar[slot]=fma32(scalar[slot],factor);
                if constexpr(op==DF) asm volatile("fma.rn.f64 %0,%0,%1,%1;":"+d"(wide[slot]):"d"(double(factor)));
                if constexpr(op==INT) integer[slot]=mad(integer[slot],operand,seed);
                if constexpr(op==DP) asm volatile("dp4a.s32.s32 %0,%1,%1,%0;":"+r"(integer[slot]):"r"(operand));
                if constexpr(op==SFU) scalar[slot]=ex2(scalar[slot]);
                if constexpr(mix==FP) other=fma32(other,factor);
                if constexpr(mix==INT) extra=mad(extra,operand,seed);
                if constexpr(mix==SFU) other=ex2(other);
                if constexpr(mix==10) extra+=scratch[threadIdx.x];
            }
        }
        U sum=extra+__float_as_uint(other);
        #pragma unroll
        for(int slot=0;slot<ilp;++slot) {
            if constexpr(op>=HF) sum+=frag[slot].x+frag[slot].y+frag[slot].z+frag[slot].w;
            else if constexpr(op==DF) sum+=__double2hiint(wide[slot]);
            else if constexpr(op==FP || op==SFU) sum+=__float_as_uint(scalar[slot]);
            else sum+=integer[slot];
        }
        return sum;
    }
};
template<int mode> struct Control {
    __device__ static U run(Args args) {
        U acc=tid()+1,other=acc+1, factor=acc|3;
        for(int iter=0;iter<args.iters;++iter) {
            if constexpr(mode<2) {
                int trips=mode ? 1+(threadIdx.x&31) : 16+((threadIdx.x>>5)&1);
                #pragma unroll 1
                for(int step=0;step<trips;++step) acc=mad(acc,factor,3);
            } else if constexpr(mode<4) {
                acc=mad(acc,factor,3);
                if constexpr(mode==2) acc=mad(acc,factor,5); else other=mad(other,factor,5);
            } else if constexpr(mode==4) {
                #pragma unroll 1
                for(int step=0;step<2048;++step) acc=mad(acc,factor,step+1);
            } else {
                #pragma unroll 2048
                for(int step=0;step<2048;++step) acc=mad(acc,factor,step+1);
            }
        }
        return acc+other;
    }
};
__constant__ U table[1024];
template<int mode> struct Stream {
    __device__ static U run(Args args) {
        U sum=0, words=args.words, base=0;
        U start=tid(),step=width();
        if constexpr(mode==3) { words=96*KiB/4; base=blockIdx.x*words; start=threadIdx.x; step=blockDim.x; }
        for(int iter=0;iter<args.iters;++iter) for(U index=start;index<words;index+=step) {
            U addr=index;
            if constexpr(mode==4) { U group=32*args.param; addr=(index & ~(group-1))+(index%32)*args.param+(index%group)/32; }
            volatile U *ptr=args.data+base+addr;
            if constexpr(mode==1) *ptr=index+iter;
            else if constexpr(mode==2) { if((index/32)&1) *ptr=index+iter; else sum+=*ptr; }
            else { U val; asm volatile("ld.global.ca.u32 %0,[%1];":"=r"(val):"l"(args.data+base+addr)); sum+=val; }
        }
        return sum;
    }
};
template<int mode> struct VecStream {
    __device__ static U run(Args args) {
        auto data=reinterpret_cast<uint4*>(args.data);
        U count=args.words/4, sum=0;
        for(int iter=0;iter<args.iters;++iter) for(U index=tid();index<count;index+=width()) {
            if(mode==1 || (mode==2 && ((index/32)&1))) {
                U base=4*index+iter;
                asm volatile("st.global.wb.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(data+index),"r"(base),"r"(base+1),"r"(base+2),"r"(base+3):"memory");
            } else {
                uint4 val;
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(val.x),"=r"(val.y),"=r"(val.z),"=r"(val.w):"l"(data+index):"memory");
                sum+=val.x+val.y+val.z+val.w;
            }
        }
        return sum;
    }
};
template<int mode,int size=1> struct Space {
    __device__ static U run(Args args) {
        __shared__ volatile U banks[1024]; volatile U local[size];
        U lane=threadIdx.x&31, acc=tid(),index=lane;
        if constexpr(mode<=1) { for(U pos=threadIdx.x;pos<1024;pos+=blockDim.x) banks[pos]=(pos+33)&1023; __syncthreads(); }
        if constexpr(mode==2) for(int pos=0;pos<size;++pos) local[pos]=acc+pos;
        for(int iter=0;iter<args.iters;++iter) {
            if constexpr(mode==0) acc+=banks[(lane*args.param+U(iter))&1023];
            if constexpr(mode==1) index=banks[index];
            if constexpr(mode==2) { index=(acc+iter)&(size-1); acc+=local[index]; local[index]=acc; }
            if constexpr(mode==3 || mode==4) { U address=U(__cvta_generic_to_constant(table))+4*((iter+(mode==4?lane:0))&1023); U val; asm volatile("ld.const.u32 %0,[%1];":"=r"(val):"r"(address)); acc+=val; }
            if constexpr(mode==5) { auto vec=tex1Dfetch<float4>(args.tex,(tid()+iter*width())%(args.words/4)); acc+=__float_as_uint(vec.x)+__float_as_uint(vec.y)+__float_as_uint(vec.z)+__float_as_uint(vec.w); }
            if constexpr(mode==6) { auto vec=tex1D<float4>(args.tex,float((tid()+iter*width())%(args.words/4))+0.5f); acc+=__float_as_uint(vec.x)+__float_as_uint(vec.y)+__float_as_uint(vec.z)+__float_as_uint(vec.w); }
        }
        return acc+index;
    }
};
template<int stages> struct Async {
    __device__ static U run(Args args) {
        extern __shared__ uint4 tiles[]; U sum=0;
        for(int iter=0;iter<args.iters+stages-1;++iter) {
            if(iter<args.iters) {
                U dst=__cvta_generic_to_shared(tiles+(iter%stages)*blockDim.x+threadIdx.x);
                auto src=reinterpret_cast<uint4*>(args.data)+((iter*width()+tid())%(args.words/4));
                asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(dst),"l"(src):"memory");
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group %0;"::"n"(stages-1):"memory");
            if(iter>=stages-1) { auto val=tiles[((iter-stages+1)%stages)*blockDim.x+threadIdx.x]; sum+=val.x+val.y+val.z+val.w; }
        }
        return sum;
    }
};
__device__ U permute(U index,U mask) { index=(index^(index>>13))*0x9e3779b1u & mask; return index^(index>>11); }
enum Layout { Values, Contig, Random, Page };
__global__ void prepare(U *data,U words,int layout,U stride) {
    for(U pos=tid();pos<words;pos+=width()) {
        U next=(pos+stride)&(words-1);
        if(layout==Random) data[permute(pos,words-1)]=permute(next,words-1);
        else if(layout==Page || layout==Contig) data[pos]=next;
        else data[pos]=pos*1664525u+1013904223u;
    }
}
template<int ilp,bool random=false,bool tlb=false,bool ca=false> struct Chase {
    __device__ static U run(Args args) {
        U pos[ilp],mask=args.words-1;
        #pragma unroll
        for(int slot=0;slot<ilp;++slot) { U start=(tid()+slot*width())&mask; pos[slot]=random?permute(start,mask):tlb?(threadIdx.x&31):start; }
        for(int iter=0;iter<args.iters/ilp;++iter) {
            #pragma unroll
            for(int slot=0;slot<ilp;++slot) {
                if constexpr(ca) asm volatile("ld.global.ca.u32 %0,[%1];":"=r"(pos[slot]):"l"(args.data+pos[slot]));
                else asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(pos[slot]):"l"(args.data+pos[slot]));
            }
        }
        U sum=0; for(int slot=0;slot<ilp;++slot) sum+=pos[slot]; return sum;
    }
};
template<int mode> struct Sync {
    __device__ static U run(Args args) {
        U acc=tid()+1;
        for(int iter=0;iter<args.iters;++iter) {
            if constexpr(mode<2) { if(mode==1 && threadIdx.x<32) for(int step=0;step<16;++step) acc=mad(acc,33,step); __syncthreads(); }
            else { reinterpret_cast<volatile U*>(args.data)[tid()]=acc; if constexpr(mode==2) __threadfence_block(); else __threadfence(); }
            acc=mad(acc,33,iter);
        }
        return acc;
    }
};
template<int mode> struct Atomic {
    __device__ static U run(Args args) {
        __shared__ U counters[32]; if constexpr(mode==2) { if(threadIdx.x<32) counters[threadIdx.x]=0; __syncthreads(); }
        U sum=0; for(int iter=0;iter<args.iters;++iter) {
            U addr=tid()&(args.param-1);
            if constexpr(mode==3) addr=(blockIdx.x+iter)&255;
            if constexpr(mode==2) sum+=atomicAdd(counters+addr,1u);
            else if constexpr(mode==1) asm volatile("red.global.add.u32 [%0],1;"::"l"(args.data+addr):"memory");
            else sum+=atomicAdd(args.data+addr,1u);
        }
        return sum;
    }
};
struct Occupancy {
    __device__ static U run(Args args) {
        int trips=args.iters;
        if((args.param==1 && blockIdx.x<gridDim.x/8) || (args.param==2 && blockIdx.x>=gridDim.x-gridDim.x/8)) trips*=8;
        U acc=tid(); for(int iter=0;iter<trips;++iter) acc=mad(acc,33,iter); return acc;
    }
};
struct Queue {
    __device__ static U run(Args args) {
        __shared__ U ticket; U sum=tid();
        if(threadIdx.x==0) {
            if(blockIdx.x==0) atomicExch(args.data+1,1u);
            else while(atomicCAS(args.data+1,1u,1u)!=1u) __nanosleep(64);
        }
        for(;;) { if(threadIdx.x==0) ticket=atomicAdd(args.data,1u); __syncthreads();
            U job=ticket; if(job>=U(args.iters)) break;
            sum=mad(sum,33,job); __syncthreads(); }
        return sum;
    }
};
template<class Body> __global__ void bench(Args args) {
    Tick begin=clock64(); U value=Body::run(args); args.out[tid()]=value;
    __syncthreads(); if(threadIdx.x==0) args.ticks[blockIdx.x]=clock64()-begin;
}

using Kernel=void(*)(Args);
struct Case {
    string name; int axis; Kernel kernel; int grid=128,block=256,iters=128,param=1,bytes=0,shared=0;
    int carve=-1,resident=0,layout=Values,flush=0,ilp=1,scale=1; string unit="lane_ops";
    bool reset=false,texture=false,stream=false,warp_op=false,skew=false;
    U chain_stride=0;
};
std::vector<Case> catalogue() {
    std::vector<Case> cases; int axis=1;
    auto add=[&](string name,Kernel kernel)->Case& { cases.push_back({name,axis,kernel}); return cases.back(); };
    auto compute=[&](string name,Kernel single,Kernel multi,int chains,bool tensor_op) {
        for(int count:{1,chains}) { auto &item=add(name+"_ilp"+std::to_string(count),count==1?single:multi);
            item.block=count==1?32:256; item.grid=count==1?128:512; item.ilp=item.scale=count; item.warp_op=tensor_op; if(tensor_op) item.unit="warp_mma";
            if(!tensor_op && name!="fp64_fma") item.iters*=16; }
    };
#define PIPE(name,op,count) compute(name,bench<Compute<op,1>>,bench<Compute<op,count>>,count,op>=HF)
    PIPE("fp32_fma",FP,8); PIPE("fp64_fma",DF,8); PIPE("int32_mad",INT,8); PIPE("dp4a_s8",DP,8); PIPE("sfu_ex2",SFU,8);
    PIPE("hmma_fp16",HF,4); PIPE("hmma_bf16",HB,4); PIPE("hmma_tf32",HT,4); PIPE("imma_s8",IS,4); PIPE("qmma_fp8",QF,4);
#define MIX(name,first,second) add("mix_" name,bench<Compute<first,1,second>>).unit="warp_instruction_pairs"; cases.back().warp_op=true; cases.back().iters*=16
    MIX("hmma_fp32",HF,FP); MIX("hmma_int32",HF,INT); MIX("hmma_sfu",HF,SFU); MIX("hmma_shared",HF,10); MIX("fp32_int32",FP,INT); MIX("fp32_sfu",FP,SFU);
    for(int warps:{1,2,4,8,16,32}) for(int op:{FP,HF}) { auto &item=add(string(op==FP?"fp32_fma":"hmma_fp16")+"_warps_"+std::to_string(warps),op==FP?bench<Compute<FP,1>>:bench<Compute<HF,1>>);
        item.block=warps*32; item.shared=64*KiB; item.resident=1; item.warp_op=op==HF; if(item.warp_op) item.unit="warp_mma"; if(op==FP) item.iters*=16; }
    axis=2;
#define CTRL(name,mode,trips) add("ctrl_" name,bench<Control<mode>>).iters=trips
    CTRL("fixed_loop",0,128); CTRL("lane_divergent_loop",1,128); CTRL("dep_loop",2,256); CTRL("indep_loop",3,256); CTRL("icache_compact",4,8); CTRL("icache_unrolled",5,8);
    for(auto &item:cases) if(item.axis==2) item.unit="lane_outer_iterations";
    axis=3;
    auto stream=[&](string name,Kernel kernel,int bytes,int passes)->Case& { auto &item=add(name,kernel); item.bytes=bytes; item.iters=passes; item.stream=true; item.unit="bytes"; item.grid=512; return item; };
    auto &tiny=stream("mem_read_32k",bench<Stream<0>>,32*KiB,64); tiny.grid=1;
    for(int mb:{4,32,48,64,72,80,96,128,256}) stream("mem_read_"+std::to_string(mb)+"m",bench<Stream<0>>,mb*MiB,2);
    for(int mb:{16,256}) { string suffix="_"+std::to_string(mb)+"m";
        if(mb==16) stream("mem_read"+suffix,bench<Stream<0>>,mb*MiB,2);
        stream("mem_write"+suffix,bench<Stream<1>>,mb*MiB,2); stream("mem_rw"+suffix,bench<Stream<2>>,mb*MiB,2);
        for(int stride:{1,2,4,8,16,32}) stream("mem_stride_"+std::to_string(stride)+suffix,bench<Stream<4>>,mb*MiB,2).param=stride;
    }
    for(int carve:{0,50,100}) { auto &item=stream("mem_carveout_"+std::to_string(carve),bench<Stream<3>>,128*96*KiB,16); item.grid=128; item.carve=carve; }
    for(int stride:{1,2,4,8,16,32}) add("mem_shared_stride_"+std::to_string(stride),bench<Space<0>>).param=stride;
    add("shared_lat",bench<Space<1>>).block=32;
    add("mem_local_spill_small",bench<Space<2,16>>); add("mem_local_spill_large",bench<Space<2,128>>);
    add("mem_const_uniform",bench<Space<3>>); add("mem_const_divergent",bench<Space<4>>);
    auto &tex=add("mem_tex_1d",bench<Space<5>>); tex.bytes=16*MiB; tex.texture=true;
    auto &sampled=add("mem_tex_1d_sampled",bench<Space<6>>); sampled.bytes=MiB; sampled.texture=true;
    for(int stages:{2,4}) { auto &item=add("mem_ldgsts_s"+std::to_string(stages),stages==2?bench<Async<2>>:bench<Async<4>>); item.shared=16*item.block*stages; item.bytes=256*MiB; }
    for(bool random:{false,true}) {
#define CHASE(count) (random?bench<Chase<count,true>>:bench<Chase<count>>)
        Kernel kernels[]={CHASE(1),CHASE(2),CHASE(4),CHASE(8)};
        for(int idx=0;idx<4;++idx) { auto &item=add(string("mem_mshr_")+(random?"random_":"contig_")+std::to_string(1<<idx),kernels[idx]); item.ilp=1<<idx; item.layout=random?Random:Contig; item.bytes=256*MiB; item.iters=2048; item.unit="u32_loads"; }
    }
    for(int kb:{4,64,2048}) { auto &item=add("mem_tlb_"+std::to_string(kb)+"k",bench<Chase<1,false,true>>); item.bytes=256*MiB; item.layout=Page; item.param=kb*KiB/4; item.iters=65536; item.grid=1; item.block=32; item.unit="u32_loads"; }
    stream("mem_l2_vec_read_16m",bench<VecStream<0>>,16*MiB,16);
    stream("mem_l2_vec_write_16m",bench<VecStream<1>>,16*MiB,16);
    stream("mem_l2_vec_rw_16m",bench<VecStream<2>>,16*MiB,16);
    auto &async=add("mem_l2_ldgsts_16m",bench<Async<4>>); async.grid=512; async.iters=512;
    async.bytes=16*MiB; async.shared=16*async.block*4; async.scale=16; async.unit="bytes";
    for(int mb:{32,48,64,72,96}) stream("mem_write_"+std::to_string(mb)+"m",bench<Stream<1>>,mb*MiB,2);
    auto &l1=add("mem_l1_lat_32k",bench<Chase<1,false,false,true>>); l1.bytes=32*KiB; l1.layout=Random;
    l1.iters=65536; l1.grid=1; l1.block=32; l1.unit="u32_loads"; l1.chain_stride=1;
    axis=4;
    add("sync_bar_aligned",bench<Sync<0>>); add("sync_bar_staggered",bench<Sync<1>>);
    add("sync_membar_block",bench<Sync<2>>).bytes=MiB; add("sync_membar_global",bench<Sync<3>>).bytes=MiB;
    auto atom=[&](string name,Kernel kernel,int targets) { auto &item=add(name,kernel); item.param=targets; item.iters=16; item.bytes=128*KiB; item.reset=true; item.unit="updates"; };
    for(int targets:{1,4,16,256}) atom("atomg_hotspot_"+std::to_string(targets),bench<Atomic<0>>,targets);
    atom("atomg_uniform",bench<Atomic<0>>,32768); atom("atomg_staggered",bench<Atomic<3>>,256);
    atom("redg_hotspot_1",bench<Atomic<1>>,1); atom("redg_uniform",bench<Atomic<1>>,32768);
    atom("atoms_hotspot_1",bench<Atomic<2>>,1); atom("atoms_hotspot_32",bench<Atomic<2>>,32);
    for(bool reduction:{false,true}) for(int targets:{1,2,4,16,64,256,32768}) for(int ctas:{1,2,6}) {
        atom(string(reduction?"redg":"atomg")+"_h"+std::to_string(targets)+"_c"+std::to_string(ctas),
             reduction?bench<Atomic<1>>:bench<Atomic<0>>,targets);
        cases.back().grid=128*ctas;
    }
    axis=5;
    auto occ=[&](string name,int grid,int resident,int shared,int order) { auto &item=add(name,bench<Occupancy>); item.grid=grid; item.block=128; item.shared=shared*KiB; item.resident=resident; item.param=order; item.skew=order!=0; item.iters=2048; };
    for(int grid:{255,256,257}) occ("wave_"+std::to_string(grid),grid,2,44,0);
    for(int cap:{1,2,4,8}) occ("occ_"+std::to_string(cap)+"cta",1024,cap,cap==1?64:cap==2?44:cap==4?22:11,0);
    occ("skew_front",512,2,44,1); occ("skew_back",512,2,44,2);
    axis=6; stream("state_l2_cold_32m",bench<Stream<0>>,32*MiB,1).flush=1; stream("state_l2_warm_32m",bench<Stream<0>>,32*MiB,1);
    auto &queue=add("canary_persistent_queue",bench<Queue>); queue.shared=64*KiB; queue.resident=1; queue.bytes=8; queue.reset=true; queue.iters=4096; queue.unit="jobs";
    return cases;
}
string metadata(const Case &item) {
    std::ostringstream out; out<<"{\"iters\":"<<item.iters<<",\"ilp\":"<<item.ilp<<",\"param\":"<<item.param<<",\"working_set_bytes\":"<<item.bytes<<",\"dynamic_shared_bytes\":"<<item.shared<<",\"requested_ctas_per_sm\":"<<item.resident<<",\"carveout_pct\":"<<item.carve<<",\"l2_flush\":"<<item.flush<<",\"work_unit\":\""<<item.unit<<"\",\"expected_class\":\""<<(item.unit=="jobs"?"unsupported":"benchmark")<<"\"}"; return out.str();
}
double mean(const std::vector<double>& values) { double sum=0; for(auto value:values) sum+=value; return sum/values.size(); }
double deviation(const std::vector<double>& values) { double avg=mean(values),sum=0; for(auto value:values) sum+=(value-avg)*(value-avg); return values.size()>1?sqrt(sum/(values.size()-1)):0; }
void run(Case item,int warm,int repeats,bool profile) {
    if(item.layout==Random || item.layout==Contig) if(item.iters%item.ilp) throw std::runtime_error("iterations must be divisible by chain count");
    Args args{}; args.iters=item.iters; args.words=item.bytes/4; args.param=item.param;
    U threads=item.grid*item.block; U *eviction=nullptr;
    CHECK(cudaMalloc(&args.out,threads*4)); CHECK(cudaMalloc(&args.ticks,item.grid*sizeof(Tick)));
    if(item.bytes) { CHECK(cudaMalloc(&args.data,item.bytes)); if(!item.reset) prepare<<<512,256>>>(args.data,args.words,item.layout,item.layout==Page?item.param:item.chain_stride?item.chain_stride:threads*item.ilp); }
    if(item.flush) { CHECK(cudaMalloc(&eviction,192*MiB)); }
    cudaArray_t array=nullptr;
    if(item.texture) { cudaResourceDesc res{}; auto format=cudaCreateChannelDesc<float4>();
        if(item.name=="mem_tex_1d_sampled") { CHECK(cudaMallocArray(&array,&format,item.bytes/16)); CHECK(cudaMemcpy2DToArray(array,0,0,args.data,item.bytes,item.bytes,1,cudaMemcpyDeviceToDevice)); res.resType=cudaResourceTypeArray; res.res.array.array=array; }
        else { res.resType=cudaResourceTypeLinear; res.res.linear={args.data,format,size_t(item.bytes)}; }
        cudaTextureDesc desc{}; desc.addressMode[0]=cudaAddressModeClamp; CHECK(cudaCreateTextureObject(&args.tex,&res,&desc,nullptr)); }
    if(item.shared>48*KiB) CHECK(cudaFuncSetAttribute(item.kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,item.shared));
    CHECK(cudaFuncSetAttribute(item.kernel,cudaFuncAttributePreferredSharedMemoryCarveout,item.carve>=0?item.carve:item.resident?100:-1));
    int active=0; CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,item.kernel,item.block,item.shared));
    if(item.resident && active!=item.resident) throw std::runtime_error(item.name+": actual residency "+std::to_string(active));
    cudaEvent_t begin,end; CHECK(cudaEventCreate(&begin)); CHECK(cudaEventCreate(&end));
    std::vector<double> ms,cycles; std::vector<Tick> ticks(item.grid); CHECK(cudaDeviceSynchronize());
    for(int sample=-warm;sample<repeats;++sample) {
        if(item.reset) CHECK(cudaMemset(args.data,0,item.bytes));
        if(eviction) prepare<<<512,256>>>(eviction,192*MiB/4,Values,1);
        if(profile && sample==0) CHECK(cudaProfilerStart());
        CHECK(cudaEventRecord(begin)); void *params[]={&args}; CHECK(cudaLaunchKernel((const void*)item.kernel,item.grid,item.block,params,item.shared,nullptr));
        CHECK(cudaEventRecord(end)); CHECK(cudaEventSynchronize(end));
        if(sample>=0) { float elapsed; CHECK(cudaEventElapsedTime(&elapsed,begin,end)); ms.push_back(elapsed);
            CHECK(cudaMemcpy(ticks.data(),args.ticks,ticks.size()*sizeof(Tick),cudaMemcpyDeviceToHost)); double total=0; for(auto tick:ticks) total+=tick; cycles.push_back(total/ticks.size()); }
    }
    if(profile) CHECK(cudaProfilerStop());
    std::vector<U> output(threads); CHECK(cudaMemcpy(output.data(),args.out,threads*4,cudaMemcpyDeviceToHost));
    Tick hash=14695981039346656037ull; auto digest=[&](U val){ hash=(hash^val)*1099511628211ull; }; for(auto val:output) digest(val);
    if(item.reset || item.name.find("mem_write_")==0 || item.name.find("mem_rw_")==0 || item.name.find("mem_l2_vec_write_")==0 || item.name.find("mem_l2_vec_rw_")==0) { U tail; CHECK(cudaMemcpy(&tail,args.data+args.words-1,4,cudaMemcpyDeviceToHost)); digest(tail); CHECK(cudaMemcpy(&tail,args.data,4,cudaMemcpyDeviceToHost)); digest(tail); }
    Tick work=Tick(threads)*item.iters*item.scale/(item.warp_op?32:1); if(item.stream) work=Tick(item.bytes)*item.iters; if(item.skew) work+=work/8*7; if(item.unit=="jobs") work=item.iters;
    std::cout<<"{\"case\":\""<<item.name<<"\",\"axis\":"<<item.axis<<",\"grid\":"<<item.grid<<",\"block\":"<<item.block<<",\"work_items\":"<<work<<",\"cycles_mean\":"<<mean(cycles)<<",\"cycles_std\":"<<deviation(cycles)<<",\"ms_mean\":"<<mean(ms)<<",\"ms_std\":"<<deviation(ms)<<",\"repeats\":"<<repeats<<",\"warmup\":"<<warm<<",\"active_ctas_per_sm\":"<<active<<",\"checksum_hex\":\""<<std::hex<<hash<<std::dec<<"\",\"metadata\":"<<metadata(item)<<"}\n";
    CHECK(cudaEventDestroy(begin)); CHECK(cudaEventDestroy(end)); if(args.tex) CHECK(cudaDestroyTextureObject(args.tex)); if(array) CHECK(cudaFreeArray(array)); CHECK(cudaFree(eviction)); CHECK(cudaFree(args.data)); CHECK(cudaFree(args.out)); CHECK(cudaFree(args.ticks));
}
int main(int argc,char **argv) try {
    auto cases=catalogue(); string name; int axis=0,warm=1,repeats=5,override_iters=0,flush=-1; bool profile=false;
    for(int idx=1;idx<argc;++idx) { string key=argv[idx]; if(key=="--list") { std::cout<<"["; bool first=true; for(auto &item:cases) { if(!first) std::cout<<","; first=false; std::cout<<"{\"case\":\""<<item.name<<"\",\"axis\":"<<item.axis<<",\"grid\":"<<item.grid<<",\"block\":"<<item.block<<",\"metadata\":"<<metadata(item)<<"}"; } std::cout<<"]\n"; return 0; }
        if(key=="--ncu-single") { profile=true; continue; } if(++idx==argc) throw std::runtime_error("missing option value"); string value=argv[idx];
        if(key=="--case") { name=value; continue; } size_t used; int number=std::stoi(value,&used); if(used!=value.size() || number<0) throw std::runtime_error("invalid number");
        if(key=="--axis" && number>=1 && number<=6) axis=number; else if(key=="--iters" && number>0) override_iters=number; else if(key=="--warmup") warm=number; else if(key=="--repeats" && number>0) repeats=number; else if(key=="--l2-flush" && number<=1) flush=number; else throw std::runtime_error("invalid option: "+key);
    }
    if((axis!=0)!=name.empty() || (profile && axis)) throw std::runtime_error("select one --case NAME or --axis N");
    bool found=false; for(auto &item:cases) if(item.name==name || item.axis==axis) { if(!found) { cudaDeviceProp prop{}; CHECK(cudaGetDeviceProperties(&prop,0)); if(prop.major!=8 || prop.minor!=9 || prop.multiProcessorCount!=128 || prop.l2CacheSize!=72*MiB) throw std::runtime_error("expected 128-SM sm_89 with 72 MiB L2");
            U values[1024]; for(U idx=0;idx<1024;++idx) values[idx]=idx+1; CHECK(cudaMemcpyToSymbol(table,values,sizeof(values))); } found=true;
        if(override_iters) item.iters=override_iters; if(flush>=0) item.flush=flush; run(item,profile?1:warm,profile?1:repeats,profile); }
    if(!found) throw std::runtime_error("unknown case"); return 0;
} catch(const std::exception &error) { std::cerr<<error.what()<<'\n'; return 1; }
