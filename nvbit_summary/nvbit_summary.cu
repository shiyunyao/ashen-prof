#include <nvbit_tool.h>
#include <nvbit.h>
#include <cuda_runtime.h>
#include <utils/channel.hpp>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <unistd.h>
#include "memory_summary.h"
#include "tool_func/flush_channel.c"

namespace {
constexpr unsigned channel_size = 1u << 20, counter_capacity = 1u << 20;
struct Function { unsigned blocks=0, preds=0; std::string key; Json resources; };
struct Context {
    CUmodule module{};
    CUfunction flush{};
    ChannelDev* dev{};
    ChannelHost host;
    SummaryConfig* cfg{};
    std::atomic<bool> running{false};
    std::atomic<unsigned> received{0};
    MemorySummary memory;
    std::unordered_map<CUfunction,Function> functions;
};
std::recursive_mutex mutex;
std::unordered_map<CUcontext,Context*> contexts;
Json& document = *new Json(Json::object({{"schema_version","v1"},{"functions",Json::object()},{"kernels",Json::array()}}));
unsigned max_packets=262144, mem_sample_stride=1;
bool from_start=false;
std::atomic<bool> active{false};
thread_local bool internal=false, capturing=false;
const char* output=nullptr;

void* receive(void* raw) {
    auto& state=*static_cast<Context*>(raw);
    std::vector<char> buffer(channel_size);
    while (state.running.load()) {
        auto bytes=state.host.recv(buffer.data(),channel_size);
        if (!bytes) { std::this_thread::yield(); continue; }
        for (unsigned at=0;at<bytes;at+=sizeof(MemPacket)) {
            MemPacket packet;
            memcpy(&packet,buffer.data()+at,sizeof(packet));
            state.memory.add(packet);
        }
        state.received.fetch_add(bytes/sizeof(MemPacket),std::memory_order_release);
    }
    return nullptr;
}

uint32_t classify(Instr* instr) {
    using Space=InstrType::MemorySpace;
    std::string opcode=instr->getOpcode();
    auto starts=[&](const char* prefix){return opcode.rfind(prefix,0)==0;};
    unsigned space=0;
    if (starts("LDGSTS")) return FLAG_LDGSTS | FLAG_GLOBAL;
    if (starts("LDL") || starts("STL")) space=FLAG_LOCAL;
    else if (starts("LDS") || starts("STS") || starts("ATOMS")) space=FLAG_SHARED;
    else if (starts("LDC")) space=FLAG_CONST;
    else if (starts("LDG") || starts("STG") || starts("ATOMG") || starts("RED")) space=FLAG_GLOBAL;
    else switch (instr->getMemorySpace()) {
        case Space::GLOBAL_TO_SHARED: return FLAG_LDGSTS | FLAG_GLOBAL;
        case Space::CONSTANT: space=FLAG_CONST; break;
        case Space::SHARED: space=FLAG_SHARED; break;
        case Space::LOCAL: space=FLAG_LOCAL; break;
        case Space::GLOBAL: case Space::GENERIC: space=FLAG_GLOBAL; break;
        default: return 0;
    }
    if (starts("ATOM")) space |= FLAG_ATOMIC | FLAG_WRITE;
    if (starts("RED")) space |= FLAG_RED | FLAG_WRITE;
    return space | (instr->isStore() || starts("ST") ? FLAG_WRITE : 0);
}

Function& instrument(CUcontext ctx, CUfunction func, Context& state) {
    auto inserted=state.functions.try_emplace(func);
    auto& info=inserted.first->second;
    if (!inserted.second) return info;
    auto cfg=(uint64_t)state.cfg;
    Json sizes=Json::array(), pcs=Json::array(), sass=Json::array();
    for (auto* bb : nvbit_get_CFG(ctx,func).bbs) {
        if (bb->instrs.empty()) continue;
        auto* first=bb->instrs.front();
        pcs.push_back(first->getOffset()); sizes.push_back(bb->instrs.size());
        nvbit_insert_call(first,"count_bb",IPOINT_BEFORE);
        nvbit_add_call_arg_const_val32(first,info.blocks++);
        nvbit_add_call_arg_const_val32(first,bb->instrs.size());
        nvbit_add_call_arg_const_val64(first,cfg);
    }
    for (auto* instr : nvbit_get_instrs(ctx,func)) {
        char prefix[24]; snprintf(prefix,sizeof(prefix),"/*%04x*/ ",instr->getOffset());
        sass.push_back(std::string(prefix)+instr->getSass());
        if (instr->hasPred()) {
            nvbit_insert_call(instr,"count_pred",IPOINT_BEFORE);
            nvbit_add_call_arg_guard_pred_val(instr);
            nvbit_add_call_arg_const_val32(instr,info.preds++);
            nvbit_add_call_arg_const_val64(instr,cfg);
        }
        auto flags=classify(instr);
        if (!flags) continue;
        unsigned mref=0;
        for (int index=0;index<instr->getNumOperands();++index) {
            auto* op=instr->getOperand(index);
            bool cbank=op->type==InstrType::OperandType::CBANK && (flags & FLAG_CONST);
            if (!cbank && op->type!=InstrType::OperandType::MREF) continue;
            if ((flags & FLAG_LDGSTS) && mref==0) { ++mref; continue; }
            nvbit_insert_call(instr,"sample_mem_op",IPOINT_BEFORE);
            nvbit_add_call_arg_guard_pred_val(instr);
            if (cbank) {
                nvbit_add_call_arg_const_val64(instr,(uint64_t(op->u.cbank.id)<<32)+(op->u.cbank.has_imm_offset ? op->u.cbank.imm_offset : 0));
                if (op->u.cbank.has_reg_offset) nvbit_add_call_arg_reg_val(instr,op->u.cbank.reg_offset);
                else nvbit_add_call_arg_const_val32(instr,0);
            } else {
                nvbit_add_call_arg_mref_addr64(instr,mref++);
                nvbit_add_call_arg_const_val32(instr,0);
            }
            nvbit_add_call_arg_const_val32(instr,instr->getIdx());
            nvbit_add_call_arg_const_val32(instr,(unsigned)instr->getMemorySpace());
            nvbit_add_call_arg_const_val32(instr,flags);
            nvbit_add_call_arg_const_val32(instr,std::max(1,instr->getSize()));
            nvbit_add_call_arg_const_val64(instr,cfg);
            nvbit_add_call_arg_const_val64(instr,(uint64_t)state.dev);
        }
    }
    if (info.blocks>counter_capacity || info.preds>counter_capacity) {
        fprintf(stderr, "nvbit_summary: counter_capacity exceeded (%u, %u)\n", info.blocks, info.preds);
        abort();
    }
    func_config_t fcfg{};
    nvbit_get_func_config(ctx, func, &fcfg);
    int num_regs = (int)fcfg.num_registers;
    int static_shared = (int)fcfg.shmem_static_nbytes;
    int stack_bytes = 0, local_bytes = 0, const_bytes = 0, max_threads = 1024;
    auto try_attr = [&](CUfunction_attribute a, int& out) {
        int v = 0;
        if (cuFuncGetAttribute(&v, a, func) == CUDA_SUCCESS) out = v;
    };
    try_attr(CU_FUNC_ATTRIBUTE_NUM_REGS, num_regs);
    try_attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, static_shared);
    try_attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, local_bytes);
    try_attr(CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, const_bytes);
    try_attr(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, max_threads);
    char cubin_path[128];
    snprintf(cubin_path, sizeof(cubin_path), "/tmp/nvbit_s1_%d_%zu.cubin", (int)getpid(), document["functions"].size());
    if (nvbit_dump_cubin(ctx, func, cubin_path)) {
        std::string cmd = std::string("/usr/local/cuda/bin/cuobjdump -res-usage ") + cubin_path + " 2>/dev/null";
        if (FILE* pipe = popen(cmd.c_str(), "r")) {
            std::string mangled = nvbit_get_func_name(ctx, func, true);
            std::string line_buf;
            char buf[512];
            bool matched = false;
            while (fgets(buf, sizeof(buf), pipe)) {
                std::string s(buf);
                if (s.find("Function ") != std::string::npos) {
                    matched = (s.find(mangled) != std::string::npos);
                } else if (matched && s.find("REG:") != std::string::npos) {
                    auto parse_tag = [&](const char* tag, int& target) {
                        auto pos = s.find(tag);
                        if (pos != std::string::npos) target = atoi(s.c_str() + pos + strlen(tag));
                    };
                    parse_tag("REG:", num_regs);
                    parse_tag("STACK:", stack_bytes);
                    parse_tag("SHARED:", static_shared);
                    parse_tag("LOCAL:", local_bytes);
                    break;
                }
            }
            pclose(pipe);
        }
        unlink(cubin_path);
    }
    if (local_bytes == 0 && stack_bytes > 0) local_bytes = stack_bytes;
    info.resources = Json::object({
        {"num_regs", num_regs},
        {"static_shared_bytes", static_shared},
        {"stack_frame_bytes", stack_bytes},
        {"local_size_bytes", local_bytes},
        {"const_size_bytes", const_bytes},
        {"max_threads_per_block", max_threads},
    });
    info.key=std::to_string(document["functions"].size());
    document["functions"][info.key]=Json::object({{"sass",std::move(sass)},{"bb_sizes",std::move(sizes)},
        {"bb_start_pcs",std::move(pcs)},{"resources",info.resources}});
    return info;
}

template<class Element> void allocate(Element*& ptr,size_t count) {
    CUDA_SAFECALL(cudaMallocManaged(&ptr,sizeof(Element)*count));
}
void reset(Context& state, const Function& info, unsigned grid) {
    auto& cfg=*state.cfg;
    cfg.grid_ctas=grid; cfg.tail_stride=grid<=64 ? 1 : 1+(grid-33)/32;
    cfg.max_mem_packets=max_packets;
    auto slots=grid<=64 ? grid : 33+(grid-33)/cfg.tail_stride;
    cfg.per_cta_space_cap=std::max(128u,max_packets/std::max(1u,slots));
    cfg.mem_sample_stride=mem_sample_stride;
    for (auto& counts : cfg.cta_space_ops) std::fill(std::begin(counts),std::end(counts),0);
    std::fill_n(cfg.bb_warp_exec,info.blocks,0); std::fill_n(cfg.bb_active_lanes,info.blocks,0);
    std::fill_n(cfg.pred_on_warps,info.preds,0); std::fill_n(cfg.pred_on_lanes,info.preds,0);
    std::fill_n(cfg.cta_work_insts,512,0); std::fill_n(cfg.warp_work_in_cta,32,0);
    std::fill_n(cfg.cta_total_mem_ops,64,0); std::fill_n(cfg.sampled_progress,64,0);
    *cfg.mem_pkt_count=0;
    state.memory=MemorySummary{}; state.received.store(0);
}
}

void nvbit_at_init() {
    setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);
    output=getenv("V9_SUMMARY_OUT");
    if (auto* value=getenv("V9_PROFILE_FROM_START")) from_start=atoi(value)!=0;
    if (auto* value=getenv("V9_MAX_MEM_PACKETS")) max_packets=strtoul(value,nullptr,10);
    if (auto* value=getenv("V9_MEM_SAMPLE_STRIDE"))
        mem_sample_stride=std::min<long long>(UINT32_MAX,std::max(1ll,strtoll(value,nullptr,10)));
}
void nvbit_at_ctx_init(CUcontext ctx) {
    std::lock_guard<std::recursive_mutex> guard(mutex);
    contexts[ctx]=new Context;
}
void nvbit_tool_init(CUcontext ctx) {
    std::lock_guard<std::recursive_mutex> guard(mutex);
    auto& state=*contexts.at(ctx);
    nvbit_load_tool_module(ctx,(const void*)flush_channel_bin,&state.module);
    nvbit_find_function_by_name(ctx,state.module,"flush_channel",&state.flush);
    allocate(state.dev,1); allocate(state.cfg,1);
    auto& cfg=*state.cfg;
    allocate(cfg.bb_warp_exec,counter_capacity); allocate(cfg.bb_active_lanes,counter_capacity);
    allocate(cfg.pred_on_warps,counter_capacity); allocate(cfg.pred_on_lanes,counter_capacity);
    allocate(cfg.cta_work_insts,512); allocate(cfg.warp_work_in_cta,32);
    allocate(cfg.mem_pkt_count,1);
    state.running=true;
    state.host.init(contexts.size()-1,channel_size,state.dev,receive,&state);
    nvbit_set_tool_thread(state.host.get_thread_id());
}
void nvbit_at_cuda_event(CUcontext ctx,int is_exit,nvbit_api_cuda_t cbid,const char*,void* params,CUresult* status) {
    if (internal) return;
    if (cbid==API_CUDA_cuProfilerStart || cbid==API_CUDA_cuProfilerStop) {
        if (is_exit) active=cbid==API_CUDA_cuProfilerStart;
        return;
    }
    bool extended=cbid==API_CUDA_cuLaunchKernelEx || cbid==API_CUDA_cuLaunchKernelEx_ptsz;
    if (!extended && cbid!=API_CUDA_cuLaunchKernel && cbid!=API_CUDA_cuLaunchKernel_ptsz &&
        cbid!=API_CUDA_cuLaunchCooperativeKernel && cbid!=API_CUDA_cuLaunchCooperativeKernel_ptsz) return;
    if (is_exit ? !capturing : (!from_start && !active)) return;
    internal=true;
    CUfunction func; unsigned gx,gy,gz,bx,by,bz,shared;
    if (extended) {
        auto* launch=(cuLaunchKernelEx_params*)params; func=launch->f; auto* config=launch->config;
        gx=config->gridDimX; gy=config->gridDimY; gz=config->gridDimZ;
        bx=config->blockDimX; by=config->blockDimY; bz=config->blockDimZ; shared=config->sharedMemBytes;
    } else {
        auto* launch=(cuLaunchKernel_params*)params; func=launch->f;
        gx=launch->gridDimX; gy=launch->gridDimY; gz=launch->gridDimZ;
        bx=launch->blockDimX; by=launch->blockDimY; bz=launch->blockDimZ; shared=launch->sharedMemBytes;
    }
    if (!is_exit) mutex.lock();
    auto& state=*contexts.at(ctx);
    if (!is_exit) {
        CUDA_SAFECALL(cudaDeviceSynchronize());
        reset(state,instrument(ctx,func,state),gx*gy*gz);
        nvbit_enable_instrumented(ctx,func,true);
        capturing=true;
    } else {
        if (!status || *status==CUDA_SUCCESS) {
            CUDA_SAFECALL(cudaDeviceSynchronize());
            void* args[]={&state.dev};
            nvbit_launch_kernel(ctx,state.flush,1,1,1,1,1,1,0,nullptr,args,nullptr);
            CUDA_SAFECALL(cudaDeviceSynchronize());
            auto& cfg=*state.cfg;
            while (state.received.load(std::memory_order_acquire)!=*cfg.mem_pkt_count) std::this_thread::yield();
            auto& info=state.functions.at(func);
            auto values=[](uint64_t* start,unsigned size){return std::vector<uint64_t>(start,start+size);};
            Json dynamic = Json::object({
                {"bb_warp_exec",values(cfg.bb_warp_exec,info.blocks)},{"bb_active_lanes",values(cfg.bb_active_lanes,info.blocks)},
                {"pred_on_warps",values(cfg.pred_on_warps,info.preds)},{"pred_on_lanes",values(cfg.pred_on_lanes,info.preds)},
                {"cta_work_insts",values(cfg.cta_work_insts,std::min(512u,cfg.grid_ctas))},
                {"warp_work_in_cta",values(cfg.warp_work_in_cta,(bx*by*bz+31)/32)},
                {"mem_packets",*cfg.mem_pkt_count},{"memory_summary",state.memory.finish(cfg)}});
            document["kernels"].push_back(Json::object({
                {"func_id",info.key},{"name",nvbit_get_func_name(ctx,func)},
                {"launch",Json::object({{"grid_dim",Json::array({gx,gy,gz})},{"block_dim",Json::array({bx,by,bz})},{"dynamic_shared_bytes",shared}})},
                {"resources",info.resources},{"dynamic",std::move(dynamic)}}));
        }
        nvbit_enable_instrumented(ctx,func,false);
        capturing=false; mutex.unlock();
    }
    internal=false;
}
void nvbit_at_ctx_term(CUcontext ctx) {
    std::lock_guard<std::recursive_mutex> guard(mutex);
    auto* state=contexts.at(ctx);
    state->running=false; state->host.destroy(false);
    delete state; contexts.erase(ctx);
}
void nvbit_at_term() {
    if (output) std::ofstream(output)<<document.dump()<<'\n';
}
