"""AD102 static instruction model. Pipe names are modeling classes, not timings."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache


FIELDS = dict(REG='registers', SHARED='static_shared_bytes', STACK='stack_frame_bytes',
              LOCAL='local_mem_bytes', SAMPLER='sampler', SURFACE='surface', TEXTURE='texture')


def parse_resource_usage(text):
    """Return per-function resources; Common module allocations are not per CTA."""
    kernels = {}
    record = None
    for line in text.splitlines():
        line = line.strip()
        if match := re.fullmatch(r'Function\s+(.+):', line):
            record = dict.fromkeys(FIELDS.values(), 0)
            record.update(constant_bytes_by_bank={}, constant_bytes_total=0)
            kernels[match[1]] = record
        elif line.endswith(':') or line.startswith('arch ='):
            record = None
        elif record is not None:
            for name, bank, value in re.findall(r'(\w+)(?:\[(\d+)\])?:\s*(\d+)', line):
                if name == 'CONSTANT':
                    banks = record['constant_bytes_by_bank']
                    banks[int(bank or 0)] = int(value)
                    record['constant_bytes_total'] = sum(banks.values())
                elif name in FIELDS:
                    record[FIELDS[name]] = int(value)
    return kernels


def effective_resources(parsed, dynamic_shared_bytes=0, carveout_shared_bytes=None, *, threads_per_block=None):
    """CTA residency for a legal launch, given the *effective* shared carveout.

    Supply threads_per_block explicitly or in parsed (not in cuobjdump output).
    Assumes opt-in dynamic shared memory where required. Mirrors cuda_occupancy.h.
    """
    threads = parsed.get('threads_per_block') if threads_per_block is None else threads_per_block
    if threads is None or not 1 <= threads <= 1024:
        raise ValueError('threads_per_block must be supplied and in 1..1024')
    carveout = 102400 if carveout_shared_bytes is None else carveout_shared_bytes
    if carveout not in (0, 8192, 16384, 32768, 65536, 102400):
        raise ValueError('expected an effective AD102 carveout in bytes')
    regs, static = parsed['registers'], parsed['static_shared_bytes']
    if min(regs, static, dynamic_shared_bytes) < 0:
        raise ValueError('negative resource usage')
    warps = (threads + 31) // 32
    per_warp = (regs * 32 + 255) // 256 * 256
    shared = (static + dynamic_shared_bytes + 1024 + 127) // 128 * 128
    reg_limit = (16384 // per_warp * 4 // warps) if per_warp else 24
    if regs > 255 or per_warp * ((warps + 3) // 4 * 4) > 65536:
        reg_limit = 0
    limits = dict(registers=reg_limit, shared=carveout // shared, warps=48 // warps, blocks=24)
    blocks = min(limits.values())
    return dict(limits=limits, active_blocks_per_sm=blocks, active_warps_per_sm=blocks * warps,
                occupancy=blocks * warps / 48, allocated_registers_per_block=warps * per_warp,
                allocated_shared_bytes_per_block=shared)


GROUPS = {
    'fp32': 'FADD FADD32I FCHK FFMA FFMA32I FMNMX FMUL FMUL32I FSEL FSET FSETP FSWZADD HADD2 HADD2_32I HFMA2 HFMA2_32I HMNMX2 HMUL2 HMUL2_32I HSET2 HSETP2',
    'fp64': 'DFMA DADD DMUL DSETP', 'dp4a': 'IDP IDP4A',
    'sfu': 'MUFU F2F F2FP F2I F2IP I2F I2FP I2I I2IP FRND',
    'tensor_fp16': 'HMMA', 'tensor_int8': 'IMMA', 'tensor_fp8': 'QMMA', 'tensor_other': 'BMMA DMMA',
    'int32': 'BMSK BREV FLO IABS IADD IADD3 IADD32I IMAD IMNMX IMUL IMUL32I ISCADD ISCADD32I ISETP LEA LOP LOP3 LOP32I POPC SHF SHL SHR VABSDIFF VABSDIFF4 MOV MOV32I MOVM PRMT SEL SGXT SHFL PLOP3 PSETP P2R R2P MATCH QSPC VOTE',
    'uniform': 'R2UR REDUX S2UR UBMSK UBREV UCLEA UF2FP UFLO UIADD3 UIMAD UISETP ULEA ULOP ULOP3 ULOP32I UMOV UP2UR UPLOP3 UPOPC UPRMT UPSETP UR2UP USEL USGXT USHF USHL USHR VOTEU',
    'lsu_global': 'LD LDG ST STG CCTL', 'lsu_local': 'LDL STL CCTLL',
    'lsu_shared': 'LDS LDSM STS', 'lsu_const': 'LDC ULDC', 'lsu_ldgsts': 'LDGSTS',
    'lsu_tex': 'TEX TLD TLD4 TMML TXD TXQ SULD SUST CCTLT',
    'atomic_global': 'ATOM ATOMG SUATOM', 'atomic_shared': 'ATOMS',
    'red_global': 'RED REDG SURED', 'red_shared': 'REDS',
    'sync_bar': 'BAR WARPSYNC', 'sync_membar': 'MEMBAR ERRBAR FENCE',
    'sync_depbar': 'DEPBAR LDGDEPBAR',
    'control': 'BMOV BPT BRA BREAK BRX BRXU BSSY BSYNC CALL EXIT JMP JMX JMXU KILL NANOSLEEP RET RPCMOV RTT YIELD',
    'nop_misc': 'B2R CS2R GETLMEMBASE LEPC NOP PMTRIG R2B S2R SETCTAID SETLMEMBASE',
}
PIPES = {base: pipe for pipe, names in GROUPS.items() for base in names.split()}
SPACES = dict(lsu_global='global', atomic_global='global', red_global='global',
              lsu_shared='shared', atomic_shared='shared', red_shared='shared', lsu_local='local',
              lsu_const='constant', lsu_tex='texture', lsu_ldgsts='ldgsts')
WIDTHS = {f'{prefix}{bits}': bits // 8 for bits in (8, 16, 32, 64, 128) for prefix in ('', 'S', 'U', 'F')}
LINE = re.compile(r'^\s*(?:/\*([0-9a-fA-F]+)\*/\s*)?(?:(@!?U?P(?:\d+|T))\s+)?([A-Z][\w.]*)\b\s*([^;/]*)(?:;|$)')
LABEL = re.compile(r'^\s*(\.L_\w+):\s*$')


@dataclass(frozen=True)
class InstructionSpec:
    opcode: str
    unit: str
    memory_space: str
    has_return_value: bool
    is_sync: bool
    is_control: bool
    is_strong_memory: bool
    precision: str
    bytes_per_lane: int
    supported: bool
    pc: int | None = None
    predicate: str | None = None
    operands: str = ''

    @property
    def pipe(self):
        return self.unit

    @property
    def is_predicated(self):
        return self.predicate is not None

    @property
    def base(self):
        return self.opcode.partition('.')[0]


@lru_cache(maxsize=4096)
def tensor_shape_rate_scale(opcode):
    """Warp instruction rate relative to the calibrated shape of the same precision."""
    base, *mods = opcode.upper().split('.')
    if base == 'HMMA':
        volumes = {'16816': 16*8*16, '1688': 16*8*8, '1684': 16*8*4, '884': 8*8*4}
        reference = 16*8*(8 if 'TF32' in mods else 16)
        for shape, accumulator in zip(mods, mods[1:] + ['']):
            if shape in volumes:
                return reference / volumes[shape] * (2 if accumulator == 'F16' else 1)
    if base == 'IMMA' and '16816' in mods and not {'S4', 'U4'}.intersection(mods):
        return 2.0
    return 1.0


@lru_cache(maxsize=4096)
def classify_opcode(opcode):
    opcode = opcode.upper()
    base, *mods = opcode.split('.')
    unit = PIPES.get(base, 'unknown')
    if base == 'HMMA':
        unit = 'tensor_' + next((mod.lower() for mod in mods if mod in ('TF32', 'BF16')), 'fp16')
    if base == 'IMMA' and any(mod in ('S4', 'U4') for mod in mods):
        unit = 'tensor_other'
    if unit == 'sfu' and 'F64' in mods:
        unit = 'fp64'
    space = SPACES.get(unit, 'none')
    if unit.startswith('tensor_'):
        precision = unit[7:] if unit != 'tensor_other' else ('fp64' if base == 'DMMA' else 'none')
    elif unit == 'fp64':
        precision = 'fp64'
    else:
        types = dict(F32='fp32', F16='fp16', F64='fp64', BF16='bf16', TF32='tf32', S8='int8', U8='int8', S32='int32', U32='int32')
        default = 'fp16' if base.startswith('H') else dict(fp32='fp32', sfu='fp32', int32='int32', dp4a='int8').get(unit, 'none')
        precision = next((types[mod] for mod in mods if mod in types), default)
    result = not (unit.startswith(('red_', 'sync_')) or base.startswith(('ST', 'CCTL')) or
                  base in ('SUST', 'LDGSTS', 'NOP', 'SETCTAID', 'SETLMEMBASE', 'PMTRIG') or unit == 'control')
    return InstructionSpec(opcode, unit, space, result and base in PIPES,
                           unit.startswith('sync_') or base == 'BSYNC', unit == 'control',
                           bool(set(mods) & {'STRONG', 'VOLATILE', 'MMIO'}) or
                           unit.startswith(('atomic_', 'red_')) or base in ('FENCE', 'MEMBAR'),
                           precision, next((WIDTHS[mod] for mod in mods if mod in WIDTHS), 4) if space != 'none' else 0,
                           base in PIPES)


def classify_instruction(line):
    """Parse a single instruction; return None for dump metadata/encoding words."""
    match = LINE.match(line)
    if not match or (match[1] is None and ':' in match[4]):
        return None
    return replace(classify_opcode(match[3]), pc=int(match[1], 16) if match[1] else None,
                   predicate=match[2], operands=match[4].strip())


def _lines(section):
    return section.splitlines() if isinstance(section, str) else section


def analyze_sass_section(section):
    counts, unknown = Counter(), Counter()
    for line in _lines(section):
        if spec := classify_instruction(line):
            counts[spec.unit] += 1
            if not spec.supported:
                unknown[spec.opcode] += 1
    total = sum(counts.values())
    coverage = 1 - sum(unknown.values()) / total if total else 0.0
    return dict(instruction_count=total, unit_counts=dict(counts), unsupported_opcodes=dict(unknown),
                coverage_ratio=coverage, confidence_penalty=1 - coverage)


BRANCH = {'BRA', 'JMP', 'BRX', 'BRXU', 'JMX', 'JMXU', 'BREAK'}
EXIT = {'EXIT', 'RET', 'RTT', 'KILL', 'BPT'}
REGISTER = re.compile(r'\b(UR|UP|R|P)(\d+)\b')


def _registers(text):
    return {kind + index for kind, index in REGISTER.findall(text)
            if int(index) < {'R': 256, 'UR': 64, 'UP': 7, 'P': 7}[kind]}


def _deps(block):
    """Explicit register dependencies; predicated writes retain reaching alternatives."""
    writers = defaultdict(set)
    edges = []
    for spec in block:
        args = spec.operands.split(',')
        destinations = int(spec.has_return_value)
        if spec.base.endswith('SETP') or spec.base == 'SHFL':
            destinations = 2
        elif spec.unit.startswith('atomic_') and len(args) > 1:
            destinations = 2 if re.fullmatch(r'\s*U?P[0-6T]\s*', args[0]) else 1
        elif spec.base in ('IADD3', 'UIADD3', 'IMAD', 'UIMAD', 'LEA', 'ULEA'):
            while destinations < len(args) and re.fullmatch(r'\s*U?P[0-6T]\s*', args[destinations]):
                destinations += 1
        defs = _registers(','.join(args[:destinations]))
        uses = _registers(','.join(args[destinations:]) + ' ' + (spec.predicate or ''))
        for reg in sorted(uses):
            edges.extend((writer, spec.pc, reg) for writer in sorted(writers[reg]))
        for reg in defs:
            if not spec.is_predicated:
                writers[reg].clear()
            writers[reg].add(spec.pc)
    return edges


def _target(spec, labels=None):
    if spec.base in ('BRA', 'JMP', 'CALL'):
        operand = spec.operands.split(',')[-1].strip()
        if re.fullmatch(r'0x[0-9a-fA-F]+', operand):
            return int(operand, 16)
        return (labels or {}).get(operand, operand)


def _natural_loops(blocks, edges):
    if not blocks:
        return []
    succ, pred = defaultdict(set), defaultdict(set)
    for source, target, kind in edges:
        if target in blocks and kind != 'call':
            succ[source].add(target)
            pred[target].add(source)
    entry = next(iter(blocks))
    reached, pending = set(), [entry]
    while pending:
        node = pending.pop()
        if node not in reached:
            reached.add(node)
            pending.extend(succ[node] - reached)
    bits = {node: 1 << index for index, node in enumerate(sorted(reached))}
    full = (1 << len(bits)) - 1
    dom = dict.fromkeys(reached, full)
    dom[entry] = bits[entry]
    changed = True
    while changed:
        changed = False
        for node in bits:
            if node == entry:
                continue
            common = full
            for parent in pred[node] & reached:
                common &= dom[parent]
            updated = common | bits[node]
            if updated != dom[node]:
                changed = True
                dom[node] = updated
    loops = []
    for tail, head, kind in edges:
        if tail not in reached or head not in reached or kind == 'call' or not dom[tail] & bits[head]:
            continue
        members, pending = {head}, [tail]
        while pending:
            node = pending.pop()
            if node not in members:
                members.add(node)
                pending.extend((pred[node] & reached) - members)
        body = [spec for node in members for spec in blocks[node]]
        def polling(spec):
            return (spec.unit in ('atomic_global', 'red_global') or
                    (spec.base in ('LD', 'LDG') and spec.is_strong_memory))
        bookkeeping = {'BRA', 'JMP', 'BSSY', 'BSYNC', 'YIELD', 'NANOSLEEP', 'NOP', 'ISETP', 'UISETP',
                       'PLOP3', 'LOP3', 'IADD3', 'UIADD3', 'MOV', 'UMOV', 'R2UR', 'S2R', 'CS2R', 'CCTL',
                       'IMAD', 'LEA', 'ULDC', 'SEL', 'SHFL', 'VOTE'}
        latch = blocks[tail][-1]
        conditional = latch.base in ('BRA', 'JMP') and latch.is_predicated
        conditional_exit_backedge = any(source in members and target == head and edge_kind == 'branch'
                                        for source, target, edge_kind in edges) and any(
                                            spec.base in ('BRA', 'JMP') and spec.is_predicated and
                                            _target(spec) not in members for spec in body)
        memory_poll = False
        if any(map(polling, body)):
            dependent = {spec.pc for spec in body if polling(spec) and spec.unit != 'red_global'}
            for writer, reader, _ in _deps(sorted(body, key=lambda spec: spec.pc)):
                if writer in dependent:
                    dependent.add(reader)
            memory_poll = conditional and latch.pc in dependent or any(
                blocks[source][-1].pc in dependent and blocks[source][-1].is_predicated
                for source, target, _ in edges if source in members and target not in members)
        spin = head <= tail and kind == 'branch' and memory_poll and all(
            polling(spec) or spec.base in bookkeeping or spec.is_sync for spec in body)
        ticket_handoff = (any(spec.base in ('ATOM', 'ATOMG') and 'ADD' in spec.opcode.split('.') for spec in body)
                          and {'STS', 'LDS', 'BAR'} <= {spec.base for spec in body})
        persistent = head <= tail and ticket_handoff and (conditional or conditional_exit_backedge)
        loop = dict(header=head, latch=tail, blocks=sorted(members), is_spin_wait=spin)
        loop['is_persistent_queue'] = persistent
        loops.append(loop)
    return loops


def build_cfg_and_deps(section):
    """Analyze one function. PCs identify blocks/instructions; None is an external edge."""
    code, labels, pending_labels = [], {}, []
    for line in _lines(section):
        if label := LABEL.fullmatch(line):
            pending_labels.append(label[1])
            continue
        if spec := classify_instruction(line):
            spec = spec if spec.pc is not None else replace(spec, pc=len(code) * 16)
            for name in pending_labels:
                labels[name] = spec.pc
            pending_labels.clear()
            code.append(spec)
    pcs = {spec.pc for spec in code}
    if len(pcs) != len(code):
        raise ValueError('expected a single function with unique PCs')
    starts = {code[0].pc} if code else set()
    for index, spec in enumerate(code):
        if spec.base in BRANCH | EXIT | {'CALL'}:
            if index + 1 < len(code):
                starts.add(code[index + 1].pc)
            if (target := _target(spec, labels)) in pcs:
                starts.add(target)
    blocks = {}
    for spec in code:
        if spec.pc in starts:
            block = blocks[spec.pc] = []
        block.append(spec)
    edges, raw = [], []
    bb_load_mlp = {}
    order = list(blocks)
    for index, start in enumerate(order):
        block = blocks[start]
        parents = defaultdict(list)
        for writer, reader, register in _deps(block):
            raw.append((writer, reader, register))
            parents[reader].append(writer)
        depths = {}
        loads = 0
        for spec in block:
            load = spec.unit in ('lsu_global', 'lsu_local', 'lsu_tex') and spec.has_return_value
            loads += load
            depths[spec.pc] = load + max((depths[parent] for parent in parents[spec.pc]), default=0)
        bb_load_mlp[start] = max(1., loads / max(1, max(depths.values())))
        last = block[-1]
        kind = 'branch' if last.base in BRANCH else 'call' if last.base == 'CALL' else 'exit' if last.base in EXIT else None
        if kind:
            edges.append((start, _target(last, labels), kind))
        if index + 1 < len(order) and (not kind or kind == 'call' or last.is_predicated):
            edges.append((start, order[index + 1], 'fallthrough'))
    loops = _natural_loops(blocks, edges)
    spin_loops = [{key: value for key, value in loop.items() if key != 'is_persistent_queue'}
                  for loop in loops if loop['is_spin_wait']]
    persistent_queue_loops = [loop for loop in loops if loop['is_persistent_queue']]
    return dict(blocks={start: [spec.pc for spec in block] for start, block in blocks.items()},
                edges=edges, raw_dependencies=raw, loops=loops, spin_loops=spin_loops,
                persistent_queue_loops=persistent_queue_loops, bb_load_mlp=bb_load_mlp,
                timing_sensitive_loops=list({(loop['header'], loop['latch']): loop
                                             for loop in spin_loops + persistent_queue_loops}.values()))
