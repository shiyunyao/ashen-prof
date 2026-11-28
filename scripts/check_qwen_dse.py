"""Check independent memory roofs and warm-cache Qwen predictions offline."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fast_profiler'))
import vaai_dse as dse
import vprof


def main():
    hardware = json.loads((dse.ROOT / 'results/hw_params_4090_v7.json').read_text())
    dse.PROFILES = dse.load_profiles(hardware)
    aggregate = dse.PROFILES['qwen14b_decode_seq4096']
    absolute = {'theoretical_memory_bandwidth_gb_per_s': 2016}
    relative = {'dram_bw_scale': 2}
    mixed = {**absolute, 'l2_bw_scale': 0.5}
    totals = []
    for overrides in ({}, absolute, mixed, relative, mixed, absolute):
        candidate = dse.with_overrides(hardware, overrides)
        expected = 0.0
        for workload, variant, spec, section, resources in dse.PROFILES.values():
            if workload.startswith('qwen14b_'):
                row = vprof.model(workload, variant, candidate, spec, section, resources)
                expected += row['predicted_cycles'] * (1 if workload == 'qwen14b_lm_head' else 48)
        assert dse.evaluate(aggregate, candidate)['predicted_cycles'] == expected, overrides
        totals.append(expected)
    assert totals[1] == totals[3] < totals[0]
    workload, variant, spec, section, resources = dse.PROFILES['qwen14b_qkv_proj']
    def roofs(overrides):
        row = vprof.model(workload, variant, dse.with_overrides(hardware, overrides), spec, section, resources)
        return row['l2_throughput_cycles'], row['dram_throughput_cycles']
    assert roofs(absolute) == roofs(relative)
    assert roofs({})[0] == roofs(absolute)[0] < roofs(mixed)[0]
    assert roofs(mixed)[1] == roofs(absolute)[1] > roofs({**absolute, **relative})[1]


if __name__ == '__main__':
    main()
