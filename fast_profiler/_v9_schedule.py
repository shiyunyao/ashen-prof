"""Ordered CTA dispatch with processor sharing inside an SM and across the chip."""

import heapq
import math


def critical_service(per_warp, warps, ctas):
    return per_warp * math.ceil(warps / 4) / ctas


def ready_queue_cycles(issue_work, raw_dep_work, warps_per_subcore):
    if raw_dep_work <= issue_work or issue_work <= 0:
        return max(issue_work, raw_dep_work)
    delay = raw_dep_work/issue_work - 1.

    def utilization(population):
        busy = 0.
        for count in range(1, population+1):
            busy = count / (count + delay*(1.-busy))
        return busy

    if warps_per_subcore < 1:
        rho = warps_per_subcore/(1.+delay)
    else:
        low = math.floor(warps_per_subcore)
        fraction = warps_per_subcore-low
        rho = (1.-fraction)*utilization(low) + fraction*utilization(low+1)
    return issue_work/max(1e-9, rho)


def cta_weights(bins, original, grid):
    """NVBit accumulates (not averages) all CTAs in floor(cta * bins / grid)."""
    if not bins or not sum(bins):
        return None
    count = len(bins)
    values = [value / max(1, ((index+1)*original+count-1)//count - (index*original+count-1)//count)
              for index, value in enumerate(bins)]
    if min(values) == max(values):
        return None
    work = values if grid == count else [values[index*count//grid] for index in range(grid)]
    avg = sum(work)/grid
    return [value/avg for value in work] if avg else None


def simulate_128sm_schedule(weights, grid, sm_count, slots, service, exposed, memory_roof=0., atomic_roof=0.):
    """service[k]: aggregate local cycles/mean CTA; roofs: chip cycles/mean CTA.

    In virtual time each SM progresses independently. Dilate the interval to
    wall time in proportion to total offered bandwidth, only until the next
    completion. All resident CTAs on one SM receive equal shares of its rate.
    """
    def dilation(rate, unhidden):
        demand = rate * memory_roof
        return max(rate * atomic_roof, 1., demand)

    if weights is None:
        waves, tail = divmod(grid, sm_count * slots)
        cycles = 0.
        if waves:
            rate = sm_count/service[slots]
            cycles = waves * slots*service[slots]*dilation(rate, rate*exposed[slots])
        low, extra = divmod(tail, sm_count)
        groups = [(size*service[size], number/service[size], exposed[size]) for size, number in
                  ((low, sm_count-extra), (low+1, extra)) if size and number]
        last = 0.
        for end in sorted({end for end, _, _ in groups}):
            rate = sum(rate for finish, rate, _ in groups if finish >= end)
            unhidden = sum(rate*part for finish, rate, part in groups if finish >= end)
            cycles += (end-last) * dilation(rate, unhidden)
            last = end
        return cycles

    active = min(sm_count, grid)
    assigned = min(grid, slots*active)
    residents = [weights[index:assigned:active] for index in range(active)]
    events = []
    rate = unhidden = 0.
    for index, queue in enumerate(residents):
        heapq.heapify(queue)
        size = len(queue)
        rate += 1/service[size]
        unhidden += exposed[size]/service[size]
        events.append((queue[0]*size*service[size], index))
    heapq.heapify(events)
    last = cycles = 0.
    while events:
        end, index = heapq.heappop(events)
        if end > last:
            cycles += (end-last)*dilation(rate, unhidden)
            last = end
        queue = residents[index]
        size = len(queue)
        progress = heapq.heappop(queue)
        if assigned < grid:
            heapq.heappush(queue, progress + weights[assigned])
            assigned += 1
        else:
            rate -= 1/service[size]
            unhidden -= exposed[size]/service[size]
            size -= 1
            if size:
                rate += 1/service[size]
                unhidden += exposed[size]/service[size]
        if size:
            heapq.heappush(events, (end+(queue[0]-progress)*size*service[size], index))
    return cycles
