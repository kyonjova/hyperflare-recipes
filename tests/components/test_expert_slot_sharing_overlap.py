# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the tiled TrellisMX kernels with shared slots on the host, with a simulated copy worker."""

from pathlib import Path
import shutil
import subprocess

import pytest

PREAMBLE = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <thread>
#include <vector>
#define __CUDACC__
using std::max;
using std::min;
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__
#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
constexpr int THREADS = 32;         // stands in for the block's 256 threads
constexpr int SMEM_CAP = 1024;
constexpr uint32_t PRIO_DEMAND = 0;
struct Id { int x; };
thread_local Id threadIdx, blockIdx;
constexpr struct { int x; } blockDim{THREADS};
std::barrier<> block(THREADS);
void __syncthreads() { block.arrive_and_wait(); }
void __syncwarp() { block.arrive_and_wait(); }
int __shfl_down_sync(uint32_t, int value, int distance) {
    static int lanes[THREADS];
    lanes[threadIdx.x] = value;
    block.arrive_and_wait();
    const int taken = threadIdx.x + distance < THREADS ? lanes[threadIdx.x + distance] : value;
    block.arrive_and_wait();
    return taken;
}
int sent = 0;
void __trap() { std::printf("trap after %d copies\n", sent); std::exit(3); }
int atomicOr(int* p, int v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
struct ControlHeader { uint64_t ring_capacity, completion_slots, cmd_tail, cmd_head, host_pool_bytes; };
uint64_t ld_acquire_sys_u64(const uint64_t* p) { return *p; }
bool is_dev_completions(const ControlHeader*, const uint64_t*) { return true; }
uint64_t* completions_ptr(ControlHeader*, uint64_t* p) { return p; }
void commit_ring_tail(ControlHeader*, uint64_t, uint64_t) {}
"""

WORLD = r"""
constexpr int L = LAYERS, RATES = 2, WAVE = WAVE_CAP, KEPT = 6;
constexpr int E = WAVE == 128 ? 384 : 32, TOP_K = WAVE == 128 ? 8 : 3, BYPASS = max(16, WAVE);
constexpr int SLOTS = L * RATES * KEPT + BYPASS, GARBAGE = -7;
int64_t dir_meta[16 + 4 * L + 4 * L * RATES];
int32_t vram_slot[L * E], ram_slot[L * E], inflight_slot[L * E], inflight_is_bypass[L * E], inflight_comp[L * E];
int32_t ram_inflight_slot[L * E], ram_inflight_comp[L * E], admit_score[L * E];
uint64_t inflight_cookie[L * E], ram_inflight_cookie[L * E];
int32_t vram_owner[SLOTS], vram_slot_comp[SLOTS], ram_owner[L * E], ram_slot_comp[L * E];
uint64_t vram_last_use[SLOTS], vram_pin_step[SLOTS], vram_slot_cookie[SLOTS], ram_last_use[L * E], ram_slot_cookie[L * E];
int64_t vram_slot_byte_off[SLOTS], ram_slot_byte_off[L * E], rate_bytes[RATES] = {48, 96};
int32_t expert_rate_all[L * E], cold_experts[E], cold_count, wave_slots[2 * WAVE], wave_comp[2 * WAVE], wave_rslots[2 * WAVE];
uint64_t wave_cookies[2 * WAVE], comp[4096], comp_slot_expected[4096];
int64_t layer_w13_base_upload[2 * E], layer_w2_base[E];
ControlHeader control{64, 4096, 0, 0, 1u << 30};

int content[SLOTS];                 // which expert's bytes each device slot holds
struct Copy { int slot, idx, comp_slot; uint64_t cookie; };
std::vector<Copy> copies;           // sent, not landed
std::set<int> reading;              // slots read by the step in progress
uint64_t next_cookie = 1;

Copy send(int idx, int slot) {
    CHECK(slot >= 0 && slot < SLOTS);
    CHECK(!reading.count(slot));                                          // no kernel of this step reads it
    for (const Copy& c : copies) CHECK(c.slot != slot);                   // no other copy still writes it
    for (int x = 0; x < L * E; ++x) CHECK(vram_slot[x] != slot);          // the old expert is unmapped
    Copy c{slot, idx, int(next_cookie % 4096), next_cookie};
    ++next_cookie;
    content[slot] = GARBAGE;
    copies.push_back(c);
    return c;
}
bool land(int comp_slot, uint64_t cookie) {
    for (size_t i = 0; i < copies.size(); ++i) if (copies[i].comp_slot == comp_slot && copies[i].cookie == cookie) {
        const Copy c = copies[i];
        copies.erase(copies.begin() + i);
        content[c.slot] = c.idx;
        comp[comp_slot] = cookie;
        return true;
    }
    return comp[comp_slot] >= cookie;
}
std::atomic_flag worker = ATOMIC_FLAG_INIT;
bool slot_group_done(const uint64_t* done, uint32_t, int32_t base, uint8_t, uint64_t cookie, bool) {
    return base < 0 || done[base] >= cookie;
}
bool wait_cookie_group(ControlHeader*, uint64_t*, uint32_t, uint32_t base, uint8_t, uint64_t cookie, bool) {
    while (worker.test_and_set()) {}
    const bool ok = land(int(base), cookie);
    worker.clear();
    return ok;
}
template <class... A> bool submit_expert_disk_to_dev(A&&...) { CHECK(!"every expert has a host copy"); return false; }
bool submit_expert_host_to_dev(ControlHeader*, uint64_t, uint64_t*, uint32_t, bool, uint64_t*, uint64_t&, uint64_t&, int64_t*,
                               CanonicalAtomConfig, int idx, int32_t rslot, int32_t slot, int64_t, uint32_t, uint64_t, bool,
                               uint8_t*, uint8_t*, uint32_t& cslot, uint64_t& cookie, uint8_t& n_cmds,
                               const int64_t*, const int64_t*, const int32_t*, const int64_t*) {
    CHECK(rslot == ram_slot[idx]);
    const Copy c = send(idx, slot);
    cslot = uint32_t(c.comp_slot); cookie = c.cookie; n_cmds = 1;
    ++sent;
    return true;
}
"""

DRIVER = r"""
template <class F> void launch(F kernel) {
    std::vector<std::thread> threads;
    for (int t = 0; t < THREADS; ++t) threads.emplace_back([&, t] { threadIdx.x = t; blockIdx.x = 0; kernel(); });
    for (auto& t : threads) t.join();
}
// No expert may be findable in a slot that doesn't hold all of its bytes.
void check_directory() {
    for (int x = 0; x < L * E; ++x) if (vram_slot[x] >= 0) {
        CHECK(content[vram_slot[x]] == x);
        CHECK(vram_owner[vram_slot[x]] == x);
    }
}
void reset() {
    for (int x = 0; x < L * E; ++x) {
        vram_slot[x] = inflight_slot[x] = ram_inflight_slot[x] = ram_slot_comp[x] = -1;
        inflight_is_bypass[x] = admit_score[x] = 0;
        ram_slot[x] = x; ram_owner[x] = x % E; ram_last_use[x] = 0;
        expert_rate_all[x] = (x % E) >= E / 2;
    }
    std::fill(std::begin(comp), std::end(comp), 0);
    copies.clear(); reading.clear();
    sent = 0;
    dir_meta[0] = L; dir_meta[1] = E; dir_meta[3] = SLOTS; dir_meta[4] = L * E;
    dir_meta[5] = SLOTS - BYPASS; dir_meta[6] = BYPASS; dir_meta[7] = E + 3; dir_meta[12] = 0;
    int64_t bytes = 0;
    for (int s = 0; s < SLOTS; ++s) {
        vram_owner[s] = vram_slot_comp[s] = -1; vram_last_use[s] = vram_pin_step[s] = 0; content[s] = GARBAGE;
        vram_slot_byte_off[s] = bytes;
        bytes += (s < SLOTS - BYPASS) ? rate_bytes[(s / KEPT) % RATES] : rate_bytes[1];
    }
    for (int l = 0; l < L; ++l) {
        m_vram_base(dir_meta, l) = l * RATES * KEPT; m_vram_cap(dir_meta, l) = RATES * KEPT;
        for (int r = 0; r < RATES; ++r) {
            m_r_vram_base(dir_meta, L, RATES, l, r) = (l * RATES + r) * KEPT; m_r_vram_cap(dir_meta, L, RATES, l, r) = KEPT;
            for (int k = 0; k < KEPT; ++k) {
                const int s = (l * RATES + r) * KEPT + k, e = r * E / 2 + k;
                vram_slot[l * E + e] = s; content[s] = l * E + e;
                vram_owner[s] = e; vram_last_use[s] = 2; admit_score[l * E + e] = ADMIT_THRESHOLD;
            }
        }
    }
    expert_pool::initialize(dir_meta, RATES, WAVE, 0, vram_slot, ram_slot, vram_owner, ram_owner, admit_score, vram_last_use);
    CHECK(expert_pool::active(dir_meta, vram_last_use));
}
// One tiled step. Returns the number of copies it sent.
int step(int layer, const std::vector<int>& routes) {
    const int rows = int(routes.size()) / TOP_K, before = sent;
    std::vector<float> weights(routes.size(), 1.f), w0(routes.size()), ww(routes.size());
    std::vector<int32_t> p0(routes.size()), wi(routes.size());
    std::vector<int> seen(routes.size());
    CanonicalAtomConfig atoms{0, 0, 0};
    for (int e : routes) if (e >= 0 && vram_slot[layer * E + e] >= 0) reading.insert(vram_slot[layer * E + e]);
    auto use = [&](const std::vector<int32_t>& ids) {
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] >= 0) {
            const int e = ids[i];
            CHECK(e == routes[i]);
            ++seen[i];
            int slot = -1;
            for (int s = 0; s < SLOTS; ++s) if (vram_slot_byte_off[s] == layer_w13_base_upload[2 * e] * 4) slot = s;
            CHECK(slot >= 0 && content[slot] == layer * E + e);
            reading.insert(slot);
        }
    };
    launch([&] { tiered_moe_trellis_tiled_plan_kernel(
        reinterpret_cast<uint8_t*>(&control), comp, dir_meta, vram_slot, ram_slot, inflight_slot, inflight_is_bypass, inflight_comp,
        inflight_cookie, ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie, admit_score, vram_owner, vram_last_use,
        vram_pin_step, vram_slot_comp, vram_slot_cookie, ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, comp_slot_expected, routes.data(), weights.data(), nullptr,
        p0.data(), w0.data(), cold_experts, &cold_count, wave_slots, wave_comp, wave_cookies, wave_rslots, nullptr,
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, layer_w13_base_upload, layer_w2_base,
        layer, E, rows, TOP_K, WAVE, atoms); });
    check_directory();
    use(p0);
    int32_t active_flag, active_count, active_ids[WAVE], gather[WAVE];
    for (int w = 0; w * WAVE < E; ++w) {
        launch([&] { tiered_moe_trellis_tiled_wave_prepare_kernel(
            reinterpret_cast<uint8_t*>(&control), comp, dir_meta, vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
            vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie, ram_last_use, ram_slot_comp,
            ram_slot_cookie, nullptr, nullptr, nullptr, nullptr, nullptr, comp_slot_expected, routes.data(), weights.data(), nullptr,
            wi.data(), ww.data(), &active_flag, &active_count, active_ids, gather, cold_experts, &cold_count,
            wave_slots, wave_comp, wave_cookies, wave_rslots, nullptr, vram_slot_byte_off, ram_slot_byte_off,
            expert_rate_all, rate_bytes, layer_w13_base_upload, layer_w2_base, layer, E, rows, TOP_K, w, WAVE, atoms); });
        check_directory();
        // Bypass slots of the previous wave may be written again. Kept slots may not.
        for (auto it = reading.begin(); it != reading.end();) it = *it >= SLOTS - BYPASS ? reading.erase(it) : std::next(it);
        use(wi);
    }
    for (size_t i = 0; i < routes.size(); ++i) CHECK(seen[i] == (routes[i] >= 0));
    reading.clear();
    return sent - before;
}

int main(int argc, char**) {
    if (WAVE == 128) {
        // Each of 16 rows misses on eight distinct experts. Use the last bypass slot.
        reset();
        if (argc > 1) --dir_meta[6];
        std::vector<int> routes;
        for (int i = 0; i < WAVE; ++i) routes.push_back(KEPT + i);
        CHECK(step(0, routes) == WAVE);
        CHECK(cold_count == WAVE);
        CHECK(wave_slots[WAVE - 1] == SLOTS - 1);
        return 0;
    }
    std::mt19937 rng(7);
    auto pick = [&](int n) { return int(rng() % n); };

    // A missing expert becomes resident with its one copy.
    reset();
    const std::vector<int> missing{10, 11, 12};
    CHECK(step(0, missing) == 3);
    CHECK(step(0, missing) == 0);

    // When the step itself uses every slot of a size, misses go through the bypass ring.
    if (L == 1) {
        reset();
        const std::vector<int> all{0, 1, 2, 3, 4, 5, 6, 7, 8};
        for (int i = 0; i < 4; ++i) CHECK(step(0, all) == 3);
        for (int e = 0; e < KEPT; ++e) CHECK(vram_slot[e] >= 0);
    }

    // Long prompt steps leave the resident set alone.
    if (WAVE * 2 <= BYPASS) {
        reset();
        std::vector<int> before(vram_slot, vram_slot + L * E), routes;
        for (int i = 0; i < 65 * TOP_K; ++i) routes.push_back(8 + i % 6);
        for (int i = 0; i < 3; ++i) CHECK(step(L - 1, routes) == 6);
        CHECK(std::equal(before.begin(), before.end(), vram_slot));
    }

    // Random steps. Every check above runs on each copy and each launch.
    reset();
    for (int i = 0; i < 400; ++i) {
        std::vector<int> routes;
        for (int n = (1 + pick(5)) * TOP_K; n > 0; --n) routes.push_back(pick(10) == 0 ? -1 : (pick(4) ? pick(E / 4) * 2 + (i / 100) % 2 : pick(E)));
        step(i % L, routes);
    }
    std::puts("ok");
}
"""


def _between(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start))]


@pytest.mark.parametrize("layers,wave_cap", [(3, 8), (3, 16), (1, 8), (1, 16), (3, 128)])
def test_shared_slots_are_never_read_or_reused_before_their_copy_lands(tmp_path, layers, wave_cap):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    csrc = Path(__file__).resolve().parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    abi, planner = (csrc / "abi_ring.cuh").read_text(), (csrc / "prefill_planner.cu").read_text()
    # The strings below locate the production code. If a declaration is reworded there, update it here.
    directory = _between(abi, "constexpr int META_HEADER", "// Partition completion_slots")
    atoms = _between(abi, "constexpr uint8_t RAM_FMT_RAW", "__device__ __forceinline__ bool comp_group_ready(")
    kernels = _between(planner, "// ==================== TrellisMX P8 Resident-First",
                       "__global__ void tiered_moe_add_bf16_if_active_kernel(")
    kernels = kernels.replace("+= 256", "+= THREADS")
    pool = (csrc / "expert_pool.cuh").read_text().replace("#pragma once", "").replace("tiered_moe::expert_pool", "expert_pool")
    pool = "\n".join(line for line in pool.splitlines() if not line.startswith("#include"))
    program = tmp_path / "shared_overlap.cpp"
    program.write_text(PREAMBLE + directory + atoms + pool + WORLD + kernels + DRIVER)
    binary = tmp_path / "shared_overlap"
    subprocess.run([cxx, "-std=c++20", "-O1", "-pthread", "-w", f"-DLAYERS={layers}", f"-DWAVE_CAP={wave_cap}", str(program), "-o", str(binary)], check=True)
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    if wave_cap == 128:
        # Reject the short ring before submitting any of the wave's copies.
        short = subprocess.run([str(binary), "short"], capture_output=True, text=True, timeout=30)
        assert (short.returncode, short.stdout.strip()) == (3, "trap after 0 copies"), short.stderr
