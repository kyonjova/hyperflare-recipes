# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-parallel softmax, Gumbel-Max proposals, and block verification.

Implements distributed online softmax and Philox4x32-10 Gumbel-Max sampling over
contiguous vocabulary shards, exact distributed top-k/top-p/min-p filtering via
``vocabulary_filter.filter_scores``, and multi-step speculative block
verification following Sun et al. (2024, "Block Verification Accelerates
Speculative Decoding", arXiv:2403.10444).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.components.sampling import RUNNING
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import launch_triton, prepare_triton

from .collectives import PreparedAllGather
from .markov_sampling import RowScaledFP8MarkovWeight
from .speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN
from .vocabulary_filter import filter_scores

SUMMARY_WORDS = 32
NORM_STATS_WORDS = 4
ALLOWED_MARKOV_BATCHED_OPTS = (0, 1, 2, 3)
DEFAULT_MARKOV_BATCHED_OPT = 3

_SUMMARY_WORDS = tl.constexpr(SUMMARY_WORDS)
_NORM_STATS_WORDS = tl.constexpr(NORM_STATS_WORDS)
_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)
_GUMBEL_COUNTER_DOMAIN = tl.constexpr(0x47554D42)
_INV_2POW32 = tl.constexpr(2.3283064365386963e-10)
_MAX_UNIFORM_F32 = tl.constexpr(0.9999999403953552)
_DEFAULT_BLOCK = 256
_BATCHED_MARKOV_BLOCK = 128


def _launch_op(op, args: tuple) -> None:
    # Skip reading op.compiled during compilation so AOT guard serialization never captures CompiledKernel.
    compiled = None if torch.compiler.is_compiling() else op.compiled
    launch_triton(op.kernel, compiled, args, op.grid, **op.options)


def verification_summary_words(width: int) -> int:
    """Return the per-rank FP32 word count for verification summary exchanges."""
    if width < 1:
        raise ValueError(f"verification width must be positive, got {width}")
    return max(SUMMARY_WORDS, 4 * (1 << (width - 1).bit_length()))


def sampling_policy_uses_filters(defaults) -> bool:
    """Return True when sampling defaults or declared ranges permit token filtering."""
    if defaults is None:
        return False
    if float(getattr(defaults, "top_p", 1.0)) < 1.0:
        return True
    if int(getattr(defaults, "top_k", -1)) > 0:
        return True
    if float(getattr(defaults, "min_p", 0.0)) > 0.0:
        return True
    ranges = getattr(defaults, "ranges", None)
    if ranges:
        top_p_range = ranges.get("top_p")
        if top_p_range is not None and float(top_p_range.min) < 1.0:
            return True
        min_p_range = ranges.get("min_p")
        if min_p_range is not None and float(min_p_range.max) > 0.0:
            return True
        top_k_range = ranges.get("top_k")
        if top_k_range is not None and int(top_k_range.max) > 0:
            return True
    return False


def _draw_reservation(width: int) -> int:
    """Return the per-round Philox counter reservation for target verification."""
    return max(4, ((int(width) + 3) // 4) * 4)


@triton.jit
def _philox_uniform_f32(seed, c0_u32, c1_u32, c2_u32, c3_u32):
    """Return a uniform FP32 draw in (0, 1] from Philox4x32-10."""
    bits, _, _, _ = tl.philox(seed, c0_u32, c1_u32, c2_u32, c3_u32)
    return (
        (bits >> 16).to(tl.float32) * 65536.0 + (bits & 65535).to(tl.float32) + 0.5
    ) * _INV_2POW32


@triton.jit
def _philox_gumbel_f32(seed, c0_u32, c1_u32, c2_u32, c3_u32):
    """Return a finite Gumbel(0, 1) draw -log(-log1p(-u)) from Philox4x32-10."""
    u = tl.minimum(_philox_uniform_f32(seed, c0_u32, c1_u32, c2_u32, c3_u32), _MAX_UNIFORM_F32)
    return -tl.log(-libdevice.log1p(-u))


@triton.jit
def _gpu_release_fence(EMIT_GPU_FENCE: tl.constexpr = True):
    """Emit a GPU-scope acquire-release memory fence before atomic arrival."""
    if EMIT_GPU_FENCE:
        tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _gpu_acquire_fence(EMIT_GPU_FENCE: tl.constexpr = True):
    """Emit a GPU-scope acquire-release memory fence after final atomic arrival."""
    if EMIT_GPU_FENCE:
        tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _row_live_state(
    Slots, Generations, LiveRows, Generation, Status, row,
    CAPACITY: tl.constexpr, BATCH: tl.constexpr, RUNNING_STATE: tl.constexpr,
):
    """Return (is_live, safe_slot) enforcing bounds, generation, status, and uniqueness."""
    live_cnt = tl.load(LiveRows)
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (
        (row < live_cnt)
        & (live_cnt >= 0)
        & (live_cnt <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (tl.load(Generation + safe) == tl.load(Generations + row))
    )
    sharing = tl.full((), 0, tl.int32)
    for other in tl.static_range(BATCH):
        o_slot = tl.load(Slots + other).to(tl.int64)
        o_safe = tl.minimum(tl.maximum(o_slot, 0), CAPACITY - 1)
        o_sel = (
            (other < live_cnt)
            & (live_cnt >= 0)
            & (live_cnt <= BATCH)
            & (o_slot >= 0)
            & (o_slot < CAPACITY)
            & (tl.load(Generation + o_safe) == tl.load(Generations + other))
        )
        sharing += (o_sel & (o_slot == slot)).to(tl.int32)
    is_live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    return is_live, safe


@triton.jit
def _reduce_softmax_partials_to_summary(
    Partials, Summary, out_idx,
    BLOCKS: tl.constexpr, PAD: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr,
):
    """Reduce per-tile softmax partial statistics into a 32-word rank summary."""
    partial_words: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    tiles = tl.arange(0, PAD)
    in_t = tiles < BLOCKS
    pbase = out_idx.to(tl.int64) * partial_words * BLOCKS
    t_max = tl.load(Partials + pbase + tiles, mask=in_t, other=-float("inf"))
    t_sum = tl.load(Partials + pbase + BLOCKS + tiles, mask=in_t, other=0.0)
    t_key = tl.load(Partials + pbase + 2 * BLOCKS + tiles, mask=in_t, other=-float("inf"))
    t_tok = tl.load(Partials + pbase + 3 * BLOCKS + tiles, mask=in_t, other=0.0)
    t_bad = tl.load(Partials + pbase + 4 * BLOCKS + tiles, mask=in_t, other=0.0)

    r_max = tl.max(t_max, axis=0)
    safe_max = tl.where((r_max == r_max) & (r_max > -float("inf")), r_max, 0.0)
    valid_tile = in_t & (t_max > -float("inf")) & (t_max == t_max)
    scale = tl.where(valid_tile, tl.exp(t_max - safe_max), 0.0)
    r_sum = tl.sum(t_sum * scale, axis=0)

    r_key = tl.max(t_key, axis=0)
    has_key = (r_key == r_key) & (r_key > -float("inf"))
    tie_tok = tl.where(in_t & (t_key == r_key), t_tok, float("inf"))
    r_tok = tl.where(has_key, tl.min(tie_tok, axis=0), 0.0)
    r_bad = tl.where(tl.sum(tl.where(in_t & (t_bad != 0.0), 1.0, 0.0), axis=0) != 0.0, 1.0, 0.0)

    r_sum2 = tl.full((), 0.0, tl.float32)
    if HAS_CONFIDENCE:
        t_sum2 = tl.load(Partials + pbase + 5 * BLOCKS + tiles, mask=in_t, other=0.0)
        r_sum2 = tl.sum(t_sum2 * scale * scale, axis=0)

    sbase = out_idx.to(tl.int64) * _SUMMARY_WORDS
    z = tl.arange(0, _SUMMARY_WORDS)
    tl.store(Summary + sbase + z, tl.zeros((_SUMMARY_WORDS,), dtype=tl.float32))
    tl.store(Summary + sbase + 0, r_max)
    tl.store(Summary + sbase + 1, r_sum)
    tl.store(Summary + sbase + 2, r_key)
    tl.store(Summary + sbase + 3, r_tok)
    tl.store(Summary + sbase + 4, r_bad)
    if HAS_CONFIDENCE:
        tl.store(Summary + sbase + 5, r_sum2)


@triton.jit
def _prepare_proposal_step_gates(
    Limits, Valid, Tokens, Confidence, Gates,
    Slots, Generations, LiveRows, Generation, Status,
    BATCH: tl.constexpr, WIDTH: tl.constexpr, ACTIVE_STEPS: tl.constexpr,
    BATCH_PAD: tl.constexpr, STEP_PAD: tl.constexpr,
    CAPACITY: tl.constexpr = 1, RUNNING: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False, HAS_LIVENESS: tl.constexpr = False,
):
    """Build per-step proposal execution gates and clear unexecuted draft slots."""
    rows = tl.arange(0, BATCH_PAD)
    steps = tl.arange(0, STEP_PAD)
    in_b = rows < BATCH
    in_w = steps < WIDTH
    lim = tl.load(Limits + rows, mask=in_b, other=0)

    if HAS_LIVENESS:
        live_cnt = tl.load(LiveRows)
        slot = tl.load(Slots + rows, mask=in_b, other=-1).to(tl.int64)
        safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        selected = (
            in_b
            & (rows < live_cnt)
            & (live_cnt >= 0)
            & (live_cnt <= BATCH)
            & (slot >= 0)
            & (slot < CAPACITY)
            & (tl.load(Generation + safe, mask=in_b, other=0) == tl.load(Generations + rows, mask=in_b, other=0))
        )
        same = selected[:, None] & selected[None, :] & (slot[:, None] == slot[None, :])
        dup = tl.sum(same.to(tl.int32), axis=1) > 1
        row_live = selected & (~dup) & (tl.load(Status + safe, mask=in_b, other=0) == RUNNING)
        lim = tl.where(row_live, lim, 0)

    drafts_allowed = tl.minimum(tl.maximum(lim - 1, 0), ACTIVE_STEPS)
    keep = in_b[:, None] & in_w[None, :] & (steps[None, :] < drafts_allowed[:, None])
    clear = in_b[:, None] & in_w[None, :] & (~keep)

    idx = rows[:, None] * WIDTH + steps[None, :]
    tl.store(Valid + idx, tl.zeros((BATCH_PAD, STEP_PAD), dtype=tl.int1), mask=clear)
    tl.store(Tokens + idx, tl.zeros((BATCH_PAD, STEP_PAD), dtype=tl.int64), mask=clear)
    if HAS_CONFIDENCE:
        tl.store(Confidence + idx, tl.zeros((BATCH_PAD, STEP_PAD), dtype=tl.float32), mask=clear)

    any_active = tl.max(keep.to(tl.int32), axis=0)
    tl.store(Gates + steps * 4, any_active, mask=steps < ACTIVE_STEPS)


@triton.jit
def _score_tiles(
    Offset, Logits, Scores, Partials,
    Embedding, Head, Scale, Pending, Drafts, Histogram,
    Slots, Generations, LiveRows, Generation, Status,
    Params, TopK, GrammarMask, GrammarEnabled,
    Seeds, Offsets, TokenLimits, StepGate, SampleIndices, SampleLimits,
    logit_row_stride, logit_step_stride, hist_stride, grammar_stride,
    RawPartials=None, LogprobRequested=None, Summary=None, ArrivalCounts=None,
    RowOffsets=None, RowMaskIndex=None, CompactMasks=None, compact_mask_stride=1,
    LOCAL: tl.constexpr = 256, VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1, DRAFTS: tl.constexpr = 0, PREFIX: tl.constexpr = 0,
    BLOCKS: tl.constexpr = 1, CAPACITY: tl.constexpr = 1, BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1, MARKOV: tl.constexpr = False, RANK: tl.constexpr = 64,
    FP8: tl.constexpr = False, SAMPLE: tl.constexpr = False, STEP: tl.constexpr = 0,
    BLOCK: tl.constexpr = 256, HAS_LIMITS: tl.constexpr = False,
    STAGED: tl.constexpr = False, PARAMETERS: tl.constexpr = 6,
    HAS_GATE: tl.constexpr = False, MARKOV_CHUNK: tl.constexpr = 32,
    FUSE_SUMMARY: tl.constexpr = False, SUMMARY_PAD: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False, HAS_INDICES: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False, HAS_ASYNC_GRAMMAR: tl.constexpr = False,
    HAS_ROW_OFFSETS: tl.constexpr = False, MAX_PACKED_ROWS: tl.constexpr = 1,
    ASYNC_MASK_WORDS: tl.constexpr = 1, MAX_MASK_ROWS: tl.constexpr = 1,
    EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Score local vocabulary tiles with optional Markov bias, penalties, grammar, and Gumbel keys."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    if SAMPLE:
        row = pid1
        col = STEP
        out_idx = pid1
    else:
        row = pid1 // WIDTH
        col = pid1 % WIDTH
        out_idx = pid1

    partial_words: tl.constexpr = 6 if HAS_CONFIDENCE else 5
    pbase = out_idx.to(tl.int64) * partial_words * BLOCKS + tile

    row_active = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        if SAMPLE:
            row_active = row_active & (col < lim - 1)
        else:
            row_active = row_active & (col < lim)

    phys = pid1.to(tl.int64)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        row_active = row_active & (col < s_lim)
        raw_phys = tl.load(SampleIndices + pid1).to(tl.int64)
        row_active = row_active & (raw_phys >= 0)
        phys = tl.where(row_active, raw_phys, 0)

    if not row_active:
        tl.store(Partials + pbase + 0 * BLOCKS, -float("inf"))
        tl.store(Partials + pbase + 1 * BLOCKS, 0.0)
        tl.store(Partials + pbase + 2 * BLOCKS, -float("inf"))
        tl.store(Partials + pbase + 3 * BLOCKS, 0.0)
        tl.store(Partials + pbase + 4 * BLOCKS, 0.0)
        if HAS_CONFIDENCE:
            tl.store(Partials + pbase + 5 * BLOCKS, 0.0)
        if HAS_RAW_LSE:
            rbase = out_idx.to(tl.int64) * 2 * BLOCKS + tile
            tl.store(RawPartials + rbase + 0 * BLOCKS, -float("inf"))
            tl.store(RawPartials + rbase + 1 * BLOCKS, 0.0)
        if FUSE_SUMMARY:
            _gpu_release_fence(EMIT_GPU_FENCE=EMIT_GPU_FENCE)
            arrived = tl.atomic_add(ArrivalCounts + out_idx, 1) + 1
            if arrived == BLOCKS:
                _gpu_acquire_fence(EMIT_GPU_FENCE=EMIT_GPU_FENCE)
                tl.store(ArrivalCounts + out_idx, 0)
                _reduce_softmax_partials_to_summary(
                    Partials, Summary, out_idx,
                    BLOCKS=BLOCKS, PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE,
                )
        return

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    if HAS_INDICES:
        logit_ptr = Logits + phys * logit_row_stride + local_col
        score_ptr = Scores + phys * LOCAL + local_col
    else:
        logit_ptr = Logits + row.to(tl.int64) * logit_row_stride + col * logit_step_stride + local_col
        score_ptr = Scores + (row.to(tl.int64) * WIDTH + col) * LOCAL + local_col

    raw_x = tl.load(logit_ptr, mask=in_vocab, other=-float("inf")).to(tl.float32)

    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)

    if HAS_RAW_LSE:
        want_raw = tl.full((), 1, tl.int1)
        if LogprobRequested is not None:
            want_raw = tl.load(LogprobRequested + safe) != 0
        rbase = out_idx.to(tl.int64) * 2 * BLOCKS + tile
        if want_raw:
            raw_max = tl.max(tl.where(in_vocab, raw_x, -float("inf")), axis=0)
            raw_safe = tl.where((raw_max == raw_max) & (raw_max > -float("inf")), raw_max, 0.0)
            raw_w = tl.where(in_vocab & (raw_x > -float("inf")), tl.exp(raw_x - raw_safe), 0.0)
            tl.store(RawPartials + rbase + 0 * BLOCKS, raw_max)
            tl.store(RawPartials + rbase + 1 * BLOCKS, tl.sum(raw_w, axis=0))
        else:
            tl.store(RawPartials + rbase + 0 * BLOCKS, -float("inf"))
            tl.store(RawPartials + rbase + 1 * BLOCKS, 0.0)

    score = raw_x
    if MARKOV:
        if STAGED:
            emb_row = row.to(tl.int64)
        else:
            if STEP == 0:
                prev_tok = tl.load(Pending + row).to(tl.int64)
            else:
                prev_tok = tl.load(Drafts + row.to(tl.int64) * DRAFTS + (STEP - 1)).to(tl.int64)
            emb_row = tl.minimum(tl.maximum(prev_tok, 0), VOCAB - 1)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, MARKOV_CHUNK):
            k = k0 + tl.arange(0, MARKOV_CHUNK)
            in_k = k < RANK
            e_vec = tl.load(Embedding + emb_row * RANK + k, mask=in_k, other=0.0).to(tl.float32)
            w_tile = tl.load(
                Head + local_col[:, None].to(tl.int64) * RANK + k[None, :],
                mask=in_vocab[:, None] & in_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w_tile * e_vec[None, :], axis=1)
        if FP8:
            row_scale = tl.load(Scale + local_col, mask=in_vocab, other=0.0).to(tl.float32)
            acc = acc * row_scale
        score = tl.where(in_vocab, raw_x + acc, -float("inf"))

    temp = tl.load(Params + safe * PARAMETERS + 0)
    rep = tl.load(Params + safe * PARAMETERS + 3)
    pres = tl.load(Params + safe * PARAMETERS + 4)
    freq = tl.load(Params + safe * PARAMETERS + 5)

    if Histogram is not None:
        neutral_pen = (rep == 1.0) & (pres == 0.0) & (freq == 0.0)
        if not neutral_pen:
            count = tl.load(Histogram + safe * hist_stride + global_tok, mask=in_vocab, other=0)
            if (Drafts is not None) and (DRAFTS > 0) and (PREFIX > 0):
                for idx in tl.static_range(PREFIX):
                    if idx < col:
                        cand = tl.load(Drafts + row.to(tl.int64) * DRAFTS + idx)
                        count += ((global_tok == cand) & (cand >= 0) & (cand < VOCAB)).to(tl.int32)
            adj = tl.where(score > 0.0, tl.math.div_rn(score, rep), score * rep)
            score = tl.where(count > 0, adj, score)
            score = score - (count > 0).to(tl.float32) * pres - count.to(tl.float32) * freq

    score = tl.where(temp > 0.0, tl.math.div_rn(score, tl.where(temp > 0.0, temp, 1.0)), score)

    if HAS_ASYNC_GRAMMAR:
        row_base = (
            tl.load(RowOffsets + row).to(tl.int64)
            if HAS_ROW_OFFSETS
            else row.to(tl.int64) * WIDTH
        )
        packed_row = row_base + col
        in_packed = (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS)
        mask_idx = tl.load(RowMaskIndex + packed_row, mask=in_packed, other=-1)
        if mask_idx >= 0:
            in_mask = in_vocab & (mask_idx < MAX_MASK_ROWS)
            word = tl.load(
                CompactMasks + mask_idx.to(tl.int64) * ASYNC_MASK_WORDS + global_tok // 32,
                mask=in_mask,
                other=0,
            ).to(tl.uint32)
            allowed = ((word >> (global_tok % 32).to(tl.uint32)) & 1) != 0
            score = tl.where(allowed, score, -float("inf"))
        elif GrammarMask is not None:
            if tl.load(GrammarEnabled + safe) != 0:
                word = tl.load(
                    GrammarMask + safe * grammar_stride + global_tok // 32,
                    mask=in_vocab,
                    other=0,
                ).to(tl.uint32)
                allowed = ((word >> (global_tok % 32).to(tl.uint32)) & 1) != 0
                score = tl.where(allowed, score, -float("inf"))
    elif GrammarMask is not None:
        if tl.load(GrammarEnabled + safe) != 0:
            word = tl.load(
                GrammarMask + safe * grammar_stride + global_tok // 32,
                mask=in_vocab,
                other=0,
            ).to(tl.uint32)
            allowed = ((word >> (global_tok % 32).to(tl.uint32)) & 1) != 0
            score = tl.where(allowed, score, -float("inf"))

    score = tl.where(in_vocab, score, -float("inf"))
    tl.store(score_ptr, score, mask=in_local)

    has_nan = tl.max((in_vocab & (score != score)).to(tl.int32), axis=0) != 0
    clean_score = tl.where(in_vocab & (score == score), score, -float("inf"))
    tile_max = tl.max(clean_score, axis=0)
    safe_origin = tl.where(tile_max > -float("inf"), tile_max, 0.0)
    weights = tl.where(in_vocab & (clean_score > -float("inf")), tl.exp(clean_score - safe_origin), 0.0)
    tile_sum = tl.sum(weights, axis=0)

    if SAMPLE and (Seeds is not None) and (Offsets is not None):
        if temp > 0.0:
            seed = tl.load(Seeds + row).to(tl.int64)
            draw = tl.load(Offsets + row).to(tl.uint64) + (4 * STEP)
            lo = draw.to(tl.uint32)
            hi = (draw >> 32).to(tl.uint32)
            gumbel = _philox_gumbel_f32(
                seed,
                global_tok.to(tl.uint32),
                lo,
                hi,
                tl.full((), _GUMBEL_COUNTER_DOMAIN, tl.uint32),
            )
            key = tl.where(in_vocab & (clean_score > -float("inf")), clean_score + gumbel, -float("inf"))
        else:
            key = clean_score
    else:
        key = clean_score

    best_key = tl.max(key, axis=0)
    has_best = best_key > -float("inf")
    best_tok_i32 = tl.min(tl.where(in_vocab & (key == best_key), global_tok, VOCAB), axis=0)
    best_tok = tl.where(has_best, best_tok_i32.to(tl.float32), 0.0)

    tl.store(Partials + pbase + 0 * BLOCKS, tile_max)
    tl.store(Partials + pbase + 1 * BLOCKS, tile_sum)
    tl.store(Partials + pbase + 2 * BLOCKS, best_key)
    tl.store(Partials + pbase + 3 * BLOCKS, best_tok)
    tl.store(Partials + pbase + 4 * BLOCKS, tl.where(has_nan, 1.0, 0.0))
    if HAS_CONFIDENCE:
        tl.store(Partials + pbase + 5 * BLOCKS, tl.sum(weights * weights, axis=0))

    if FUSE_SUMMARY:
        _gpu_release_fence(EMIT_GPU_FENCE=EMIT_GPU_FENCE)
        arrived = tl.atomic_add(ArrivalCounts + out_idx, 1) + 1
        if arrived == BLOCKS:
            _gpu_acquire_fence(EMIT_GPU_FENCE=EMIT_GPU_FENCE)
            tl.store(ArrivalCounts + out_idx, 0)
            _reduce_softmax_partials_to_summary(
                Partials, Summary, out_idx,
                BLOCKS=BLOCKS, PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE,
            )


@triton.jit
def _score_tiles_markov_batched_impl(
    Offset, Logits, Scores, Partials,
    Embedding, Head, Scale, Pending, Drafts, Histogram,
    Slots, Generations, LiveRows, Generation, Status,
    Params, TopK, GrammarMask, GrammarEnabled,
    Seeds, Offsets, TokenLimits, StepGate, Summary, ArrivalCounts,
    logit_row_stride, logit_step_stride, hist_stride, grammar_stride,
    LOCAL: tl.constexpr, VOCAB: tl.constexpr, WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr, PREFIX: tl.constexpr, BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr, BATCH: tl.constexpr, RUNNING: tl.constexpr,
    MARKOV: tl.constexpr, RANK: tl.constexpr, FP8: tl.constexpr,
    SAMPLE: tl.constexpr, STEP: tl.constexpr, BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr, FUSE_SUMMARY: tl.constexpr,
    SUMMARY_PAD: tl.constexpr, HAS_CONFIDENCE: tl.constexpr,
    HAS_LIMITS: tl.constexpr, STAGED: tl.constexpr, PARAMETERS: tl.constexpr,
    HAS_GATE: tl.constexpr, MARKOV_CHUNK: tl.constexpr,
    EMIT_GPU_FENCE: tl.constexpr,
):
    """Score one vocabulary tile across a group of batch rows sharing Head loads."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    tile = tl.program_id(0)
    row_group = tl.program_id(1)
    row_base = row_group * ROWS_PER_CTA

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)
    partial_words: tl.constexpr = 6 if HAS_CONFIDENCE else 5

    row_scale = tl.full((BLOCK,), 1.0, tl.float32)
    if MARKOV and FP8:
        row_scale = tl.load(Scale + local_col, mask=in_vocab, other=0.0).to(tl.float32)

    for r_off in tl.static_range(ROWS_PER_CTA):
        row = row_base + r_off
        if row < BATCH:
            pbase = row.to(tl.int64) * partial_words * BLOCKS + tile
            row_active = tl.full((), 1, tl.int1)
            if HAS_LIMITS:
                row_active = STEP < (tl.load(TokenLimits + row) - 1)
            if not row_active:
                tl.store(Partials + pbase + 0 * BLOCKS, -float("inf"))
                tl.store(Partials + pbase + 1 * BLOCKS, 0.0)
                tl.store(Partials + pbase + 2 * BLOCKS, -float("inf"))
                tl.store(Partials + pbase + 3 * BLOCKS, 0.0)
                tl.store(Partials + pbase + 4 * BLOCKS, 0.0)
                if HAS_CONFIDENCE:
                    tl.store(Partials + pbase + 5 * BLOCKS, 0.0)
            else:
                logit_ptr = Logits + row.to(tl.int64) * logit_row_stride + STEP * logit_step_stride + local_col
                score_ptr = Scores + (row.to(tl.int64) * WIDTH + STEP) * LOCAL + local_col
                raw_x = tl.load(logit_ptr, mask=in_vocab, other=-float("inf")).to(tl.float32)
                score = raw_x
                if MARKOV:
                    if STAGED:
                        emb_row = row.to(tl.int64)
                    else:
                        if STEP == 0:
                            prev_tok = tl.load(Pending + row).to(tl.int64)
                        else:
                            prev_tok = tl.load(Drafts + row.to(tl.int64) * DRAFTS + (STEP - 1)).to(tl.int64)
                        emb_row = tl.minimum(tl.maximum(prev_tok, 0), VOCAB - 1)
                    acc = tl.zeros((BLOCK,), dtype=tl.float32)
                    for k0 in tl.static_range(0, RANK, MARKOV_CHUNK):
                        k = k0 + tl.arange(0, MARKOV_CHUNK)
                        in_k = k < RANK
                        e_vec = tl.load(Embedding + emb_row * RANK + k, mask=in_k, other=0.0).to(tl.float32)
                        w_tile = tl.load(
                            Head + local_col[:, None].to(tl.int64) * RANK + k[None, :],
                            mask=in_vocab[:, None] & in_k[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc += tl.sum(w_tile * e_vec[None, :], axis=1)
                    if FP8:
                        acc = acc * row_scale
                    score = tl.where(in_vocab, raw_x + acc, -float("inf"))

                slot = tl.load(Slots + row).to(tl.int64)
                safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
                temp = tl.load(Params + safe * PARAMETERS + 0)
                rep = tl.load(Params + safe * PARAMETERS + 3)
                pres = tl.load(Params + safe * PARAMETERS + 4)
                freq = tl.load(Params + safe * PARAMETERS + 5)

                if Histogram is not None:
                    neutral_pen = (rep == 1.0) & (pres == 0.0) & (freq == 0.0)
                    if not neutral_pen:
                        count = tl.load(Histogram + safe * hist_stride + global_tok, mask=in_vocab, other=0)
                        if (Drafts is not None) and (DRAFTS > 0) and (PREFIX > 0):
                            for idx in tl.static_range(PREFIX):
                                if idx < STEP:
                                    cand = tl.load(Drafts + row.to(tl.int64) * DRAFTS + idx)
                                    count += ((global_tok == cand) & (cand >= 0) & (cand < VOCAB)).to(tl.int32)
                        adj = tl.where(score > 0.0, tl.math.div_rn(score, rep), score * rep)
                        score = tl.where(count > 0, adj, score)
                        score = score - (count > 0).to(tl.float32) * pres - count.to(tl.float32) * freq

                score = tl.where(temp > 0.0, tl.math.div_rn(score, tl.where(temp > 0.0, temp, 1.0)), score)
                if GrammarMask is not None:
                    if tl.load(GrammarEnabled + safe) != 0:
                        word = tl.load(
                            GrammarMask + safe * grammar_stride + global_tok // 32,
                            mask=in_vocab,
                            other=0,
                        ).to(tl.uint32)
                        allowed = ((word >> (global_tok % 32).to(tl.uint32)) & 1) != 0
                        score = tl.where(allowed, score, -float("inf"))

                score = tl.where(in_vocab, score, -float("inf"))
                tl.store(score_ptr, score, mask=in_local)

                has_nan = tl.max((in_vocab & (score != score)).to(tl.int32), axis=0) != 0
                clean_score = tl.where(in_vocab & (score == score), score, -float("inf"))
                tile_max = tl.max(clean_score, axis=0)
                safe_origin = tl.where(tile_max > -float("inf"), tile_max, 0.0)
                weights = tl.where(in_vocab & (clean_score > -float("inf")), tl.exp(clean_score - safe_origin), 0.0)
                tile_sum = tl.sum(weights, axis=0)

                if SAMPLE and (Seeds is not None) and (Offsets is not None):
                    if temp > 0.0:
                        seed = tl.load(Seeds + row).to(tl.int64)
                        draw = tl.load(Offsets + row).to(tl.uint64) + (4 * STEP)
                        lo = draw.to(tl.uint32)
                        hi = (draw >> 32).to(tl.uint32)
                        gumbel = _philox_gumbel_f32(
                            seed,
                            global_tok.to(tl.uint32),
                            lo,
                            hi,
                            tl.full((), _GUMBEL_COUNTER_DOMAIN, tl.uint32),
                        )
                        key = tl.where(in_vocab & (clean_score > -float("inf")), clean_score + gumbel, -float("inf"))
                    else:
                        key = clean_score
                else:
                    key = clean_score

                best_key = tl.max(key, axis=0)
                has_best = best_key > -float("inf")
                best_tok_i32 = tl.min(tl.where(in_vocab & (key == best_key), global_tok, VOCAB), axis=0)
                best_tok = tl.where(has_best, best_tok_i32.to(tl.float32), 0.0)

                tl.store(Partials + pbase + 0 * BLOCKS, tile_max)
                tl.store(Partials + pbase + 1 * BLOCKS, tile_sum)
                tl.store(Partials + pbase + 2 * BLOCKS, best_key)
                tl.store(Partials + pbase + 3 * BLOCKS, best_tok)
                tl.store(Partials + pbase + 4 * BLOCKS, tl.where(has_nan, 1.0, 0.0))
                if HAS_CONFIDENCE:
                    tl.store(Partials + pbase + 5 * BLOCKS, tl.sum(weights * weights, axis=0))

            if FUSE_SUMMARY:
                _gpu_release_fence(EMIT_GPU_FENCE=EMIT_GPU_FENCE)
                arrived = tl.atomic_add(ArrivalCounts + row, 1) + 1
                if arrived == BLOCKS:
                    _gpu_acquire_fence(EMIT_GPU_FENCE=EMIT_GPU_FENCE)
                    tl.store(ArrivalCounts + row, 0)
                    _reduce_softmax_partials_to_summary(
                        Partials, Summary, row,
                        BLOCKS=BLOCKS, PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE,
                    )


@triton.jit
def _score_tiles_markov_batched(
    Offset, Logits, Scores, Partials,
    Embedding, Head, Scale, Pending, Drafts, Histogram,
    Slots, Generations, LiveRows, Generation, Status,
    Params, TopK, GrammarMask, GrammarEnabled,
    Seeds, Offsets, TokenLimits, StepGate, Summary, ArrivalCounts,
    logit_row_stride, logit_step_stride, hist_stride, grammar_stride,
    LOCAL: tl.constexpr = 256, VOCAB: tl.constexpr = 256, WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 0, PREFIX: tl.constexpr = 0, BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1, BATCH: tl.constexpr = 1, RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = True, RANK: tl.constexpr = 64, FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = True, STEP: tl.constexpr = 0, BLOCK: tl.constexpr = 128,
    ROWS_PER_CTA: tl.constexpr = 4, FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1, HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False, STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6, HAS_GATE: tl.constexpr = False,
    MARKOV_CHUNK: tl.constexpr = 32, EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Batched Markov vocabulary tile scorer."""
    _score_tiles_markov_batched_impl(
        Offset, Logits, Scores, Partials,
        Embedding, Head, Scale, Pending, Drafts, Histogram,
        Slots, Generations, LiveRows, Generation, Status,
        Params, TopK, GrammarMask, GrammarEnabled,
        Seeds, Offsets, TokenLimits, StepGate, Summary, ArrivalCounts,
        logit_row_stride, logit_step_stride, hist_stride, grammar_stride,
        LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, DRAFTS=DRAFTS, PREFIX=PREFIX,
        BLOCKS=BLOCKS, CAPACITY=CAPACITY, BATCH=BATCH, RUNNING=RUNNING,
        MARKOV=MARKOV, RANK=RANK, FP8=FP8, SAMPLE=SAMPLE, STEP=STEP,
        BLOCK=BLOCK, ROWS_PER_CTA=ROWS_PER_CTA, FUSE_SUMMARY=FUSE_SUMMARY,
        SUMMARY_PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE,
        HAS_LIMITS=HAS_LIMITS, STAGED=STAGED, PARAMETERS=PARAMETERS,
        HAS_GATE=HAS_GATE, MARKOV_CHUNK=MARKOV_CHUNK,
        EMIT_GPU_FENCE=EMIT_GPU_FENCE,
    )


@triton.jit
def _score_tiles_markov_batched_t(
    Offset, Logits, Scores, Partials,
    Embedding, Head, Scale, Pending, Drafts, Histogram,
    Slots, Generations, LiveRows, Generation, Status,
    Params, TopK, GrammarMask, GrammarEnabled,
    Seeds, Offsets, TokenLimits, StepGate, Summary, ArrivalCounts,
    logit_row_stride, logit_step_stride, hist_stride, grammar_stride,
    LOCAL: tl.constexpr = 256, VOCAB: tl.constexpr = 256, WIDTH: tl.constexpr = 1,
    DRAFTS: tl.constexpr = 0, PREFIX: tl.constexpr = 0, BLOCKS: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1, BATCH: tl.constexpr = 1, RUNNING: tl.constexpr = 1,
    MARKOV: tl.constexpr = True, RANK: tl.constexpr = 64, FP8: tl.constexpr = False,
    SAMPLE: tl.constexpr = True, STEP: tl.constexpr = 0, BLOCK: tl.constexpr = 128,
    ROWS_PER_CTA: tl.constexpr = 4, FUSE_SUMMARY: tl.constexpr = False,
    SUMMARY_PAD: tl.constexpr = 1, HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False, STAGED: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6, HAS_GATE: tl.constexpr = False,
    MARKOV_CHUNK: tl.constexpr = 64, EMIT_GPU_FENCE: tl.constexpr = True,
):
    """Transposed-schedule batched Markov vocabulary tile scorer."""
    _score_tiles_markov_batched_impl(
        Offset, Logits, Scores, Partials,
        Embedding, Head, Scale, Pending, Drafts, Histogram,
        Slots, Generations, LiveRows, Generation, Status,
        Params, TopK, GrammarMask, GrammarEnabled,
        Seeds, Offsets, TokenLimits, StepGate, Summary, ArrivalCounts,
        logit_row_stride, logit_step_stride, hist_stride, grammar_stride,
        LOCAL=LOCAL, VOCAB=VOCAB, WIDTH=WIDTH, DRAFTS=DRAFTS, PREFIX=PREFIX,
        BLOCKS=BLOCKS, CAPACITY=CAPACITY, BATCH=BATCH, RUNNING=RUNNING,
        MARKOV=MARKOV, RANK=RANK, FP8=FP8, SAMPLE=SAMPLE, STEP=STEP,
        BLOCK=BLOCK, ROWS_PER_CTA=ROWS_PER_CTA, FUSE_SUMMARY=FUSE_SUMMARY,
        SUMMARY_PAD=SUMMARY_PAD, HAS_CONFIDENCE=HAS_CONFIDENCE,
        HAS_LIMITS=HAS_LIMITS, STAGED=STAGED, PARAMETERS=PARAMETERS,
        HAS_GATE=HAS_GATE, MARKOV_CHUNK=MARKOV_CHUNK,
        EMIT_GPU_FENCE=EMIT_GPU_FENCE,
    )


@triton.jit
def _softmax_records(
    Partials, Summary, StepGate, RawPartials, LogprobRequested, Slots, LiveRows,
    BLOCKS: tl.constexpr, PAD: tl.constexpr,
    HAS_GATE: tl.constexpr = False, HAS_CONFIDENCE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False, WIDTH: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
):
    """Reduce per-tile softmax partials into per-rank 32-word summary rows."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return
    out_idx = tl.program_id(0)
    _reduce_softmax_partials_to_summary(
        Partials, Summary, out_idx,
        BLOCKS=BLOCKS, PAD=PAD, HAS_CONFIDENCE=HAS_CONFIDENCE,
    )
    if HAS_RAW_LSE:
        want_raw = tl.full((), 1, tl.int1)
        if (LogprobRequested is not None) and (Slots is not None):
            r_row = out_idx // WIDTH
            r_slot = tl.load(Slots + r_row).to(tl.int64)
            r_safe = tl.minimum(tl.maximum(r_slot, 0), CAPACITY - 1)
            want_raw = tl.load(LogprobRequested + r_safe) != 0
            if LiveRows is not None:
                want_raw = want_raw & (r_row < tl.load(LiveRows))
        sbase = out_idx.to(tl.int64) * _SUMMARY_WORDS
        if want_raw:
            tiles = tl.arange(0, PAD)
            in_t = tiles < BLOCKS
            rbase = out_idx.to(tl.int64) * 2 * BLOCKS
            rmax_t = tl.load(RawPartials + rbase + tiles, mask=in_t, other=-float("inf"))
            rsum_t = tl.load(RawPartials + rbase + BLOCKS + tiles, mask=in_t, other=0.0)
            r_max = tl.max(rmax_t, axis=0)
            safe = tl.where((r_max == r_max) & (r_max > -float("inf")), r_max, 0.0)
            r_sum = tl.sum(tl.where(in_t & (rmax_t > -float("inf")), rsum_t * tl.exp(rmax_t - safe), 0.0), axis=0)
            tl.store(Summary + sbase + 6, r_max)
            tl.store(Summary + sbase + 7, r_sum)
        else:
            tl.store(Summary + sbase + 6, -float("inf"))
            tl.store(Summary + sbase + 7, 0.0)


@triton.jit
def _reduce_gathered_softmax_record(
    Records, out_idx, WORLD: tl.constexpr, RANK_PAD: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr, HAS_RAW_LSE: tl.constexpr,
):
    """Reduce gathered 32-word rank summaries into global softmax statistics."""
    ranks = tl.arange(0, RANK_PAD)
    in_r = ranks < WORLD
    base = (out_idx.to(tl.int64) * WORLD + ranks) * _SUMMARY_WORDS

    r_max = tl.load(Records + base + 0, mask=in_r, other=-float("inf"))
    r_sum = tl.load(Records + base + 1, mask=in_r, other=0.0)
    r_key = tl.load(Records + base + 2, mask=in_r, other=-float("inf"))
    r_tok = tl.load(Records + base + 3, mask=in_r, other=0.0)
    r_bad = tl.load(Records + base + 4, mask=in_r, other=0.0)

    g_max = tl.max(r_max, axis=0)
    safe_gmax = tl.where((g_max == g_max) & (g_max > -float("inf")), g_max, 0.0)
    valid_r = in_r & (r_max > -float("inf")) & (r_max == r_max)
    scale = tl.where(valid_r, tl.exp(r_max - safe_gmax), 0.0)
    g_sum = tl.sum(r_sum * scale, axis=0)

    g_sum2 = tl.full((), 0.0, tl.float32)
    if HAS_CONFIDENCE:
        r_sum2 = tl.load(Records + base + 5, mask=in_r, other=0.0)
        g_sum2 = tl.sum(r_sum2 * scale * scale, axis=0)

    g_key = tl.max(r_key, axis=0)
    has_key = (g_key == g_key) & (g_key > -float("inf"))
    tie_tok = tl.where(in_r & (r_key == g_key), r_tok, float("inf"))
    g_tok = tl.where(has_key, tl.min(tie_tok, axis=0), 0.0)
    any_bad = tl.sum(tl.where(in_r & (r_bad != 0.0), 1.0, 0.0), axis=0) != 0.0

    raw_lse = tl.full((), 0.0, tl.float32)
    if HAS_RAW_LSE:
        raw_m = tl.load(Records + base + 6, mask=in_r, other=-float("inf"))
        raw_s = tl.load(Records + base + 7, mask=in_r, other=0.0)
        raw_gm = tl.max(raw_m, axis=0)
        raw_safe = tl.where((raw_gm == raw_gm) & (raw_gm > -float("inf")), raw_gm, 0.0)
        raw_gs = tl.sum(tl.where(in_r & (raw_m > -float("inf")), raw_s * tl.exp(raw_m - raw_safe), 0.0), axis=0)
        raw_lse = tl.where((raw_gm > -float("inf")) & (raw_gs > 0.0), raw_gm + tl.log(raw_gs), 0.0)

    return g_max, g_sum, g_sum2, g_tok, any_bad, raw_lse


@triton.jit
def _check_filter_policy(
    Params, TopK, safe, VOCAB: tl.constexpr, PARAMETERS: tl.constexpr,
    REJECT_FILTERS: tl.constexpr,
):
    """Validate sampling filter parameters and optionally reject unprepared filters."""
    top_p = tl.load(Params + safe * PARAMETERS + 1)
    min_p = tl.load(Params + safe * PARAMETERS + 2)
    ok = (top_p >= 0.0) & (top_p <= 1.0) & (min_p >= 0.0) & (min_p <= 1.0)
    if REJECT_FILTERS:
        ok = ok & (top_p == 1.0) & (min_p == 0.0)
        if TopK is not None:
            k = tl.load(TopK + safe)
            ok = ok & ((k <= 0) | (k >= VOCAB))
    return ok


@triton.jit
def _finish_distribution(
    Offset, Scores, Records, Valid, Tokens, TileMasses, Confidence, RawLse,
    Slots, Generations, LiveRows, Generation, Status, Params, TopK,
    TokenLimits, StepGate, SampleIndices, SampleLimits,
    LOCAL: tl.constexpr = 256, VOCAB: tl.constexpr = 256, WIDTH: tl.constexpr = 1,
    STEP: tl.constexpr = 0, WORLD: tl.constexpr = 1, CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1, RUNNING: tl.constexpr = 1, SAMPLE: tl.constexpr = False,
    BLOCK: tl.constexpr = 256, BLOCKS: tl.constexpr = 1, RANK_PAD: tl.constexpr = 1,
    HAS_MASSES: tl.constexpr = False, HAS_CONFIDENCE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False, HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False, HAS_INDICES: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6, REJECT_FILTERS: tl.constexpr = False,
):
    """Normalize local vocabulary scores into probabilities and optional tile masses."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    if SAMPLE:
        row = pid1
        col = STEP
        out_idx = pid1
    else:
        row = pid1 // WIDTH
        col = pid1 % WIDTH
        out_idx = pid1

    logical_idx = row.to(tl.int64) * WIDTH + col
    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        if SAMPLE:
            in_limit = col < (lim - 1)
        else:
            in_limit = col < lim

    phys = logical_idx
    phys_ok = tl.full((), 1, tl.int1)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
        phys_ok = (col < s_lim) & (raw_phys >= 0)
        phys = tl.where(phys_ok, raw_phys, 0)

    g_max, g_sum, g_sum2, g_tok, any_bad, raw_lse = _reduce_gathered_softmax_record(
        Records, out_idx, WORLD=WORLD, RANK_PAD=RANK_PAD,
        HAS_CONFIDENCE=HAS_CONFIDENCE, HAS_RAW_LSE=HAS_RAW_LSE,
    )
    filter_ok = _check_filter_policy(
        Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS,
        REJECT_FILTERS=REJECT_FILTERS,
    )
    temp = tl.load(Params + safe * PARAMETERS + 0)
    temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (g_max == g_max) & (tl.abs(g_max) < float("inf")) & (g_sum == g_sum) & (g_sum > 0.0) & (g_sum < float("inf"))
    row_valid = is_live & in_limit & phys_ok & filter_ok & temp_ok & (~any_bad) & finite

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    if (not HAS_INDICES) | phys_ok:
        score_ptr = Scores + phys * LOCAL + local_col
        score = tl.load(score_ptr, mask=in_vocab, other=-float("inf")).to(tl.float32)
        if row_valid:
            if temp <= 0.0:
                best_i32 = g_tok.to(tl.int32)
                probs = tl.where(in_vocab & (global_tok == best_i32), 1.0, 0.0)
            else:
                safe_sum = tl.where(g_sum > 0.0, g_sum, 1.0)
                probs = tl.where(
                    in_vocab & (score > -float("inf")) & (score == score),
                    tl.math.div_rn(tl.exp(score - g_max), safe_sum),
                    0.0,
                )
        else:
            probs = tl.where(in_vocab & (global_tok == 0), 1.0, 0.0)
        tl.store(score_ptr, probs, mask=in_local)
        if HAS_MASSES:
            tl.store(TileMasses + logical_idx * BLOCKS + tile, tl.sum(probs, axis=0))
    elif HAS_MASSES:
        tl.store(TileMasses + logical_idx * BLOCKS + tile, 0.0)

    if tile == 0:
        tl.store(Valid + logical_idx, row_valid)
        if SAMPLE and (Tokens is not None):
            tl.store(Tokens + logical_idx, tl.where(row_valid, g_tok.to(tl.int64), 0))
        if HAS_CONFIDENCE and (Confidence is not None):
            g_sum_sq = g_sum * g_sum
            conf_val = tl.where(
                row_valid,
                tl.math.div_rn(g_sum2, tl.where(g_sum_sq > 0.0, g_sum_sq, 1.0)),
                0.0,
            )
            tl.store(Confidence + logical_idx, conf_val)
        if HAS_RAW_LSE and (RawLse is not None):
            tl.store(RawLse + logical_idx, tl.where(row_valid, raw_lse, 0.0))


@triton.jit
def _finalize_distribution_stats(
    Offset, Records, NormStats, Valid, Tokens, Confidence, RawLse,
    Slots, Generations, LiveRows, Generation, Status, Params, TopK,
    TokenLimits, StepGate, SampleLimits,
    LOCAL: tl.constexpr = 256, VOCAB: tl.constexpr = 256, WIDTH: tl.constexpr = 1,
    STEP: tl.constexpr = 0, WORLD: tl.constexpr = 1, CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1, RUNNING: tl.constexpr = 1, SAMPLE: tl.constexpr = False,
    RANK_PAD: tl.constexpr = 1, HAS_CONFIDENCE: tl.constexpr = False,
    HAS_RAW_LSE: tl.constexpr = False, HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False, HAS_INDICES: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6, REJECT_FILTERS: tl.constexpr = False,
):
    """Persist deferred normalization statistics without rewriting local score slabs."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    pid0 = tl.program_id(0)
    if SAMPLE:
        row = pid0
        col = STEP
        out_idx = pid0
    else:
        row = pid0 // WIDTH
        col = pid0 % WIDTH
        out_idx = pid0

    logical_idx = row.to(tl.int64) * WIDTH + col
    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        if SAMPLE:
            in_limit = col < (lim - 1)
        else:
            in_limit = col < lim
    if HAS_INDICES:
        in_limit = in_limit & (col < tl.load(SampleLimits + row))

    g_max, g_sum, g_sum2, g_tok, any_bad, raw_lse = _reduce_gathered_softmax_record(
        Records, out_idx, WORLD=WORLD, RANK_PAD=RANK_PAD,
        HAS_CONFIDENCE=HAS_CONFIDENCE, HAS_RAW_LSE=HAS_RAW_LSE,
    )
    filter_ok = _check_filter_policy(
        Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS,
        REJECT_FILTERS=REJECT_FILTERS,
    )
    temp = tl.load(Params + safe * PARAMETERS + 0)
    temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (g_max == g_max) & (tl.abs(g_max) < float("inf")) & (g_sum == g_sum) & (g_sum > 0.0) & (g_sum < float("inf"))
    row_valid = is_live & in_limit & filter_ok & temp_ok & (~any_bad) & finite

    vocab_offset = tl.load(Offset).to(tl.int32)
    rank_id = vocab_offset // LOCAL
    local_end = tl.minimum(VOCAB, vocab_offset + LOCAL)
    lbase = (out_idx.to(tl.int64) * WORLD + rank_id) * _SUMMARY_WORDS
    l_max = tl.load(Records + lbase + 0)
    l_sum = tl.load(Records + lbase + 1)

    if row_valid:
        if temp <= 0.0:
            best_i32 = g_tok.to(tl.int32)
            local_mass = tl.where((best_i32 >= vocab_offset) & (best_i32 < local_end), 1.0, 0.0)
        else:
            local_mass = tl.where(
                (l_max > -float("inf")) & (l_max == l_max),
                tl.math.div_rn(l_sum * tl.exp(l_max - g_max), tl.where(g_sum > 0.0, g_sum, 1.0)),
                0.0,
            )
        ns0 = g_max
        ns1 = g_sum
        ns2 = local_mass
        ns3 = g_tok
    else:
        ns0 = tl.full((), 0.0, tl.float32)
        ns1 = tl.full((), 1.0, tl.float32)
        ns2 = tl.where(vocab_offset == 0, 1.0, 0.0)
        ns3 = tl.full((), 0.0, tl.float32)

    nbase = logical_idx * _NORM_STATS_WORDS
    tl.store(NormStats + nbase + 0, ns0)
    tl.store(NormStats + nbase + 1, ns1)
    tl.store(NormStats + nbase + 2, ns2)
    tl.store(NormStats + nbase + 3, ns3)

    tl.store(Valid + logical_idx, row_valid)
    if SAMPLE and (Tokens is not None):
        tl.store(Tokens + logical_idx, tl.where(row_valid, g_tok.to(tl.int64), 0))
    if HAS_CONFIDENCE and (Confidence is not None):
        g_sum_sq = g_sum * g_sum
        tl.store(
            Confidence + logical_idx,
            tl.where(row_valid, tl.math.div_rn(g_sum2, tl.where(g_sum_sq > 0.0, g_sum_sq, 1.0)), 0.0),
        )
    if HAS_RAW_LSE and (RawLse is not None):
        tl.store(RawLse + logical_idx, tl.where(row_valid, raw_lse, 0.0))


@triton.jit
def _stage_pending_markov(
    Pending, Embedding, Staged,
    Slots, Generations, LiveRows, Generation, Status,
    VOCAB: tl.constexpr = 256, CAPACITY: tl.constexpr = 1, BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1, RANK: tl.constexpr = 64, EMBED_PAD: tl.constexpr = 64,
):
    """Stage step-0 predecessor Markov embeddings from Pending into Staged[0]."""
    row = tl.program_id(0)
    is_live, _ = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    tok = tl.where(is_live, tl.load(Pending + row).to(tl.int64), 0)
    safe_tok = tl.minimum(tl.maximum(tok, 0), VOCAB - 1)
    k = tl.arange(0, EMBED_PAD)
    in_k = k < RANK
    emb = tl.load(Embedding + safe_tok * RANK + k, mask=in_k, other=0.0)
    tl.store(Staged + row.to(tl.int64) * RANK + k, emb, mask=in_k)


@triton.jit
def _extract_and_stage_markov(
    Records, Valid, Tokens, NextTokens, Drafts, Embedding,
    Slots, Generations, LiveRows, Generation, Status,
    Staged, Offset, NormStats, Confidence, Params,
    TokenLimits=None, StepGate=None, TopK=None,
    VOCAB: tl.constexpr = 256, WIDTH: tl.constexpr = 1, STEP: tl.constexpr = 0,
    WORLD: tl.constexpr = 1, CAPACITY: tl.constexpr = 1, BATCH: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1, RANK_PAD: tl.constexpr = 1,
    STAGE_NEXT: tl.constexpr = False, RANK: tl.constexpr = 1,
    EMBED_PAD: tl.constexpr = 1, LOCAL: tl.constexpr = 1,
    WRITE_NORM_STATS: tl.constexpr = False, HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False, HAS_GATE: tl.constexpr = False,
    PARAMETERS: tl.constexpr = 6, REJECT_FILTERS: tl.constexpr = False,
):
    """Extract sampled draft tokens, optional deferred stats, and stage next Markov embedding."""
    if HAS_GATE:
        if tl.load(StepGate) == 0:
            return

    row = tl.program_id(0)
    logical_idx = row.to(tl.int64) * WIDTH + STEP
    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        in_limit = STEP < (tl.load(TokenLimits + row) - 1)

    g_max, g_sum, g_sum2, g_tok, any_bad, _ = _reduce_gathered_softmax_record(
        Records, row, WORLD=WORLD, RANK_PAD=RANK_PAD,
        HAS_CONFIDENCE=HAS_CONFIDENCE, HAS_RAW_LSE=False,
    )
    filter_ok = tl.full((), 1, tl.int1)
    temp_ok = tl.full((), 1, tl.int1)
    temp = tl.full((), 1.0, tl.float32)
    if Params is not None:
        filter_ok = _check_filter_policy(
            Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS,
            REJECT_FILTERS=REJECT_FILTERS,
        )
        temp = tl.load(Params + safe * PARAMETERS + 0)
        temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (g_max == g_max) & (tl.abs(g_max) < float("inf")) & (g_sum == g_sum) & (g_sum > 0.0) & (g_sum < float("inf"))
    row_valid = is_live & in_limit & filter_ok & temp_ok & (~any_bad) & finite
    tok_i64 = tl.where(row_valid, g_tok.to(tl.int64), 0)

    tl.store(Valid + logical_idx, row_valid)
    tl.store(Tokens + logical_idx, tok_i64)
    if HAS_CONFIDENCE and (Confidence is not None):
        g_sum_sq = g_sum * g_sum
        tl.store(
            Confidence + logical_idx,
            tl.where(row_valid, tl.math.div_rn(g_sum2, tl.where(g_sum_sq > 0.0, g_sum_sq, 1.0)), 0.0),
        )

    if WRITE_NORM_STATS:
        vocab_offset = tl.load(Offset).to(tl.int32)
        rank_id = vocab_offset // LOCAL
        local_end = tl.minimum(VOCAB, vocab_offset + LOCAL)
        lbase = (row.to(tl.int64) * WORLD + rank_id) * _SUMMARY_WORDS
        l_max = tl.load(Records + lbase + 0)
        l_sum = tl.load(Records + lbase + 1)
        if row_valid:
            if temp <= 0.0:
                best_i32 = g_tok.to(tl.int32)
                local_mass = tl.where((best_i32 >= vocab_offset) & (best_i32 < local_end), 1.0, 0.0)
            else:
                local_mass = tl.where(
                    (l_max > -float("inf")) & (l_max == l_max),
                    tl.math.div_rn(l_sum * tl.exp(l_max - g_max), tl.where(g_sum > 0.0, g_sum, 1.0)),
                    0.0,
                )
            ns0, ns1, ns2, ns3 = g_max, g_sum, local_mass, g_tok
        else:
            ns0 = tl.full((), 0.0, tl.float32)
            ns1 = tl.full((), 1.0, tl.float32)
            ns2 = tl.where(vocab_offset == 0, 1.0, 0.0)
            ns3 = tl.full((), 0.0, tl.float32)
        nbase = logical_idx * _NORM_STATS_WORDS
        tl.store(NormStats + nbase + 0, ns0)
        tl.store(NormStats + nbase + 1, ns1)
        tl.store(NormStats + nbase + 2, ns2)
        tl.store(NormStats + nbase + 3, ns3)

    if STAGE_NEXT:
        k = tl.arange(0, EMBED_PAD)
        in_k = k < RANK
        safe_tok = tl.minimum(tl.maximum(tok_i64, 0), VOCAB - 1)
        emb = tl.load(Embedding + safe_tok * RANK + k, mask=in_k, other=0.0)
        tl.store(Staged + ((STEP + 1) * BATCH + row).to(tl.int64) * RANK + k, emb, mask=in_k)


@triton.jit
def _finish_distribution_batched(
    Offset, Scores, GatheredSteps, Valid, Tokens, TileMasses, Confidence, RawLse,
    Slots, Generations, LiveRows, Generation, Status, Params, TokenLimits, active_steps,
    StepGates=None, TopK=None,
    LOCAL: tl.constexpr = 256, WIDTH: tl.constexpr = 1, WORLD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1, BATCH: tl.constexpr = 1, RUNNING: tl.constexpr = 1,
    BLOCK: tl.constexpr = 256, BLOCKS: tl.constexpr = 1, RANK_PAD: tl.constexpr = 1,
    HAS_MASSES: tl.constexpr = False, HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False, PARAMETERS: tl.constexpr = 6,
    VOCAB: tl.constexpr = 0, HAS_GATE: tl.constexpr = False,
    REJECT_FILTERS: tl.constexpr = False,
):
    """Normalize all proposal steps in one batched pass from per-step gathered records."""
    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    step = pid1 // BATCH
    row = pid1 % BATCH
    if HAS_GATE:
        if tl.load(StepGates + step * 4) == 0:
            return
    logical_idx = row.to(tl.int64) * WIDTH + step

    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )
    in_limit = tl.full((), 1, tl.int1)
    if HAS_LIMITS:
        in_limit = step < (tl.load(TokenLimits + row) - 1)
    if active_steps > 0:
        in_limit = in_limit & (step < active_steps)

    rec_idx = step.to(tl.int64) * BATCH + row
    g_max, g_sum, g_sum2, g_tok, any_bad, _ = _reduce_gathered_softmax_record(
        GatheredSteps, rec_idx, WORLD=WORLD, RANK_PAD=RANK_PAD,
        HAS_CONFIDENCE=HAS_CONFIDENCE, HAS_RAW_LSE=False,
    )
    filter_ok = _check_filter_policy(
        Params, TopK, safe, VOCAB=VOCAB, PARAMETERS=PARAMETERS,
        REJECT_FILTERS=REJECT_FILTERS,
    )
    temp = tl.load(Params + safe * PARAMETERS + 0)
    temp_ok = (temp == temp) & (tl.abs(temp) < float("inf"))
    finite = (g_max == g_max) & (tl.abs(g_max) < float("inf")) & (g_sum == g_sum) & (g_sum > 0.0) & (g_sum < float("inf"))
    row_valid = is_live & in_limit & filter_ok & temp_ok & (~any_bad) & finite

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local if VOCAB <= 0 else (in_local & (global_tok < VOCAB))

    score_ptr = Scores + logical_idx * LOCAL + local_col
    score = tl.load(score_ptr, mask=in_vocab, other=-float("inf")).to(tl.float32)
    if row_valid:
        if temp <= 0.0:
            best_i32 = g_tok.to(tl.int32)
            probs = tl.where(in_vocab & (global_tok == best_i32), 1.0, 0.0)
        else:
            safe_sum = tl.where(g_sum > 0.0, g_sum, 1.0)
            probs = tl.where(
                in_vocab & (score > -float("inf")) & (score == score),
                tl.math.div_rn(tl.exp(score - g_max), safe_sum),
                0.0,
            )
    else:
        probs = tl.where(in_vocab & (global_tok == 0), 1.0, 0.0)
    tl.store(score_ptr, probs, mask=in_local)
    if HAS_MASSES:
        tl.store(TileMasses + logical_idx * BLOCKS + tile, tl.sum(probs, axis=0))

    if tile == 0:
        tl.store(Valid + logical_idx, row_valid)
        if Tokens is not None:
            tl.store(Tokens + logical_idx, tl.where(row_valid, g_tok.to(tl.int64), 0))
        if HAS_CONFIDENCE and (Confidence is not None):
            g_sum_sq = g_sum * g_sum
            tl.store(
                Confidence + logical_idx,
                tl.where(row_valid, tl.math.div_rn(g_sum2, tl.where(g_sum_sq > 0.0, g_sum_sq, 1.0)), 0.0),
            )


@triton.jit
def _distribution_masses(
    TargetProbs, DraftProbs, Partials, TokenLimits,
    SampleIndices=None, SampleLimits=None,
    LOCAL: tl.constexpr = 256, WIDTH: tl.constexpr = 1, BLOCKS: tl.constexpr = 1, BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False, HAS_INDICES: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    """Accumulate per-tile probability masses for target and draft shards."""
    tile = tl.program_id(0)
    pid1 = tl.program_id(1)
    row = pid1 // WIDTH
    pos = pid1 % WIDTH

    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    in_local = local_col < LOCAL

    p_active = tl.full((), 1, tl.int1)
    q_active = pos < (WIDTH - 1)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)
        p_active = p_active & (pos < lim)
        q_active = q_active & (pos < lim - 1)

    phys = pid1.to(tl.int64)
    if HAS_INDICES:
        s_lim = tl.load(SampleLimits + row)
        raw_phys = tl.load(SampleIndices + pid1).to(tl.int64)
        p_active = p_active & (pos < s_lim) & (raw_phys >= 0)
        q_active = q_active & (pos < s_lim - 1)
        phys = tl.where(p_active, raw_phys, 0)

    p_mass = tl.full((), 0.0, tl.float32)
    if p_active:
        pv = tl.load(TargetProbs + phys * LOCAL + local_col, mask=in_local, other=0.0).to(tl.float32)
        p_mass = tl.sum(pv, axis=0)

    q_mass = tl.full((), 0.0, tl.float32)
    if (not POINT_MASS_PROPOSAL) and (WIDTH > 1):
        if q_active:
            q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
            qv = tl.load(DraftProbs + q_idx * LOCAL + local_col, mask=in_local, other=0.0).to(tl.float32)
            q_mass = tl.sum(qv, axis=0)

    base = pid1.to(tl.int64) * 3 * BLOCKS + tile
    tl.store(Partials + base + 0 * BLOCKS, p_mass)
    tl.store(Partials + base + 1 * BLOCKS, q_mass)
    tl.store(Partials + base + 2 * BLOCKS, 0.0)


@triton.jit
def _selected_records(
    Offset, TargetProbs, DraftProbs, Drafts, Partials,
    TargetTileMasses, DraftTileMasses, Selected,
    TokenLimits, SampleIndices, SampleLimits,
    LOCAL: tl.constexpr, WIDTH: tl.constexpr, BLOCKS: tl.constexpr,
    PAD: tl.constexpr, WORDS: tl.constexpr,
    PRECOMPUTED_MASSES: tl.constexpr = False, HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False, POINT_MASS_PROPOSAL: tl.constexpr = False,
    VOCAB: tl.constexpr = 0,
):
    """Pack per-rank selected draft probabilities and local shard masses into four planes."""
    row = tl.program_id(0)
    plane: tl.constexpr = WORDS // 4
    vocab_offset = tl.load(Offset).to(tl.int32)
    local_end = vocab_offset + LOCAL if VOCAB <= 0 else tl.minimum(VOCAB, vocab_offset + LOCAL)

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.minimum(tl.maximum(tl.load(TokenLimits + row), 0), WIDTH)
    if HAS_INDICES:
        lim = tl.minimum(lim, tl.maximum(tl.load(SampleLimits + row), 0))

    sbase = row.to(tl.int64) * WORDS
    z = tl.arange(0, WORDS)
    tl.store(Selected + sbase + z, tl.zeros((WORDS,), dtype=tl.float32))

    tiles = tl.arange(0, PAD)
    in_t = tiles < BLOCKS

    for pos in tl.static_range(WIDTH):
        p_active = pos < lim
        q_active = (pos < WIDTH - 1) & (pos < lim - 1)
        logical_idx = row.to(tl.int64) * WIDTH + pos
        phys = logical_idx
        if HAS_INDICES:
            raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
            p_active = p_active & (raw_phys >= 0)
            phys = tl.where(p_active, raw_phys, 0)

        p_mass = tl.full((), 0.0, tl.float32)
        if p_active:
            if PRECOMPUTED_MASSES:
                p_mass = tl.sum(tl.load(TargetTileMasses + logical_idx * BLOCKS + tiles, mask=in_t, other=0.0), axis=0)
            else:
                p_mass = tl.sum(tl.load(Partials + logical_idx * 3 * BLOCKS + tiles, mask=in_t, other=0.0), axis=0)
        tl.store(Selected + sbase + 2 * plane + pos, p_mass)

        if pos < WIDTH - 1:
            p_sel = tl.full((), 0.0, tl.float32)
            q_sel = tl.full((), 0.0, tl.float32)
            q_mass = tl.full((), 0.0, tl.float32)
            if q_active:
                draft_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos).to(tl.int32)
                in_shard = (draft_tok >= vocab_offset) & (draft_tok < local_end)
                local_tok = tl.where(in_shard, draft_tok - vocab_offset, 0)
                if in_shard & p_active:
                    p_sel = tl.load(TargetProbs + phys * LOCAL + local_tok).to(tl.float32)
                if POINT_MASS_PROPOSAL:
                    q_sel = tl.where(in_shard, 1.0, 0.0)
                    q_mass = tl.where(in_shard, 1.0, 0.0)
                else:
                    q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                    if in_shard:
                        q_sel = tl.load(DraftProbs + q_idx * LOCAL + local_tok).to(tl.float32)
                    if PRECOMPUTED_MASSES:
                        q_mass = tl.sum(tl.load(DraftTileMasses + q_idx * BLOCKS + tiles, mask=in_t, other=0.0), axis=0)
                    else:
                        q_mass = tl.sum(tl.load(Partials + (logical_idx * 3 + 1) * BLOCKS + tiles, mask=in_t, other=0.0), axis=0)
            tl.store(Selected + sbase + 0 * plane + pos, p_sel)
            tl.store(Selected + sbase + 1 * plane + pos, q_sel)
            tl.store(Selected + sbase + 3 * plane + pos, q_mass)


@triton.jit
def _selected_records_deferred(
    Offset, TargetScores, DraftScores, Drafts,
    TargetNormStats, DraftNormStats, TargetValid, DraftValid,
    Params, Slots, Selected, TokenLimits, SampleIndices, SampleLimits,
    CAPACITY: tl.constexpr, LOCAL: tl.constexpr, WIDTH: tl.constexpr, WORDS: tl.constexpr,
    PARAMETERS: tl.constexpr = 6, HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False, POINT_MASS_PROPOSAL: tl.constexpr = False,
    VOCAB: tl.constexpr = 0,
):
    """Pack per-rank selected probabilities and shard masses from deferred score slabs."""
    row = tl.program_id(0)
    plane: tl.constexpr = WORDS // 4
    vocab_offset = tl.load(Offset).to(tl.int32)
    local_end = vocab_offset + LOCAL if VOCAB <= 0 else tl.minimum(VOCAB, vocab_offset + LOCAL)

    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    temp = tl.load(Params + safe * PARAMETERS + 0)
    greedy = temp <= 0.0

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.minimum(tl.maximum(tl.load(TokenLimits + row), 0), WIDTH)
    if HAS_INDICES:
        lim = tl.minimum(lim, tl.maximum(tl.load(SampleLimits + row), 0))

    sbase = row.to(tl.int64) * WORDS
    z = tl.arange(0, WORDS)
    tl.store(Selected + sbase + z, tl.zeros((WORDS,), dtype=tl.float32))

    for pos in tl.static_range(WIDTH):
        p_active = pos < lim
        q_active = (pos < WIDTH - 1) & (pos < lim - 1)
        logical_idx = row.to(tl.int64) * WIDTH + pos
        phys = logical_idx
        if HAS_INDICES:
            raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
            p_active = p_active & (raw_phys >= 0)
            phys = tl.where(p_active, raw_phys, 0)

        p_valid = tl.load(TargetValid + logical_idx) != 0
        p_nbase = logical_idx * _NORM_STATS_WORDS
        p_origin = tl.load(TargetNormStats + p_nbase + 0)
        p_sum = tl.load(TargetNormStats + p_nbase + 1)
        p_mass_val = tl.load(TargetNormStats + p_nbase + 2)
        p_winner = tl.load(TargetNormStats + p_nbase + 3).to(tl.int32)

        tl.store(Selected + sbase + 2 * plane + pos, tl.where(p_active, p_mass_val, 0.0))

        if pos < WIDTH - 1:
            p_sel = tl.full((), 0.0, tl.float32)
            q_sel = tl.full((), 0.0, tl.float32)
            q_mass = tl.full((), 0.0, tl.float32)
            if q_active:
                draft_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos).to(tl.int32)
                in_shard = (draft_tok >= vocab_offset) & (draft_tok < local_end)
                local_tok = tl.where(in_shard, draft_tok - vocab_offset, 0)
                if in_shard & p_active:
                    if not p_valid:
                        p_sel = tl.where(draft_tok == 0, 1.0, 0.0)
                    elif greedy:
                        p_sel = tl.where(draft_tok == p_winner, 1.0, 0.0)
                    else:
                        ps = tl.load(TargetScores + phys * LOCAL + local_tok).to(tl.float32)
                        p_sel = tl.where(
                            (ps > -float("inf")) & (ps == ps),
                            tl.math.div_rn(tl.exp(ps - p_origin), tl.where(p_sum > 0.0, p_sum, 1.0)),
                            0.0,
                        )

                if POINT_MASS_PROPOSAL:
                    q_sel = tl.where(in_shard, 1.0, 0.0)
                    q_mass = tl.where(in_shard, 1.0, 0.0)
                else:
                    q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                    q_valid = tl.load(DraftValid + q_idx) != 0
                    q_nbase = q_idx * _NORM_STATS_WORDS
                    q_origin = tl.load(DraftNormStats + q_nbase + 0)
                    q_sum = tl.load(DraftNormStats + q_nbase + 1)
                    q_mass = tl.load(DraftNormStats + q_nbase + 2)
                    q_winner = tl.load(DraftNormStats + q_nbase + 3).to(tl.int32)
                    if in_shard:
                        if not q_valid:
                            q_sel = tl.where(draft_tok == 0, 1.0, 0.0)
                        elif greedy:
                            q_sel = tl.where(draft_tok == q_winner, 1.0, 0.0)
                        else:
                            qs = tl.load(DraftScores + q_idx * LOCAL + local_tok).to(tl.float32)
                            q_sel = tl.where(
                                (qs > -float("inf")) & (qs == qs),
                                tl.math.div_rn(tl.exp(qs - q_origin), tl.where(q_sum > 0.0, q_sum, 1.0)),
                                0.0,
                            )

            tl.store(Selected + sbase + 0 * plane + pos, p_sel)
            tl.store(Selected + sbase + 1 * plane + pos, q_sel)
            tl.store(Selected + sbase + 3 * plane + pos, q_mass)


@triton.jit
def _compute_prefix_ratio(
    Selected, row, target_pos,
    WORLD: tl.constexpr, RANK_PAD: tl.constexpr, WORDS: tl.constexpr,
    MAX_POS: tl.constexpr,
):
    """Compute Sun et al. cumulative acceptance prefix ratio at target_pos."""
    plane: tl.constexpr = WORDS // 4
    ranks = tl.arange(0, RANK_PAD)
    in_r = ranks < WORLD
    log_prefix = tl.full((), 0.0, tl.float32)
    for s in tl.static_range(MAX_POS):
        if s < target_pos:
            rbase = (row.to(tl.int64) * WORLD + ranks) * WORDS
            p_s = tl.sum(tl.load(Selected + rbase + 0 * plane + s, mask=in_r, other=0.0), axis=0)
            q_s = tl.sum(tl.load(Selected + rbase + 1 * plane + s, mask=in_r, other=0.0), axis=0)
            valid_ratio = (p_s > 0.0) & (q_s > 0.0)
            step_log = tl.where(valid_ratio, tl.log(tl.where(valid_ratio, p_s, 1.0)) - tl.log(tl.where(valid_ratio, q_s, 1.0)), -float("inf"))
            log_prefix = tl.where((log_prefix > -float("inf")) & valid_ratio, tl.minimum(log_prefix + step_log, 0.0), -float("inf"))
    return tl.where(log_prefix > -float("inf"), tl.exp(log_prefix), 0.0)


@triton.jit
def _correction_tiles(
    Offset, TargetProbs, DraftProbs, Selected, Partials, TokenLimits,
    Seeds, RngGeneration, RngOffset, Slots, Generations,
    SampleIndices, SampleLimits, Drafts=None,
    CAPACITY: tl.constexpr = 1, LOCAL: tl.constexpr = 256, VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1, POS_PAD: tl.constexpr = 1, WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1, BLOCKS: tl.constexpr = 1, BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False, HAS_INDICES: tl.constexpr = False,
    WORDS: tl.constexpr = 32, POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    """Score residual correction tiles max(0, prefix * p - q) with Philox Gumbel-Max."""
    tile = tl.program_id(0)
    row = tl.program_id(1)
    pos_group = tl.program_id(2)

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.minimum(tl.maximum(tl.load(TokenLimits + row), 0), WIDTH)
    if HAS_INDICES:
        lim = tl.minimum(lim, tl.maximum(tl.load(SampleLimits + row), 0))

    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    seed = tl.load(Seeds + safe).to(tl.int64) ^ _TARGET_DOMAIN
    same_gen = tl.load(RngGeneration + safe) == tl.load(Generations + row)
    base_off = tl.where(same_gen, tl.load(RngOffset + safe).to(tl.uint64), tl.full((), 0, tl.uint64))

    for dp in tl.static_range(POS_PAD):
        pos = pos_group * POS_PAD + dp
        if pos < WIDTH:
            logical_idx = row.to(tl.int64) * WIDTH + pos
            pbase = logical_idx * 3 * BLOCKS + tile
            active = pos < lim
            phys = logical_idx
            if HAS_INDICES:
                raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
                active = active & (raw_phys >= 0)
                phys = tl.where(active, raw_phys, 0)

            if not active:
                tl.store(Partials + pbase + 0 * BLOCKS, 0.0)
                tl.store(Partials + pbase + 1 * BLOCKS, -float("inf"))
                tl.store(Partials + pbase + 2 * BLOCKS, 0.0)
            else:
                p_val = tl.load(TargetProbs + phys * LOCAL + local_col, mask=in_vocab, other=0.0).to(tl.float32)
                if WIDTH == 1:
                    corr = tl.where(in_vocab & (p_val > 0.0), p_val, 0.0)
                else:
                    if pos == lim - 1:
                        corr = tl.where(in_vocab & (p_val > 0.0), p_val, 0.0)
                    else:
                        prefix = _compute_prefix_ratio(
                            Selected, row, pos,
                            WORLD=WORLD, RANK_PAD=RANK_PAD, WORDS=WORDS, MAX_POS=WIDTH - 1,
                        )
                        if POINT_MASS_PROPOSAL:
                            d_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos).to(tl.int32)
                            q_val = tl.where(in_vocab & (global_tok == d_tok), 1.0, 0.0)
                        else:
                            q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                            q_val = tl.load(DraftProbs + q_idx * LOCAL + local_col, mask=in_vocab, other=0.0).to(tl.float32)
                        corr = tl.maximum(prefix * p_val - q_val, 0.0)
                        corr = tl.where(in_vocab, corr, 0.0)

                tile_mass = tl.sum(corr, axis=0)
                pos_mask = in_vocab & (corr > 0.0)
                if tl.max(pos_mask.to(tl.int32), axis=0) != 0:
                    draw = base_off + pos
                    gumbel = _philox_gumbel_f32(
                        seed, draw.to(tl.uint32), (draw >> 32).to(tl.uint32),
                        global_tok.to(tl.uint32), tl.full((), 1, tl.uint32),
                    )
                    key = tl.where(pos_mask, tl.log(tl.where(pos_mask, corr, 1.0)) + gumbel, -float("inf"))
                    best_key = tl.max(key, axis=0)
                    best_tok_i32 = tl.min(tl.where(pos_mask & (key == best_key), global_tok, VOCAB), axis=0)
                    best_tok = best_tok_i32.to(tl.float32)
                else:
                    best_key = tl.full((), -float("inf"), tl.float32)
                    best_tok = tl.full((), 0.0, tl.float32)

                tl.store(Partials + pbase + 0 * BLOCKS, tile_mass)
                tl.store(Partials + pbase + 1 * BLOCKS, best_key)
                tl.store(Partials + pbase + 2 * BLOCKS, best_tok)


@triton.jit
def _correction_tiles_deferred(
    Offset, TargetScores, DraftScores, TargetNormStats, DraftNormStats,
    TargetValid, DraftValid, Params, Selected, Partials, TokenLimits,
    Seeds, RngGeneration, RngOffset, Slots, Generations,
    SampleIndices, SampleLimits, LiveRows, Drafts=None,
    CAPACITY: tl.constexpr = 1, LOCAL: tl.constexpr = 256, VOCAB: tl.constexpr = 256,
    WIDTH: tl.constexpr = 1, POS_PAD: tl.constexpr = 1, WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1, BLOCKS: tl.constexpr = 1, BLOCK: tl.constexpr = 256,
    HAS_LIMITS: tl.constexpr = False, HAS_INDICES: tl.constexpr = False,
    WORDS: tl.constexpr = 32, PARAMETERS: tl.constexpr = 6,
    BATCH: tl.constexpr = 1, HAS_LIVE_ROWS: tl.constexpr = False,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
):
    """Score residual correction tiles directly from deferred unnormalized score slabs."""
    tile = tl.program_id(0)
    row = tl.program_id(1)
    pos_group = tl.program_id(2)

    vocab_offset = tl.load(Offset).to(tl.int32)
    local_col = tile * BLOCK + tl.arange(0, BLOCK)
    global_tok = vocab_offset + local_col
    in_local = local_col < LOCAL
    in_vocab = in_local & (global_tok < VOCAB)

    row_live = tl.full((), 1, tl.int1)
    if HAS_LIVE_ROWS:
        row_live = row < tl.load(LiveRows)

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.minimum(tl.maximum(tl.load(TokenLimits + row), 0), WIDTH)
    if HAS_INDICES:
        lim = tl.minimum(lim, tl.maximum(tl.load(SampleLimits + row), 0))

    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    temp = tl.load(Params + safe * PARAMETERS + 0)
    greedy = temp <= 0.0

    seed = tl.load(Seeds + safe).to(tl.int64) ^ _TARGET_DOMAIN
    same_gen = tl.load(RngGeneration + safe) == tl.load(Generations + row)
    base_off = tl.where(same_gen, tl.load(RngOffset + safe).to(tl.uint64), tl.full((), 0, tl.uint64))

    for dp in tl.static_range(POS_PAD):
        pos = pos_group * POS_PAD + dp
        if pos < WIDTH:
            logical_idx = row.to(tl.int64) * WIDTH + pos
            pbase = logical_idx * 3 * BLOCKS + tile
            active = row_live & (pos < lim)
            phys = logical_idx
            if HAS_INDICES:
                raw_phys = tl.load(SampleIndices + logical_idx).to(tl.int64)
                active = active & (raw_phys >= 0)
                phys = tl.where(active, raw_phys, 0)

            if not active:
                tl.store(Partials + pbase + 0 * BLOCKS, 0.0)
                tl.store(Partials + pbase + 1 * BLOCKS, -float("inf"))
                tl.store(Partials + pbase + 2 * BLOCKS, 0.0)
            else:
                p_valid = tl.load(TargetValid + logical_idx) != 0
                p_nbase = logical_idx * _NORM_STATS_WORDS
                p_origin = tl.load(TargetNormStats + p_nbase + 0)
                p_sum = tl.load(TargetNormStats + p_nbase + 1)
                p_winner = tl.load(TargetNormStats + p_nbase + 3).to(tl.int32)

                if not p_valid:
                    p_val = tl.where(in_vocab & (global_tok == 0), 1.0, 0.0)
                elif greedy:
                    p_val = tl.where(in_vocab & (global_tok == p_winner), 1.0, 0.0)
                else:
                    ps = tl.load(TargetScores + phys * LOCAL + local_col, mask=in_vocab, other=-float("inf")).to(tl.float32)
                    p_val = tl.where(
                        in_vocab & (ps > -float("inf")) & (ps == ps),
                        tl.math.div_rn(tl.exp(ps - p_origin), tl.where(p_sum > 0.0, p_sum, 1.0)),
                        0.0,
                    )

                if WIDTH == 1:
                    corr = tl.where(in_vocab & (p_val > 0.0), p_val, 0.0)
                else:
                    if pos == lim - 1:
                        corr = tl.where(in_vocab & (p_val > 0.0), p_val, 0.0)
                    else:
                        prefix = _compute_prefix_ratio(
                            Selected, row, pos,
                            WORLD=WORLD, RANK_PAD=RANK_PAD, WORDS=WORDS, MAX_POS=WIDTH - 1,
                        )
                        if POINT_MASS_PROPOSAL:
                            d_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos).to(tl.int32)
                            q_val = tl.where(in_vocab & (global_tok == d_tok), 1.0, 0.0)
                        else:
                            q_idx = row.to(tl.int64) * (WIDTH - 1) + pos
                            q_valid = tl.load(DraftValid + q_idx) != 0
                            q_nbase = q_idx * _NORM_STATS_WORDS
                            q_origin = tl.load(DraftNormStats + q_nbase + 0)
                            q_sum = tl.load(DraftNormStats + q_nbase + 1)
                            q_winner = tl.load(DraftNormStats + q_nbase + 3).to(tl.int32)
                            if not q_valid:
                                q_val = tl.where(in_vocab & (global_tok == 0), 1.0, 0.0)
                            elif greedy:
                                q_val = tl.where(in_vocab & (global_tok == q_winner), 1.0, 0.0)
                            else:
                                qs = tl.load(DraftScores + q_idx * LOCAL + local_col, mask=in_vocab, other=-float("inf")).to(tl.float32)
                                q_val = tl.where(
                                    in_vocab & (qs > -float("inf")) & (qs == qs),
                                    tl.math.div_rn(tl.exp(qs - q_origin), tl.where(q_sum > 0.0, q_sum, 1.0)),
                                    0.0,
                                )
                        corr = tl.maximum(prefix * p_val - q_val, 0.0)
                        corr = tl.where(in_vocab, corr, 0.0)

                tile_mass = tl.sum(corr, axis=0)
                pos_mask = in_vocab & (corr > 0.0)
                if tl.max(pos_mask.to(tl.int32), axis=0) != 0:
                    if greedy:
                        best_key = tl.full((), 0.0, tl.float32)
                        best_tok_i32 = tl.min(tl.where(pos_mask, global_tok, VOCAB), axis=0)
                        best_tok = best_tok_i32.to(tl.float32)
                    else:
                        draw = base_off + pos
                        gumbel = _philox_gumbel_f32(
                            seed, draw.to(tl.uint32), (draw >> 32).to(tl.uint32),
                            global_tok.to(tl.uint32), tl.full((), 1, tl.uint32),
                        )
                        key = tl.where(pos_mask, tl.log(tl.where(pos_mask, corr, 1.0)) + gumbel, -float("inf"))
                        best_key = tl.max(key, axis=0)
                        best_tok_i32 = tl.min(tl.where(pos_mask & (key == best_key), global_tok, VOCAB), axis=0)
                        best_tok = best_tok_i32.to(tl.float32)
                else:
                    best_key = tl.full((), -float("inf"), tl.float32)
                    best_tok = tl.full((), 0.0, tl.float32)

                tl.store(Partials + pbase + 0 * BLOCKS, tile_mass)
                tl.store(Partials + pbase + 1 * BLOCKS, best_key)
                tl.store(Partials + pbase + 2 * BLOCKS, best_tok)


@triton.jit
def _correction_records(
    Partials, Summary,
    BLOCKS: tl.constexpr, PAD: tl.constexpr, WORDS: tl.constexpr = 32,
):
    """Reduce per-tile correction masses and Gumbel-Max winners into per-rank summaries."""
    idx = tl.program_id(0)
    tiles = tl.arange(0, PAD)
    in_t = tiles < BLOCKS
    pbase = idx.to(tl.int64) * 3 * BLOCKS

    t_mass = tl.load(Partials + pbase + 0 * BLOCKS + tiles, mask=in_t, other=0.0)
    t_key = tl.load(Partials + pbase + 1 * BLOCKS + tiles, mask=in_t, other=-float("inf"))
    t_tok = tl.load(Partials + pbase + 2 * BLOCKS + tiles, mask=in_t, other=0.0)

    r_mass = tl.sum(t_mass, axis=0)
    r_key = tl.max(t_key, axis=0)
    has_key = (r_key == r_key) & (r_key > -float("inf"))
    tie_tok = tl.where(in_t & (t_key == r_key), t_tok, float("inf"))
    r_tok = tl.where(has_key, tl.min(tie_tok, axis=0), 0.0)

    sbase = idx.to(tl.int64) * WORDS
    z = tl.arange(0, WORDS)
    tl.store(Summary + sbase + z, tl.zeros((WORDS,), dtype=tl.float32))
    tl.store(Summary + sbase + 0, r_mass)
    tl.store(Summary + sbase + 1, r_key)
    tl.store(Summary + sbase + 2, r_tok)


@triton.jit
def _complete_block(
    Selected, Residual, Drafts, DraftValid, TargetValid, TokenLimits,
    Slots, Generations, LiveRows, Generation, Status,
    Seeds, RngGeneration, RngOffset,
    OutTokenIds, OutProposed, OutAccepted, OutOffered, OutValid, OutRngInc, OutSurvival,
    SampleLimits=None,
    WIDTH: tl.constexpr = 1, WORLD: tl.constexpr = 1, RANK_PAD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1, BATCH: tl.constexpr = 1, VOCAB: tl.constexpr = 256,
    RUNNING: tl.constexpr = 1, RESERVATION: tl.constexpr = 4,
    HAS_LIMITS: tl.constexpr = False, WORDS: tl.constexpr = 32,
    SURVIVAL: tl.constexpr = 0, POSITIONS: tl.constexpr = 1,
    POINT_MASS_PROPOSAL: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
):
    """Execute backward block verification (Sun et al., 2024) and emit accepted tokens."""
    row = tl.program_id(0)
    plane: tl.constexpr = WORDS // 4
    ranks = tl.arange(0, RANK_PAD)
    in_r = ranks < WORLD

    is_live, safe = _row_live_state(
        Slots, Generations, LiveRows, Generation, Status, row,
        CAPACITY=CAPACITY, BATCH=BATCH, RUNNING_STATE=RUNNING,
    )

    lim = tl.full((), WIDTH, tl.int32)
    if HAS_LIMITS:
        lim = tl.load(TokenLimits + row)

    lim_valid = (lim >= 1) & (lim <= WIDTH)
    if HAS_INDICES:
        lim_valid = lim_valid & (tl.load(SampleLimits + row) >= lim)
    safe_lim = tl.where(lim_valid, lim, 0)
    offered = tl.maximum(safe_lim - 1, 0)

    # Validate probability masses and validity flags for all active positions.
    dist_ok = is_live & lim_valid
    sel_rbase = (row.to(tl.int64) * WORLD + ranks) * WORDS

    for pos in tl.static_range(WIDTH):
        if pos < safe_lim:
            p_mass = tl.sum(tl.load(Selected + sel_rbase + 2 * plane + pos, mask=in_r, other=0.0), axis=0)
            t_ok = tl.load(TargetValid + row.to(tl.int64) * WIDTH + pos) != 0
            pm_ok = (p_mass == p_mass) & (tl.abs(p_mass - 1.0) <= 1e-3)
            dist_ok = dist_ok & t_ok & pm_ok
        if pos < WIDTH - 1:
            if pos < offered:
                d_tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos)
                d_ok = (tl.load(DraftValid + row.to(tl.int64) * (WIDTH - 1) + pos) != 0) & (d_tok >= 0) & (d_tok < VOCAB)
                q_mass = tl.sum(tl.load(Selected + sel_rbase + 3 * plane + pos, mask=in_r, other=0.0), axis=0)
                qm_ok = (q_mass == q_mass) & (tl.abs(q_mass - 1.0) <= 1e-3)
                dist_ok = dist_ok & d_ok & qm_ok

    if not dist_ok:
        tl.store(OutValid + row, tl.full((), 0, tl.int1))
        tl.store(OutProposed + row, 0)
        tl.store(OutAccepted + row, 0)
        tl.store(OutOffered + row, 0)
        tl.store(OutRngInc + row, 0)
        for pos in tl.static_range(WIDTH):
            tl.store(OutTokenIds + row.to(tl.int64) * WIDTH + pos, -1)
        if SURVIVAL > 0:
            for s in tl.static_range(SURVIVAL):
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s, -1.0)
        return

    seed = tl.load(Seeds + safe).to(tl.int64) ^ _TARGET_DOMAIN
    same_gen = tl.load(RngGeneration + safe) == tl.load(Generations + row)
    base_off = tl.where(same_gen, tl.load(RngOffset + safe).to(tl.uint64), tl.full((), 0, tl.uint64))

    # Forward pass: compute cumulative prefix ratios after each draft position s = 0 .. offered - 1.
    # Store per-position prefix ratios in a vector indexed via masked sum.
    pos_idx = tl.arange(0, POSITIONS)
    prefix_vec = tl.zeros((POSITIONS,), dtype=tl.float32)
    log_prefix = tl.full((), 0.0, tl.float32)
    for s in tl.static_range(WIDTH - 1):
        if s < offered:
            p_s = tl.sum(tl.load(Selected + sel_rbase + 0 * plane + s, mask=in_r, other=0.0), axis=0)
            q_s = tl.sum(tl.load(Selected + sel_rbase + 1 * plane + s, mask=in_r, other=0.0), axis=0)
            valid_ratio = (p_s > 0.0) & (q_s > 0.0)
            step_log = tl.where(
                valid_ratio,
                tl.log(tl.where(valid_ratio, p_s, 1.0)) - tl.log(tl.where(valid_ratio, q_s, 1.0)),
                -float("inf"),
            )
            log_prefix = tl.where(
                (log_prefix > -float("inf")) & valid_ratio,
                tl.minimum(log_prefix + step_log, 0.0),
                -float("inf"),
            )
            pref_s = tl.where(log_prefix > -float("inf"), tl.exp(log_prefix), 0.0)
            prefix_vec = tl.where(pos_idx == s, pref_s, prefix_vec)

    # Backward pass: evaluate block hazards h[s], survival probabilities, and largest accepted prefix.
    accepted = tl.full((), 0, tl.int32)
    suffix_survival = tl.full((), 0.0, tl.float32)
    if SURVIVAL > 0:
        for clr_s in tl.static_range(SURVIVAL):
            if clr_s >= offered:
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + clr_s, -1.0)

    for rev in tl.static_range(WIDTH - 1):
        back_s = (WIDTH - 2) - rev
        if back_s < offered:
            pref_s = tl.sum(tl.where(pos_idx == back_s, prefix_vec, 0.0), axis=0)
            if back_s < offered - 1:
                res_next_base = ((row.to(tl.int64) * WIDTH + (back_s + 1)) * WORLD + ranks) * WORDS
                weight = tl.sum(tl.load(Residual + res_next_base + 0, mask=in_r, other=0.0), axis=0)
                denom = weight + 1.0 - pref_s
                h_s = tl.where(
                    denom > 0.0,
                    tl.math.div_rn(weight, tl.where(denom > 0.0, denom, 1.0)),
                    1.0,
                )
            else:
                h_s = pref_s
            h_s = tl.minimum(tl.maximum(h_s, 0.0), 1.0)
            suffix_survival = suffix_survival + h_s * (1.0 - suffix_survival)
            if SURVIVAL > 0:
                if back_s < SURVIVAL:
                    tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + back_s, suffix_survival)
            draw = base_off + back_s
            u_s = _philox_uniform_f32(
                seed, draw.to(tl.uint32), (draw >> 32).to(tl.uint32),
                tl.full((), 0, tl.uint32), tl.full((), 0, tl.uint32),
            )
            if (accepted == 0) & (u_s <= h_s):
                accepted = back_s + 1

    # Recover the replacement or bonus token at position `accepted` from gathered Residual records.
    res_acc_base = ((row.to(tl.int64) * WIDTH + accepted) * WORLD + ranks) * WORDS
    r_keys = tl.load(Residual + res_acc_base + 1, mask=in_r, other=-float("inf"))
    r_toks = tl.load(Residual + res_acc_base + 2, mask=in_r, other=0.0)
    best_key = tl.max(r_keys, axis=0)
    has_res = (best_key == best_key) & (best_key > -float("inf"))
    tie_tok = tl.where(in_r & (r_keys == best_key), r_toks, float("inf"))
    res_tok = tl.where(has_res, tl.min(tie_tok, axis=0).to(tl.int64), 0)

    if not has_res:
        tl.store(OutValid + row, tl.full((), 0, tl.int1))
        tl.store(OutProposed + row, 0)
        tl.store(OutAccepted + row, 0)
        tl.store(OutOffered + row, 0)
        tl.store(OutRngInc + row, 0)
        for pos in tl.static_range(WIDTH):
            tl.store(OutTokenIds + row.to(tl.int64) * WIDTH + pos, -1)
        if SURVIVAL > 0:
            for s in tl.static_range(SURVIVAL):
                tl.store(OutSurvival + row.to(tl.int64) * SURVIVAL + s, -1.0)
        return

    for pos in tl.static_range(WIDTH):
        if pos < WIDTH - 1:
            if pos < accepted:
                tok = tl.load(Drafts + row.to(tl.int64) * (WIDTH - 1) + pos)
            elif pos == accepted:
                tok = res_tok
            else:
                tok = tl.full((), -1, tl.int64)
        else:
            if pos == accepted:
                tok = res_tok
            else:
                tok = tl.full((), -1, tl.int64)
        tl.store(OutTokenIds + row.to(tl.int64) * WIDTH + pos, tok)

    tl.store(OutValid + row, tl.full((), 1, tl.int1))
    tl.store(OutProposed + row, accepted + 1)
    tl.store(OutAccepted + row, accepted)
    tl.store(OutOffered + row, offered)
    tl.store(OutRngInc + row, RESERVATION)


def _make_exchange(source, gathered, *, runtime, session, coordinator, name, has_gate: bool = False):
    """Build a summary all-gather callable (or None when world_size == 1)."""
    if runtime is None:
        return None
    return PreparedAllGather(
        source.view(torch.bfloat16),
        gathered.view(torch.bfloat16),
        runtime=runtime,
        session=session,
        coordinator=coordinator,
        name=name,
        has_gate=has_gate,
    )


def _call_exchange(exchange, packet, output=None, *, gate=None):
    if exchange is None:
        if gate is not None and not packet.is_cuda:
            if not bool(gate[0].item()):
                return output if output is not None else packet
        if output is not None:
            if gate is not None:
                mask = gate[0] != 0
                output.copy_(torch.where(mask, packet, output))
            else:
                output.copy_(packet)
            return output
        return packet
    out_bf16 = None if output is None else output.view(torch.bfloat16)
    res_bf16 = exchange(packet.view(torch.bfloat16), output=out_bf16, gate=gate)
    return res_bf16.view(torch.float32)


class PreparedVocabularySoftmax:
    """Vocabulary-parallel softmax, Gumbel-Max proposal sampler, and optional filter pipeline."""

    def __init__(
        self,
        logits: torch.Tensor,
        probabilities: torch.Tensor,
        valid: torch.Tensor,
        state,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        candidates: torch.Tensor,
        *,
        start: int,
        runtime,
        session,
        coordinator,
        name: str,
        workspace=None,
        embedding: torch.Tensor | None = None,
        head=None,
        pending: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        tokens: torch.Tensor | None = None,
        apply_filters: bool = False,
        tile_masses: torch.Tensor | None = None,
        norm_stats: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        active_steps: int | None = None,
        raw_lse: torch.Tensor | None = None,
        logprob_requested: torch.Tensor | None = None,
        row_offsets: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        sample_limits: torch.Tensor | None = None,
        stage_rows: bool = False,
        tile_rows: int | None = None,
        markov_batched_opt: int = DEFAULT_MARKOV_BATCHED_OPT,
        fused_summary: bool = False,
        grammar_delivery=None,
    ):
        if type(markov_batched_opt) is not int or markov_batched_opt not in ALLOWED_MARKOV_BATCHED_OPTS:
            raise ValueError(
                f"markov_batched_opt must be one of {ALLOWED_MARKOV_BATCHED_OPTS}, got {markov_batched_opt!r}"
            )
        if type(fused_summary) is not bool:
            raise TypeError(f"fused_summary must be a bool, got {type(fused_summary).__name__}")

        self.name = name
        self.state = state
        self.slots = slots
        self.generations = generations
        self.live_rows = live_rows
        self.candidates = candidates
        self.logits = logits
        self.probabilities = probabilities
        self.valid = valid
        self.pending = pending
        self.seeds = seeds
        self.offsets = offsets
        self.tokens = tokens
        self.tile_masses = tile_masses
        self.norm_stats = norm_stats
        self.token_limits = token_limits
        self.confidence = confidence
        self.raw_lse = raw_lse
        self.logprob_requested = logprob_requested
        self.sample_indices = sample_indices
        self.sample_limits = sample_limits

        self.start = int(start)
        self.world = 1 if runtime is None else int(runtime.world_size)
        self.runtime = runtime
        self.session = session
        self.coordinator = coordinator
        self.workspace = workspace

        self.has_indices = sample_indices is not None
        if self.has_indices:
            if sample_limits is None:
                raise ValueError("sample_limits is required when sample_indices is provided")
            self.batch, self.width = int(valid.shape[0]), int(valid.shape[1])
            self.local = int(logits.shape[-1])
        else:
            self.batch, self.width, self.local = map(int, logits.shape)

        self.vocab = int(state.vocab_size)
        self.capacity = int(state.capacity)
        self.parameters_cols = int(state.parameters.shape[1])
        self.is_proposal = seeds is not None and offsets is not None and tokens is not None
        if self.is_proposal:
            self.drafts_cols = int(tokens.shape[1]) if tokens.ndim == 2 else self.width
        else:
            self.drafts_cols = int(candidates.shape[1]) if candidates is not None and candidates.ndim == 2 else 0
        self.active_steps = self.width if active_steps is None else int(active_steps)
        if self.active_steps < 0 or self.active_steps > self.width:
            raise ValueError(f"active_steps must be in [0, {self.width}], got {self.active_steps}")

        self.apply_filters = bool(apply_filters)
        self.fused_summary = bool(fused_summary) and not self.apply_filters and raw_lse is None
        self.has_masses = tile_masses is not None
        self.deferred_norm = norm_stats is not None
        self.has_confidence = confidence is not None
        self.has_raw_lse = raw_lse is not None
        self.has_limits = token_limits is not None
        self.step_gated = bool(self.is_proposal and self.has_limits and self.width > 1)
        self.reject_filters = bool(not self.apply_filters and not self.is_proposal)

        if grammar_delivery is False:
            self.grammar_delivery = None
        elif grammar_delivery is not None:
            self.grammar_delivery = grammar_delivery
        elif self.is_proposal or tokens is not None:
            self.grammar_delivery = None
        else:
            self.grammar_delivery = getattr(state, "grammar_delivery", None)

        if self.grammar_delivery is not None and self.grammar_delivery.mask_words < (self.vocab + 31) // 32:
            raise ValueError("grammar_delivery.mask_words must cover vocabulary")
        self.row_offsets = row_offsets if self.grammar_delivery is not None else None
        self._has_row_offsets = self.row_offsets is not None
        self._grammar_wait = None
        if self.grammar_delivery is not None:
            from ignition.components.grammar_delivery import PreparedGrammarWait

            self._grammar_wait = PreparedGrammarWait(self.grammar_delivery)

        self.embedding = embedding
        if isinstance(head, RowScaledFP8MarkovWeight):
            self.head = head.values
            self.scale = head.scale
            self.fp8 = True
        else:
            self.head = head
            self.scale = None
            self.fp8 = False
        self.markov = embedding is not None and self.head is not None
        self.rank = int(embedding.shape[1]) if self.markov else 64

        self.markov_batched_opt = markov_batched_opt
        self.stage_rows = bool(stage_rows) and self.markov and self.is_proposal
        self.use_tiled_markov = bool(self.markov and self.stage_rows and self.batch >= 17)
        self.use_batched_markov = bool(
            self.markov
            and self.is_proposal
            and self.batch > 1
            and not self.use_tiled_markov
            and not self.has_raw_lse
            and not self.has_indices
            and not self.apply_filters
        )
        self.batched_finish = bool(self.use_batched_markov and not self.deferred_norm)
        self.tile_rows = tile_rows

        self.block = _BATCHED_MARKOV_BLOCK if self.use_batched_markov else _DEFAULT_BLOCK
        self.blocks = triton.cdiv(self.local, self.block)
        self.finish_block = _DEFAULT_BLOCK
        self.finish_blocks = triton.cdiv(self.local, self.finish_block)
        self.partial_words = 6 if self.has_confidence else 5

        device = logits.device
        offset_src = torch.tensor([self.start], dtype=torch.int32, device=device)
        self.offset_tensor = persistent_copy(offset_src) if device.type == "cuda" else offset_src

        if self.step_gated:
            open_gates = torch.ones((max(self.width, 1), 4), dtype=torch.int32, device=device)
            self._always_open_gates = persistent_copy(open_gates) if device.type == "cuda" else open_gates
        else:
            self._always_open_gates = None

        rows = self.batch if self.is_proposal else self.batch * self.width
        scratch_spec = {
            "partials": ((rows, self.partial_words, self.blocks), torch.float32),
            "summary": ((rows, SUMMARY_WORDS), torch.float32),
            "gathered": ((rows, self.world * SUMMARY_WORDS), torch.float32),
        }
        if self.has_raw_lse:
            scratch_spec["raw_partials"] = ((rows, 2, self.blocks), torch.float32)
        if self.batched_finish:
            scratch_spec["gathered_steps"] = ((self.width, self.batch, self.world * SUMMARY_WORDS), torch.float32)
        if self.stage_rows:
            scratch_spec["staged"] = ((max(self.active_steps, 1), self.batch, self.rank), self.embedding.dtype)
        if self.is_proposal and self.has_limits:
            scratch_spec["step_gates"] = ((max(self.width, 1), 4), torch.int32)
        self.scratch_spec = scratch_spec
        self.scratch = bind_scratch(scratch_spec, device=device, workspace=workspace)

        if self.fused_summary:
            if device.type == "cuda":
                self.arrival_counts = persistent_zeros((rows,), torch.int32, device=device)
            else:
                self.arrival_counts = torch.zeros((rows,), dtype=torch.int32, device=device)
        else:
            self.arrival_counts = None

        self.gather = _make_exchange(
            self.scratch["summary"], self.scratch["gathered"],
            runtime=runtime, session=session, coordinator=coordinator,
            name=f"{name}.gather",
            has_gate=bool(self.step_gated or (self.apply_filters and not self.is_proposal)),
        )
        self.steps = ()
        self._batched_finish_op = None
        self._extract_ops = ()
        self._gate_prep_op = None
        self._stage_pending_op = None
        self._prepared = False
        self._is_functional = False

    def _grammar_runtime_args(self, row_offsets):
        gd = self.grammar_delivery
        if gd is None:
            return self.slots, self.slots, self.state.grammar_mask, 1
        if self._has_row_offsets and row_offsets is None:
            raise ValueError("vocabulary softmax row_offsets must match the prepared contract")
        return (
            row_offsets if self._has_row_offsets else self.slots,
            gd.row_mask_index,
            gd.masks,
            int(gd.masks.stride(0)),
        )

    def _score_args(
        self,
        step: int,
        *,
        step_gate,
        logits,
        scores,
        candidates,
        pending,
        seeds,
        offsets,
        token_limits,
        sample_indices,
        sample_limits,
        row_offsets,
        partials,
        raw_partials,
        summary,
        staged,
    ) -> tuple:
        emb_arg = staged[step] if (self.stage_rows and staged is not None) else self.embedding
        if self.use_batched_markov:
            return (
                self.offset_tensor, logits, scores, partials,
                emb_arg, self.head, self.scale, pending, candidates, self.state.histogram,
                self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
                self.state.parameters, self.state.top_k, self.state.grammar_mask, self.state.grammar_enabled,
                seeds, offsets, token_limits, step_gate, summary, self.arrival_counts,
                logits.stride(0), logits.stride(1), self.state.histogram.stride(0), self.state.grammar_mask.stride(0),
            )
        ro_arg, rmi_arg, cm_arg, cm_stride = self._grammar_runtime_args(row_offsets)
        logit_row_stride = logits.stride(0)
        logit_step_stride = 0 if self.has_indices else logits.stride(1)
        return (
            self.offset_tensor, logits, scores, partials,
            emb_arg, self.head, self.scale, pending, candidates, self.state.histogram,
            self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
            self.state.parameters, self.state.top_k, self.state.grammar_mask, self.state.grammar_enabled,
            seeds, offsets, token_limits, step_gate, sample_indices, sample_limits,
            logit_row_stride, logit_step_stride, self.state.histogram.stride(0), self.state.grammar_mask.stride(0),
            raw_partials, self.logprob_requested, summary, self.arrival_counts,
            ro_arg, rmi_arg, cm_arg, cm_stride,
        )

    def _score_spec(self, step: int):
        if self.use_batched_markov:
            rows_per_cta = min(self.batch, self.tile_rows or 8)
            grid = (self.blocks, triton.cdiv(self.batch, rows_per_cta), 1)
            kernel = _score_tiles_markov_batched_t if self.markov_batched_opt in (2, 3) else _score_tiles_markov_batched
            chunk = 64 if self.markov_batched_opt in (1, 3) else 32
            options = dict(
                LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width, DRAFTS=self.drafts_cols,
                PREFIX=step, BLOCKS=self.blocks, CAPACITY=self.capacity, BATCH=self.batch,
                RUNNING=RUNNING, MARKOV=True, RANK=self.rank, FP8=self.fp8,
                SAMPLE=True, STEP=step, BLOCK=self.block, ROWS_PER_CTA=rows_per_cta,
                FUSE_SUMMARY=self.fused_summary, SUMMARY_PAD=triton.next_power_of_2(self.blocks),
                HAS_CONFIDENCE=self.has_confidence, HAS_LIMITS=self.has_limits,
                STAGED=self.stage_rows, PARAMETERS=self.parameters_cols,
                HAS_GATE=self.step_gated, MARKOV_CHUNK=chunk,
                num_warps=8, enable_fp_fusion=False,
            )
            return kernel, grid, options

        gd = self.grammar_delivery
        rows = self.batch if self.is_proposal else self.batch * self.width
        grid = (self.blocks, rows, 1)
        options = dict(
            LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width, DRAFTS=self.drafts_cols,
            PREFIX=step if self.is_proposal else self.drafts_cols,
            BLOCKS=self.blocks, CAPACITY=self.capacity, BATCH=self.batch,
            RUNNING=RUNNING, MARKOV=self.markov, RANK=self.rank, FP8=self.fp8,
            SAMPLE=self.is_proposal, STEP=step, BLOCK=self.block,
            HAS_LIMITS=self.has_limits, STAGED=self.stage_rows, PARAMETERS=self.parameters_cols,
            HAS_GATE=self.step_gated, MARKOV_CHUNK=32,
            FUSE_SUMMARY=self.fused_summary, SUMMARY_PAD=triton.next_power_of_2(self.blocks),
            HAS_CONFIDENCE=self.has_confidence, HAS_INDICES=self.has_indices,
            HAS_RAW_LSE=self.has_raw_lse, HAS_ASYNC_GRAMMAR=gd is not None,
            HAS_ROW_OFFSETS=self._has_row_offsets,
            MAX_PACKED_ROWS=int(gd.max_packed_rows) if gd is not None else 1,
            ASYNC_MASK_WORDS=int(gd.masks.stride(0)) if gd is not None else 1,
            MAX_MASK_ROWS=int(gd.masks.shape[0]) if gd is not None else 1,
            num_warps=8 if self.markov else 4, enable_fp_fusion=False,
        )
        return _score_tiles, grid, options

    def _summary_args(self, *, step_gate, partials, summary, raw_partials) -> tuple:
        return (partials, summary, step_gate, raw_partials, self.logprob_requested, self.slots, self.live_rows)

    def _summary_spec(self):
        rows = self.batch if self.is_proposal else self.batch * self.width
        options = dict(
            BLOCKS=self.blocks, PAD=triton.next_power_of_2(self.blocks),
            HAS_GATE=self.step_gated, HAS_CONFIDENCE=self.has_confidence,
            HAS_RAW_LSE=self.has_raw_lse,
            WIDTH=1 if self.is_proposal else self.width,
            CAPACITY=self.capacity,
            num_warps=4, enable_fp_fusion=False,
        )
        return _softmax_records, (rows, 1, 1), options

    def _finish_args(
        self,
        *,
        step_gate,
        scores,
        gathered,
        valid,
        tokens,
        tile_masses,
        norm_stats,
        confidence,
        raw_lse,
        token_limits,
        sample_indices,
        sample_limits,
    ) -> tuple:
        if self.deferred_norm:
            return (
                self.offset_tensor, gathered, norm_stats, valid, tokens, confidence, raw_lse,
                self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
                self.state.parameters, self.state.top_k, token_limits, step_gate, sample_limits,
            )
        return (
            self.offset_tensor, scores, gathered, valid, tokens, tile_masses, confidence, raw_lse,
            self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
            self.state.parameters, self.state.top_k, token_limits, step_gate, sample_indices, sample_limits,
        )

    def _finish_spec(self, step: int):
        rows = self.batch if self.is_proposal else self.batch * self.width
        rank_pad = triton.next_power_of_2(self.world)
        if self.deferred_norm:
            options = dict(
                LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width, STEP=step,
                WORLD=self.world, CAPACITY=self.capacity, BATCH=self.batch,
                RUNNING=RUNNING, SAMPLE=self.is_proposal, RANK_PAD=rank_pad,
                HAS_CONFIDENCE=self.has_confidence, HAS_RAW_LSE=self.has_raw_lse,
                HAS_LIMITS=self.has_limits, HAS_GATE=self.step_gated,
                HAS_INDICES=self.has_indices, PARAMETERS=self.parameters_cols,
                REJECT_FILTERS=self.reject_filters, num_warps=1, enable_fp_fusion=False,
            )
            return _finalize_distribution_stats, (rows, 1, 1), options
        options = dict(
            LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width, STEP=step,
            WORLD=self.world, CAPACITY=self.capacity, BATCH=self.batch,
            RUNNING=RUNNING, SAMPLE=self.is_proposal, BLOCK=self.finish_block,
            BLOCKS=self.finish_blocks, RANK_PAD=rank_pad, HAS_MASSES=self.has_masses,
            HAS_CONFIDENCE=self.has_confidence, HAS_RAW_LSE=self.has_raw_lse,
            HAS_LIMITS=self.has_limits, HAS_GATE=self.step_gated,
            HAS_INDICES=self.has_indices, PARAMETERS=self.parameters_cols,
            REJECT_FILTERS=self.reject_filters, num_warps=4, enable_fp_fusion=False,
        )
        return _finish_distribution, (self.finish_blocks, rows, 1), options

    def _extract_args(
        self,
        *,
        records,
        valid,
        tokens,
        candidates,
        staged,
        norm_stats,
        confidence,
        token_limits,
        step_gate,
    ) -> tuple:
        return (
            records, valid, tokens, tokens, candidates, self.embedding,
            self.slots, self.generations, self.live_rows,
            self.state.generation, self.state.status, staged, self.offset_tensor,
            norm_stats, confidence, self.state.parameters,
            token_limits, step_gate, self.state.top_k,
        )

    def _batched_finish_args(
        self,
        *,
        scores,
        gathered_steps,
        valid,
        tokens,
        tile_masses,
        confidence,
        raw_lse,
        token_limits,
        step_gates,
    ) -> tuple:
        return (
            self.offset_tensor, scores, gathered_steps,
            valid, tokens, tile_masses, confidence, raw_lse,
            self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
            self.state.parameters, token_limits, len(self.steps),
            step_gates, self.state.top_k,
        )

    def prepare(self):
        """Warm up and cache all Triton kernels for the configured shape."""
        if self._prepared:
            return
        step_count = self.active_steps if self.is_proposal else 1
        gate_buf = self.scratch.get("step_gates")
        raw_partials = self.scratch.get("raw_partials")
        staged = self.scratch.get("staged")
        prepared_steps = []
        extract_ops = []
        need_extract = self.batched_finish or self.stage_rows

        if self.stage_rows and step_count > 0:
            self._stage_pending_op = prepare_triton(
                _stage_pending_markov,
                (
                    self.pending, self.embedding, staged,
                    self.slots, self.generations, self.live_rows,
                    self.state.generation, self.state.status,
                ),
                (self.batch, 1, 1),
                VOCAB=self.vocab, CAPACITY=self.capacity, BATCH=self.batch,
                RUNNING=RUNNING, RANK=self.rank, EMBED_PAD=triton.next_power_of_2(self.rank),
                num_warps=1, enable_fp_fusion=False,
            )

        summary_kernel, summary_grid, summary_opts = self._summary_spec()
        drafts_src = self.tokens if self.is_proposal else self.candidates
        for step in range(step_count):
            step_gate = gate_buf[step, :1] if self.step_gated else None
            sk, sg, so = self._score_spec(step)
            sa = self._score_args(
                step, step_gate=step_gate, logits=self.logits, scores=self.probabilities,
                candidates=drafts_src, pending=self.pending, seeds=self.seeds, offsets=self.offsets,
                token_limits=self.token_limits, sample_indices=self.sample_indices,
                sample_limits=self.sample_limits, row_offsets=self.row_offsets,
                partials=self.scratch["partials"], raw_partials=raw_partials,
                summary=self.scratch["summary"], staged=staged,
            )
            score_op = prepare_triton(sk, sa, sg, **so)
            summary_op = None
            if not self.fused_summary:
                ma = self._summary_args(
                    step_gate=step_gate, partials=self.scratch["partials"],
                    summary=self.scratch["summary"], raw_partials=raw_partials,
                )
                summary_op = prepare_triton(summary_kernel, ma, summary_grid, **summary_opts)
            fk, fg, fo = self._finish_spec(step)
            fa = self._finish_args(
                step_gate=step_gate, scores=self.probabilities,
                gathered=self.scratch["gathered"], valid=self.valid, tokens=self.tokens,
                tile_masses=self.tile_masses, norm_stats=self.norm_stats,
                confidence=self.confidence, raw_lse=self.raw_lse,
                token_limits=self.token_limits, sample_indices=self.sample_indices,
                sample_limits=self.sample_limits,
            )
            finish_op = prepare_triton(fk, fa, fg, **fo)
            prepared_steps.append((score_op, summary_op, finish_op))

            if need_extract:
                stage_next = bool(self.stage_rows and step + 1 < step_count and staged is not None)
                ea = self._extract_args(
                    records=self.scratch["gathered"], valid=self.valid, tokens=self.tokens,
                    candidates=drafts_src, staged=staged, norm_stats=self.norm_stats,
                    confidence=self.confidence, token_limits=self.token_limits, step_gate=step_gate,
                )
                eo = dict(
                    VOCAB=self.vocab, WIDTH=self.width, STEP=step, WORLD=self.world,
                    CAPACITY=self.capacity, BATCH=self.batch, RUNNING=RUNNING,
                    RANK_PAD=triton.next_power_of_2(self.world), STAGE_NEXT=stage_next,
                    RANK=self.rank, EMBED_PAD=triton.next_power_of_2(self.rank),
                    LOCAL=self.local, WRITE_NORM_STATS=bool(self.deferred_norm and not self.has_raw_lse),
                    HAS_CONFIDENCE=self.has_confidence, HAS_LIMITS=self.has_limits,
                    HAS_GATE=self.step_gated, PARAMETERS=self.parameters_cols,
                    REJECT_FILTERS=self.reject_filters,
                    num_warps=1, enable_fp_fusion=False,
                )
                extract_ops.append(prepare_triton(_extract_and_stage_markov, ea, (self.batch, 1, 1), **eo))

        self.steps = tuple(prepared_steps)
        self._extract_ops = tuple(extract_ops)

        if self.batched_finish and step_count > 0:
            ba = self._batched_finish_args(
                scores=self.probabilities, gathered_steps=self.scratch["gathered_steps"],
                valid=self.valid, tokens=self.tokens, tile_masses=self.tile_masses,
                confidence=self.confidence, raw_lse=self.raw_lse,
                token_limits=self.token_limits, step_gates=gate_buf if self.step_gated else None,
            )
            bo = dict(
                LOCAL=self.local, WIDTH=self.width, WORLD=self.world, CAPACITY=self.capacity,
                BATCH=self.batch, RUNNING=RUNNING, BLOCK=self.finish_block, BLOCKS=self.finish_blocks,
                RANK_PAD=triton.next_power_of_2(self.world), HAS_MASSES=self.has_masses,
                HAS_CONFIDENCE=self.has_confidence, HAS_LIMITS=self.has_limits,
                PARAMETERS=self.parameters_cols, VOCAB=self.vocab,
                HAS_GATE=self.step_gated, REJECT_FILTERS=self.reject_filters,
                num_warps=4, enable_fp_fusion=False,
            )
            self._batched_finish_op = prepare_triton(
                _finish_distribution_batched, ba, (self.finish_blocks, step_count * self.batch, 1), **bo
            )

        if self.is_proposal and self.has_limits:
            ga = (
                self.token_limits, self.valid, self.tokens, self.confidence, gate_buf,
                self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
            )
            go = dict(
                BATCH=self.batch, WIDTH=self.width, ACTIVE_STEPS=self.active_steps,
                BATCH_PAD=triton.next_power_of_2(self.batch), STEP_PAD=triton.next_power_of_2(max(self.width, 1)),
                CAPACITY=self.capacity, RUNNING=RUNNING, HAS_CONFIDENCE=self.has_confidence,
                HAS_LIVENESS=True, num_warps=1, enable_fp_fusion=False,
            )
            self._gate_prep_op = prepare_triton(_prepare_proposal_step_gates, ga, (1, 1, 1), **go)

        self._prepared = True

    def functional(self, *, session=None):
        """Release bound tensor references and scratch storage for functional replay."""
        if not self._prepared:
            raise RuntimeError("vocabulary softmax requires preparation before functional conversion")
        if self.gather is not None:
            self.gather.functional(session=session)
        for score_op, summary_op, finish_op in self.steps:
            score_op.args = ()
            if summary_op is not None:
                summary_op.args = ()
            finish_op.args = ()
        for ext_op in self._extract_ops:
            ext_op.args = ()
        if self._batched_finish_op is not None:
            self._batched_finish_op.args = ()
        if self._gate_prep_op is not None:
            self._gate_prep_op.args = ()
        if self._stage_pending_op is not None:
            self._stage_pending_op.args = ()
        self.scratch = None
        self.logits = None
        self.probabilities = None
        self.valid = None
        self.candidates = None
        self.pending = None
        self.seeds = None
        self.offsets = None
        self.tokens = None
        self.tile_masses = None
        self.norm_stats = None
        self.token_limits = None
        self.confidence = None
        self.raw_lse = None
        self.row_offsets = None
        self.sample_indices = None
        self.sample_limits = None
        self._is_functional = True
        return self

    def _allocate_scratch(self, device):
        return {
            k: torch.empty(shape, dtype=dtype, device=device)
            for k, (shape, dtype) in self.scratch_spec.items()
            if k != "step_gates"
        }

    def prepare_proposal_step_gates(self, token_limits, *, valid, tokens, confidence=None):
        """Prepare per-step proposal execution gates and zero inactive tail draft outputs."""
        if self._gate_prep_op is None:
            raise RuntimeError("prepare_proposal_step_gates requires prepared proposal with token_limits")
        if self.scratch is not None and "step_gates" in self.scratch:
            gates = self.scratch["step_gates"]
        else:
            gates = torch.empty((max(self.width, 1), 4), dtype=torch.int32, device=token_limits.device)
        if self.has_confidence and confidence is None:
            confidence = torch.empty((self.batch, self.width), dtype=torch.float32, device=token_limits.device)
        conf_arg = confidence if self.has_confidence else None
        args = (
            token_limits, valid, tokens, conf_arg, gates,
            self.slots, self.generations, self.live_rows, self.state.generation, self.state.status,
        )
        _launch_op(self._gate_prep_op, args)
        return gates

    def _execute_step(
        self,
        step: int,
        *,
        logits,
        scores,
        valid,
        candidates,
        pending,
        seeds,
        offsets,
        tokens,
        tile_masses,
        norm_stats,
        token_limits,
        confidence,
        raw_lse,
        row_offsets,
        sample_indices,
        sample_limits,
        step_gate,
        scratch,
        staged,
        gathered_steps=None,
    ):
        score_op, summary_op, finish_op = self.steps[step]
        partials = scratch["partials"]
        summary = scratch["summary"]
        gathered = scratch["gathered"]
        raw_partials = scratch.get("raw_partials")

        if step == 0 and self._stage_pending_op is not None:
            if staged is None or pending is None:
                raise ValueError("vocabulary softmax staged Markov step 0 requires pending and staged")
            _launch_op(
                self._stage_pending_op,
                (
                    pending, self.embedding, staged,
                    self.slots, self.generations, self.live_rows,
                    self.state.generation, self.state.status,
                ),
            )

        drafts_src = tokens if (self.is_proposal and tokens is not None) else candidates
        sa = self._score_args(
            step, step_gate=step_gate, logits=logits, scores=scores,
            candidates=drafts_src, pending=pending, seeds=seeds, offsets=offsets,
            token_limits=token_limits, sample_indices=sample_indices,
            sample_limits=sample_limits, row_offsets=row_offsets,
            partials=partials, raw_partials=raw_partials, summary=summary, staged=staged,
        )
        _launch_op(score_op, sa)

        if summary_op is not None:
            ma = self._summary_args(
                step_gate=step_gate, partials=partials, summary=summary, raw_partials=raw_partials,
            )
            _launch_op(summary_op, ma)

        records = _call_exchange(self.gather, summary, output=gathered, gate=step_gate)

        if self.apply_filters and not self.is_proposal:
            def _gather_cb(packet, output=None, *, gate=None):
                return _call_exchange(self.gather, packet, output=output, gate=gate)

            active_gate = filter_scores(
                scores,
                sample_indices if self.has_indices else None,
                partials,
                records,
                self.slots,
                self.state.parameters,
                self.state.top_k,
                _gather_cb,
                width=self.width,
                vocabulary=self.vocab,
                world=self.world,
                block=self.block,
            )
            ma = self._summary_args(
                step_gate=None, partials=partials, summary=summary, raw_partials=raw_partials,
            )
            _launch_op(summary_op, ma)
            records = _call_exchange(self.gather, summary, output=records, gate=active_gate)

        if gathered_steps is not None:
            gathered_steps[step].copy_(records)
            if self._extract_ops:
                ext_op = self._extract_ops[step]
                ea = self._extract_args(
                    records=records, valid=valid, tokens=tokens, candidates=drafts_src,
                    staged=staged, norm_stats=norm_stats, confidence=confidence,
                    token_limits=token_limits, step_gate=step_gate,
                )
                _launch_op(ext_op, ea)
            return

        if self.stage_rows and self._extract_ops and self.deferred_norm and not self.has_raw_lse:
            ext_op = self._extract_ops[step]
            ea = self._extract_args(
                records=records, valid=valid, tokens=tokens, candidates=drafts_src,
                staged=staged, norm_stats=norm_stats, confidence=confidence,
                token_limits=token_limits, step_gate=step_gate,
            )
            _launch_op(ext_op, ea)
            return

        fa = self._finish_args(
            step_gate=step_gate, scores=scores, gathered=records, valid=valid,
            tokens=tokens, tile_masses=tile_masses, norm_stats=norm_stats,
            confidence=confidence, raw_lse=raw_lse, token_limits=token_limits,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
        _launch_op(finish_op, fa)

        if self.stage_rows and self._extract_ops and step + 1 < len(self.steps) and staged is not None:
            ext_op = self._extract_ops[step]
            ea = self._extract_args(
                records=records, valid=valid, tokens=tokens, candidates=drafts_src,
                staged=staged, norm_stats=norm_stats, confidence=confidence,
                token_limits=token_limits, step_gate=step_gate,
            )
            _launch_op(ext_op, ea)

    def __call__(self):
        if self._is_functional:
            raise RuntimeError("functional vocabulary softmax must be invoked through run() or run_step()")
        if self._grammar_wait is not None and self.logits.device.type == "cuda":
            self._grammar_wait(self.logits)
        step_gates = (
            self.prepare_proposal_step_gates(
                self.token_limits, valid=self.valid, tokens=self.tokens, confidence=self.confidence
            )
            if self.step_gated
            else None
        )
        gathered_steps = self.scratch.get("gathered_steps") if self.batched_finish else None
        staged = self.scratch.get("staged")
        for step in range(len(self.steps)):
            gate = step_gates[step, :1] if step_gates is not None else None
            self._execute_step(
                step, logits=self.logits, scores=self.probabilities, valid=self.valid,
                candidates=self.candidates, pending=self.pending, seeds=self.seeds,
                offsets=self.offsets, tokens=self.tokens, tile_masses=self.tile_masses,
                norm_stats=self.norm_stats, token_limits=self.token_limits,
                confidence=self.confidence, raw_lse=self.raw_lse, row_offsets=self.row_offsets,
                sample_indices=self.sample_indices, sample_limits=self.sample_limits,
                step_gate=gate, scratch=self.scratch, staged=staged,
                gathered_steps=gathered_steps,
            )
        if self.batched_finish and self._batched_finish_op is not None:
            ba = self._batched_finish_args(
                scores=self.probabilities, gathered_steps=gathered_steps,
                valid=self.valid, tokens=self.tokens, tile_masses=self.tile_masses,
                confidence=self.confidence, raw_lse=self.raw_lse,
                token_limits=self.token_limits, step_gates=step_gates,
            )
            _launch_op(self._batched_finish_op, ba)

    def run_step(
        self,
        step: int,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        *,
        pending: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        tokens: torch.Tensor | None = None,
        probabilities: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        tile_masses: torch.Tensor | None = None,
        norm_stats: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        step_gates: torch.Tensor | None = None,
        staged: torch.Tensor | None = None,
    ):
        """Execute a single proposal step in functional mode."""
        if self.has_indices:
            raise ValueError("vocabulary softmax run_step() does not support sample_indices")
        if self._has_row_offsets:
            raise ValueError("vocabulary softmax run_step() does not support row_offsets")
        if self.has_raw_lse:
            raise ValueError("vocabulary softmax run_step() does not support raw_lse")
        if (token_limits is not None) != self.has_limits:
            raise ValueError("vocabulary softmax token_limits must match the prepared contract")
        if self.is_proposal and seeds is None:
            raise ValueError("vocabulary softmax proposal mode requires seeds")
        if self.is_proposal and offsets is None:
            raise ValueError("vocabulary softmax proposal mode requires offsets")
        if self.is_proposal and tokens is None:
            raise ValueError("vocabulary softmax proposal run_step() requires tokens")
        if self.markov and step == 0 and pending is None:
            raise ValueError("vocabulary softmax Markov step 0 requires pending")
        if self.stage_rows and staged is None:
            raise ValueError("vocabulary softmax stage_rows run_step() requires staged")
        if self._grammar_wait is not None and logits.device.type == "cuda":
            self._grammar_wait(logits)
        scratch = self._allocate_scratch(logits.device) if self.scratch is None else self.scratch
        if probabilities is None:
            probabilities = torch.empty((self.batch, self.width, self.local), dtype=torch.float32, device=logits.device)
        if valid is None:
            valid = torch.empty((self.batch, self.width), dtype=torch.bool, device=logits.device)
        if self.has_masses and tile_masses is None:
            tile_masses = torch.empty(
                (self.batch, self.width, self.finish_blocks), dtype=torch.float32, device=logits.device
            )
        if self.deferred_norm and norm_stats is None:
            norm_stats = torch.empty(
                (self.batch, self.width, NORM_STATS_WORDS), dtype=torch.float32, device=logits.device
            )
        if self.has_confidence and confidence is None:
            confidence = torch.empty((self.batch, self.width), dtype=torch.float32, device=logits.device)
        if staged is None:
            staged = scratch.get("staged")
        if self.step_gated:
            gate = step_gates[step, :1] if step_gates is not None else self._always_open_gates[step, :1]
        else:
            gate = None
        self._execute_step(
            step, logits=logits, scores=probabilities, valid=valid, candidates=candidates,
            pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
            tile_masses=tile_masses, norm_stats=norm_stats, token_limits=token_limits,
            confidence=confidence, raw_lse=None, row_offsets=None,
            sample_indices=None, sample_limits=None, step_gate=gate,
            scratch=scratch, staged=staged, gathered_steps=None,
        )
        return probabilities, valid, tokens

    def run(
        self,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        *,
        pending: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        tokens: torch.Tensor | None = None,
        probabilities: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        tile_masses: torch.Tensor | None = None,
        norm_stats: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        raw_lse: torch.Tensor | None = None,
        row_offsets: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        sample_limits: torch.Tensor | None = None,
        staged: torch.Tensor | None = None,
    ):
        """Execute all steps in functional mode and return (probabilities, valid, tokens)."""
        if (row_offsets is not None) != self._has_row_offsets:
            raise ValueError("vocabulary softmax row_offsets must match the prepared contract")
        if (sample_indices is not None) != self.has_indices:
            raise ValueError("vocabulary softmax sample_indices must match the prepared contract")
        if (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary softmax sample_limits must match the prepared contract")
        if (token_limits is not None) != self.has_limits:
            raise ValueError("vocabulary softmax token_limits must match the prepared contract")
        if self.is_proposal and seeds is None:
            raise ValueError("vocabulary softmax proposal mode requires seeds")
        if self.is_proposal and offsets is None:
            raise ValueError("vocabulary softmax proposal mode requires offsets")
        if self.markov and pending is None:
            raise ValueError("vocabulary softmax Markov mode requires pending")
        device = logits.device
        if self._grammar_wait is not None and device.type == "cuda":
            self._grammar_wait(logits)
        scratch = self._allocate_scratch(device) if self.scratch is None else self.scratch
        if probabilities is None:
            out_shape = tuple(logits.shape) if self.has_indices else (self.batch, self.width, self.local)
            probabilities = torch.empty(out_shape, dtype=torch.float32, device=device)
        if valid is None:
            valid = torch.empty((self.batch, self.width), dtype=torch.bool, device=device)
        if self.is_proposal and tokens is None:
            tokens = torch.empty((self.batch, self.width), dtype=torch.int64, device=device)
        if self.has_masses and tile_masses is None:
            tile_masses = torch.empty((self.batch, self.width, self.finish_blocks), dtype=torch.float32, device=device)
        if self.deferred_norm and norm_stats is None:
            norm_stats = torch.empty((self.batch, self.width, NORM_STATS_WORDS), dtype=torch.float32, device=device)
        if self.has_confidence and confidence is None:
            confidence = torch.empty((self.batch, self.width), dtype=torch.float32, device=device)
        if self.has_raw_lse and raw_lse is None:
            raw_lse = torch.empty((self.batch, self.width), dtype=torch.float32, device=device)
        if staged is None:
            staged = scratch.get("staged")

        if self.step_gated:
            step_gates = self.prepare_proposal_step_gates(
                token_limits, valid=valid, tokens=tokens, confidence=confidence
            )
        else:
            step_gates = None
        gathered_steps = scratch.get("gathered_steps") if self.batched_finish else None
        for step in range(len(self.steps)):
            gate = step_gates[step, :1] if step_gates is not None else None
            self._execute_step(
                step, logits=logits, scores=probabilities, valid=valid, candidates=candidates,
                pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
                tile_masses=tile_masses, norm_stats=norm_stats, token_limits=token_limits,
                confidence=confidence, raw_lse=raw_lse, row_offsets=row_offsets,
                sample_indices=sample_indices, sample_limits=sample_limits,
                step_gate=gate, scratch=scratch, staged=staged,
                gathered_steps=gathered_steps,
            )
        if self.batched_finish and self._batched_finish_op is not None:
            ba = self._batched_finish_args(
                scores=probabilities, gathered_steps=gathered_steps,
                valid=valid, tokens=tokens, tile_masses=tile_masses,
                confidence=confidence, raw_lse=raw_lse,
                token_limits=token_limits, step_gates=step_gates,
            )
            _launch_op(self._batched_finish_op, ba)
        return probabilities, valid, tokens


class PreparedVocabularyBlockVerification:
    """Vocabulary-parallel speculative block verification (Sun et al., 2024)."""

    def __init__(
        self,
        draft_probabilities: torch.Tensor | None,
        drafts: torch.Tensor,
        target_probabilities: torch.Tensor,
        state,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        *,
        start: int,
        runtime,
        session,
        coordinator,
        name: str,
        rng,
        draft_valid: torch.Tensor,
        target_valid: torch.Tensor,
        token_limits: torch.Tensor | None = None,
        workspace=None,
        draft_tile_masses: torch.Tensor | None = None,
        target_tile_masses: torch.Tensor | None = None,
        draft_norm_stats: torch.Tensor | None = None,
        target_norm_stats: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        sample_limits: torch.Tensor | None = None,
        point_mass_proposal: bool = False,
    ):
        self.name = name
        self.state = state
        self.slots = slots
        self.generations = generations
        self.live_rows = live_rows
        self.rng = rng
        self.draft_probabilities = draft_probabilities
        self.drafts = drafts
        self.target_probabilities = target_probabilities
        self.draft_valid = draft_valid
        self.target_valid = target_valid
        self.token_limits = token_limits
        self.draft_tile_masses = draft_tile_masses
        self.target_tile_masses = target_tile_masses
        self.draft_norm_stats = draft_norm_stats
        self.target_norm_stats = target_norm_stats
        self.sample_indices = sample_indices
        self.sample_limits = sample_limits
        self.point_mass_proposal = bool(point_mass_proposal)

        self.start = int(start)
        self.world = 1 if runtime is None else int(runtime.world_size)
        self.runtime = runtime
        self.session = session
        self.coordinator = coordinator
        self.workspace = workspace

        self.has_indices = sample_indices is not None
        if self.has_indices:
            if sample_limits is None:
                raise ValueError("sample_limits is required when sample_indices is provided")
            self.batch, self.width = int(target_valid.shape[0]), int(target_valid.shape[1])
            self.local = int(target_probabilities.shape[-1])
        else:
            self.batch, self.width, self.local = map(int, target_probabilities.shape)

        self.vocab = int(state.vocab_size)
        self.capacity = int(state.capacity)
        self.parameters_cols = int(state.parameters.shape[1])
        self.has_limits = token_limits is not None
        self.deferred_norm = target_norm_stats is not None
        self.precomputed_masses = (
            not self.deferred_norm
            and target_tile_masses is not None
            and (self.width == 1 or self.point_mass_proposal or draft_tile_masses is not None)
        )
        self.block = _DEFAULT_BLOCK
        self.blocks = triton.cdiv(self.local, self.block)
        self.summary_words = verification_summary_words(self.width)
        self.pos_pad = min(self.width, 2)
        self.draw_reservation = _draw_reservation(self.width)

        device = target_probabilities.device
        offset_src = torch.tensor([self.start], dtype=torch.int32, device=device)
        self.offset_tensor = persistent_copy(offset_src) if device.type == "cuda" else offset_src

        self.output = SpeculativeAcceptance.allocate(self.batch, self.width, device)

        scratch_spec = {
            "partials": ((self.batch, self.width, 3, self.blocks), torch.float32),
            "selected_summary": ((self.batch, self.summary_words), torch.float32),
            "selected": ((self.batch, self.world * self.summary_words), torch.float32),
            "residual_summary": ((self.batch * self.width, self.summary_words), torch.float32),
            "residual": ((self.batch * self.width, self.world * self.summary_words), torch.float32),
        }
        self.scratch_spec = scratch_spec
        self.scratch = bind_scratch(scratch_spec, device=device, workspace=workspace)

        self.selected_exchange = _make_exchange(
            self.scratch["selected_summary"], self.scratch["selected"],
            runtime=runtime, session=session, coordinator=coordinator,
            name=f"{name}.selected.gather",
        )
        self.residual_exchange = _make_exchange(
            self.scratch["residual_summary"], self.scratch["residual"],
            runtime=runtime, session=session, coordinator=coordinator,
            name=f"{name}.residual.gather",
        )

        self._mass_op = None
        self._selected_op = None
        self._corr_op = None
        self._corr_rec_op = None
        self._complete_op = None
        self.kernels = ()
        self._prepared = False
        self._is_functional = False

    def prepare(self):
        """Warm up and cache all verification Triton kernels."""
        if self._prepared:
            return
        rank_pad = triton.next_power_of_2(self.world)
        block_pad = triton.next_power_of_2(self.blocks)

        if not self.deferred_norm and not self.precomputed_masses:
            self._mass_op = prepare_triton(
                _distribution_masses,
                (
                    self.target_probabilities, self.draft_probabilities, self.scratch["partials"],
                    self.token_limits, self.sample_indices, self.sample_limits,
                ),
                (self.blocks, self.batch * self.width, 1),
                LOCAL=self.local, WIDTH=self.width, BLOCKS=self.blocks, BLOCK=self.block,
                HAS_LIMITS=self.has_limits, HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=4, enable_fp_fusion=False,
            )

        if self.deferred_norm:
            self._selected_op = prepare_triton(
                _selected_records_deferred,
                (
                    self.offset_tensor, self.target_probabilities, self.draft_probabilities, self.drafts,
                    self.target_norm_stats, self.draft_norm_stats, self.target_valid, self.draft_valid,
                    self.state.parameters, self.slots, self.scratch["selected_summary"],
                    self.token_limits, self.sample_indices, self.sample_limits,
                ),
                (self.batch, 1, 1),
                CAPACITY=self.capacity, LOCAL=self.local, WIDTH=self.width, WORDS=self.summary_words,
                PARAMETERS=self.parameters_cols, HAS_LIMITS=self.has_limits,
                HAS_INDICES=self.has_indices, POINT_MASS_PROPOSAL=self.point_mass_proposal,
                VOCAB=self.vocab, num_warps=1, enable_fp_fusion=False,
            )
            self._corr_op = prepare_triton(
                _correction_tiles_deferred,
                (
                    self.offset_tensor, self.target_probabilities, self.draft_probabilities,
                    self.target_norm_stats, self.draft_norm_stats, self.target_valid, self.draft_valid,
                    self.state.parameters, self.scratch["selected"], self.scratch["partials"],
                    self.token_limits, self.state.seed, self.rng.generation, self.rng.target_offset,
                    self.slots, self.generations, self.sample_indices, self.sample_limits,
                    self.live_rows, self.drafts,
                ),
                (self.blocks, self.batch, triton.cdiv(self.width, self.pos_pad)),
                CAPACITY=self.capacity, LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width,
                POS_PAD=self.pos_pad, WORLD=self.world, RANK_PAD=rank_pad,
                BLOCKS=self.blocks, BLOCK=self.block, HAS_LIMITS=self.has_limits,
                HAS_INDICES=self.has_indices, WORDS=self.summary_words, PARAMETERS=self.parameters_cols,
                BATCH=self.batch, HAS_LIVE_ROWS=True, POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=4, enable_fp_fusion=False,
            )
        else:
            self._selected_op = prepare_triton(
                _selected_records,
                (
                    self.offset_tensor, self.target_probabilities, self.draft_probabilities, self.drafts,
                    self.scratch["partials"], self.target_tile_masses, self.draft_tile_masses,
                    self.scratch["selected_summary"], self.token_limits, self.sample_indices, self.sample_limits,
                ),
                (self.batch, 1, 1),
                LOCAL=self.local, WIDTH=self.width, BLOCKS=self.blocks, PAD=block_pad,
                WORDS=self.summary_words, PRECOMPUTED_MASSES=self.precomputed_masses,
                HAS_LIMITS=self.has_limits, HAS_INDICES=self.has_indices,
                POINT_MASS_PROPOSAL=self.point_mass_proposal, VOCAB=self.vocab,
                num_warps=4, enable_fp_fusion=False,
            )
            self._corr_op = prepare_triton(
                _correction_tiles,
                (
                    self.offset_tensor, self.target_probabilities, self.draft_probabilities,
                    self.scratch["selected"], self.scratch["partials"], self.token_limits,
                    self.state.seed, self.rng.generation, self.rng.target_offset,
                    self.slots, self.generations, self.sample_indices, self.sample_limits, self.drafts,
                ),
                (self.blocks, self.batch, triton.cdiv(self.width, self.pos_pad)),
                CAPACITY=self.capacity, LOCAL=self.local, VOCAB=self.vocab, WIDTH=self.width,
                POS_PAD=self.pos_pad, WORLD=self.world, RANK_PAD=rank_pad,
                BLOCKS=self.blocks, BLOCK=self.block, HAS_LIMITS=self.has_limits,
                HAS_INDICES=self.has_indices, WORDS=self.summary_words,
                POINT_MASS_PROPOSAL=self.point_mass_proposal,
                num_warps=4, enable_fp_fusion=False,
            )

        self._corr_rec_op = prepare_triton(
            _correction_records,
            (self.scratch["partials"], self.scratch["residual_summary"]),
            (self.batch * self.width, 1, 1),
            BLOCKS=self.blocks, PAD=block_pad, WORDS=self.summary_words,
            num_warps=4, enable_fp_fusion=False,
        )

        survival_cols = int(self.output.survival.shape[1])
        positions = triton.next_power_of_2(max(self.width, survival_cols, 1))
        self._complete_op = prepare_triton(
            _complete_block,
            (
                self.scratch["selected"], self.scratch["residual"], self.drafts,
                self.draft_valid, self.target_valid, self.token_limits,
                self.slots, self.generations, self.live_rows,
                self.state.generation, self.state.status,
                self.state.seed, self.rng.generation, self.rng.target_offset,
                self.output.token_ids, self.output.proposed_count, self.output.accepted_drafts,
                self.output.offered_drafts, self.output.valid, self.output.rng_increment,
                self.output.survival, self.sample_limits,
            ),
            (self.batch, 1, 1),
            WIDTH=self.width, WORLD=self.world, RANK_PAD=rank_pad,
            CAPACITY=self.capacity, BATCH=self.batch, VOCAB=self.vocab,
            RUNNING=RUNNING, RESERVATION=self.draw_reservation,
            HAS_LIMITS=self.has_limits, WORDS=self.summary_words,
            SURVIVAL=survival_cols, POSITIONS=positions,
            POINT_MASS_PROPOSAL=self.point_mass_proposal,
            HAS_INDICES=self.has_indices,
            num_warps=4, enable_fp_fusion=False,
        )
        self.kernels = tuple(
            op
            for op in (self._mass_op, self._selected_op, self._corr_op, self._corr_rec_op, self._complete_op)
            if op is not None
        )
        self._prepared = True

    def functional(self, *, session=None):
        """Release bound tensor references and scratch storage for functional replay."""
        if not self._prepared:
            raise RuntimeError("vocabulary verification requires preparation before functional conversion")
        if self.selected_exchange is not None:
            self.selected_exchange.functional(session=session)
        if self.residual_exchange is not None:
            self.residual_exchange.functional(session=session)
        for op in self.kernels:
            op.args = ()
        self.scratch = None
        self.draft_probabilities = None
        self.drafts = None
        self.target_probabilities = None
        self.draft_valid = None
        self.target_valid = None
        self.token_limits = None
        self.draft_tile_masses = None
        self.target_tile_masses = None
        self.draft_norm_stats = None
        self.target_norm_stats = None
        self.sample_indices = None
        self.sample_limits = None
        self.output = None
        self._is_functional = True
        return self

    def _execute(
        self,
        *,
        draft_probabilities,
        drafts,
        target_probabilities,
        draft_valid,
        target_valid,
        token_limits,
        draft_tile_masses,
        target_tile_masses,
        draft_norm_stats,
        target_norm_stats,
        sample_indices,
        sample_limits,
        scratch,
        output,
    ):
        partials = scratch["partials"]
        selected_summary = scratch["selected_summary"]
        selected_buf = scratch["selected"]
        residual_summary = scratch["residual_summary"]
        residual_buf = scratch["residual"]

        if self._mass_op is not None:
            _launch_op(
                self._mass_op,
                (target_probabilities, draft_probabilities, partials, token_limits, sample_indices, sample_limits),
            )

        if self.deferred_norm:
            _launch_op(
                self._selected_op,
                (
                    self.offset_tensor, target_probabilities, draft_probabilities, drafts,
                    target_norm_stats, draft_norm_stats, target_valid, draft_valid,
                    self.state.parameters, self.slots, selected_summary,
                    token_limits, sample_indices, sample_limits,
                ),
            )
        else:
            _launch_op(
                self._selected_op,
                (
                    self.offset_tensor, target_probabilities, draft_probabilities, drafts,
                    partials, target_tile_masses, draft_tile_masses, selected_summary,
                    token_limits, sample_indices, sample_limits,
                ),
            )

        selected = _call_exchange(self.selected_exchange, selected_summary, output=selected_buf)

        if self.deferred_norm:
            _launch_op(
                self._corr_op,
                (
                    self.offset_tensor, target_probabilities, draft_probabilities,
                    target_norm_stats, draft_norm_stats, target_valid, draft_valid,
                    self.state.parameters, selected, partials, token_limits,
                    self.state.seed, self.rng.generation, self.rng.target_offset,
                    self.slots, self.generations, sample_indices, sample_limits,
                    self.live_rows, drafts,
                ),
            )
        else:
            _launch_op(
                self._corr_op,
                (
                    self.offset_tensor, target_probabilities, draft_probabilities,
                    selected, partials, token_limits,
                    self.state.seed, self.rng.generation, self.rng.target_offset,
                    self.slots, self.generations, sample_indices, sample_limits, drafts,
                ),
            )

        _launch_op(self._corr_rec_op, (partials, residual_summary))

        residual = _call_exchange(self.residual_exchange, residual_summary, output=residual_buf)

        _launch_op(
            self._complete_op,
            (
                selected, residual, drafts, draft_valid, target_valid, token_limits,
                self.slots, self.generations, self.live_rows,
                self.state.generation, self.state.status,
                self.state.seed, self.rng.generation, self.rng.target_offset,
                output.token_ids, output.proposed_count, output.accepted_drafts,
                output.offered_drafts, output.valid, output.rng_increment, output.survival,
                sample_limits,
            ),
        )
        return output

    def __call__(self):
        if self._is_functional:
            raise RuntimeError("functional vocabulary verification must be invoked through run()")
        return self._execute(
            draft_probabilities=self.draft_probabilities,
            drafts=self.drafts,
            target_probabilities=self.target_probabilities,
            draft_valid=self.draft_valid,
            target_valid=self.target_valid,
            token_limits=self.token_limits,
            draft_tile_masses=self.draft_tile_masses,
            target_tile_masses=self.target_tile_masses,
            draft_norm_stats=self.draft_norm_stats,
            target_norm_stats=self.target_norm_stats,
            sample_indices=self.sample_indices,
            sample_limits=self.sample_limits,
            scratch=self.scratch,
            output=self.output,
        )

    def run(
        self,
        draft_probabilities: torch.Tensor | None,
        drafts: torch.Tensor,
        target_probabilities: torch.Tensor,
        draft_valid: torch.Tensor,
        target_valid: torch.Tensor,
        *,
        token_limits: torch.Tensor | None = None,
        draft_tile_masses: torch.Tensor | None = None,
        target_tile_masses: torch.Tensor | None = None,
        draft_norm_stats: torch.Tensor | None = None,
        target_norm_stats: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        sample_limits: torch.Tensor | None = None,
    ) -> SpeculativeAcceptance:
        """Execute functional block verification and return a fresh SpeculativeAcceptance."""
        needs_draft = not self.point_mass_proposal and self.width > 1
        if (sample_indices is not None) != self.has_indices:
            raise ValueError("vocabulary verification sample_indices must match the prepared contract")
        if (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary verification sample_limits must match the prepared contract")
        if (token_limits is not None) != self.has_limits:
            raise ValueError("vocabulary verification token_limits must match the prepared contract")
        if (target_norm_stats is not None) != self.deferred_norm:
            raise ValueError("vocabulary verification target_norm_stats must match the prepared contract")
        if needs_draft and draft_probabilities is None:
            raise ValueError("vocabulary verification requires draft_probabilities")
        if self.deferred_norm and needs_draft and draft_norm_stats is None:
            raise ValueError("vocabulary verification deferred normalization requires draft_norm_stats")
        if self.precomputed_masses and target_tile_masses is None:
            raise ValueError("vocabulary verification precomputed masses requires target_tile_masses")
        if self.precomputed_masses and needs_draft and draft_tile_masses is None:
            raise ValueError("vocabulary verification precomputed masses requires draft_tile_masses")
        device = target_probabilities.device
        scratch = (
            {k: torch.empty(shape, dtype=dtype, device=device) for k, (shape, dtype) in self.scratch_spec.items()}
            if self.scratch is None
            else self.scratch
        )
        output = SpeculativeAcceptance.allocate(self.batch, self.width, device)
        return self._execute(
            draft_probabilities=draft_probabilities,
            drafts=drafts,
            target_probabilities=target_probabilities,
            draft_valid=draft_valid,
            target_valid=target_valid,
            token_limits=token_limits,
            draft_tile_masses=draft_tile_masses,
            target_tile_masses=target_tile_masses,
            draft_norm_stats=draft_norm_stats,
            target_norm_stats=target_norm_stats,
            sample_indices=sample_indices,
            sample_limits=sample_limits,
            scratch=scratch,
            output=output,
        )


__all__ = [
    "ALLOWED_MARKOV_BATCHED_OPTS",
    "DEFAULT_MARKOV_BATCHED_OPT",
    "NORM_STATS_WORDS",
    "PreparedVocabularyBlockVerification",
    "PreparedVocabularySoftmax",
    "SUMMARY_WORDS",
    "sampling_policy_uses_filters",
    "verification_summary_words",
]
