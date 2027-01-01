# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive bit-exact unit tests for fail-closed online BVT hyb_n32k64 TP-splitting."""

from __future__ import annotations

import json
import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from hyperflare_recipes.components.bvt_moe import (
    _N32K64_RATE_SB_BYTES,
    detect_bvt_checkpoint,
    estimate_bvt_rank_bytes,
    load_bvt_pair8k_layer,
    slice_bvt_n32k64_shard,
)

# ---------------------------------------------------------------------------
# Bit-exact standalone BVT v4 / v4.1 hyb_n32k64 packer & unpacker oracle
# (matches bvt_v41/turbo_codec.py and b12x bvt33 hardware ABI bit-for-bit)
# ---------------------------------------------------------------------------

_RATE_KSTEP = {0: 3, 1: 4, 3: 5, 5: 6, 6: 7, 7: 8}
_RATE_SBITS_FLAGSHIP = {0: 11, 1: 11, 3: 11, 5: 10, 6: 9, 7: 8}
_HYB_HMUL = 0x61C86A4D
_HYB_HADD = 0x85EBCA6B


def _build_e4m3_f32_table() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sgn = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 15 and man == 7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = sgn * (man / 8.0) * (2.0**-6)
        else:
            lut[b] = sgn * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3_F32 = _build_e4m3_f32_table()

_K32_PERM_LIST: list[int] = []
for _t4 in range(4):
    _K32_PERM_LIST.extend(list(range(_t4 * 4, _t4 * 4 + 4)))
    _K32_PERM_LIST.extend(list(range(16 + _t4 * 4, 16 + _t4 * 4 + 4)))
_K32_INV_ARR = np.argsort(np.asarray(_K32_PERM_LIST, dtype=np.int64))


def _build_k32_perm_128_idx() -> list[int]:
    idx = [0] * 128
    for lane in range(32):
        block = lane >> 3
        word = lane & 7
        src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1))
        src_hi = src_lo | 2
        if (word & 2) == 0:
            vals = (src_lo * 4 + 0, src_lo * 4 + 1, src_hi * 4 + 0, src_hi * 4 + 1)
        else:
            vals = (src_lo * 4 + 2, src_lo * 4 + 3, src_hi * 4 + 2, src_hi * 4 + 3)
        for j, s_i in enumerate(vals):
            idx[lane * 4 + j] = s_i
    return idx


_K32_PERM_128 = torch.tensor(_build_k32_perm_128_idx(), dtype=torch.long)
_K32_INV_128 = torch.argsort(_K32_PERM_128)


def _get_h128() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128.0)).contiguous()


_H128 = _get_h128()


def _fwht128_k32perm(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    y = (x.float().reshape(-1, 128) @ _H128)[:, _K32_PERM_128]
    return y.reshape(orig)


def _inv_fwht128_k32perm(y: torch.Tensor) -> torch.Tensor:
    orig = y.shape
    z = y.float().reshape(-1, 128)[:, _K32_INV_128] @ _H128
    return z.reshape(orig)


def _make_deterministic_lut_u16(n_entries: int = 4096, seed: int = 1234) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Valid non-NaN E4M3 magnitude bytes in [0, 126] (excludes 0x7F NaN) + random sign bit
    b0 = rng.integers(0, 127, size=n_entries, dtype=np.uint16) | (
        rng.integers(0, 2, size=n_entries, dtype=np.uint16) << np.uint16(7)
    )
    b1 = rng.integers(0, 127, size=n_entries, dtype=np.uint16) | (
        rng.integers(0, 2, size=n_entries, dtype=np.uint16) << np.uint16(7)
    )
    return (b0 | (b1 << np.uint16(8))).astype(np.uint16)


def _pack_vsteps_n32k64(v_blocks: np.ndarray, rate_id: int) -> np.ndarray:
    ks = _RATE_KSTEP[int(rate_id)]
    sb = _RATE_SBITS_FLAGSHIP[int(rate_id)]
    n_n32, n_k32, r8, d_pairs = v_blocks.shape
    assert r8 == 8 and d_pairs == 64 and n_k32 % 2 == 0
    n_k64 = n_k32 // 2
    n_rings = n_n32 * n_k32 * 8
    ring_bits = 64 * ks
    n_u16 = 4 * ks
    n_u64 = (ring_bits + 63) // 64
    v_flat = v_blocks.reshape(n_rings, 64).astype(np.uint64) & np.uint64((1 << ks) - 1)
    words = np.zeros((n_rings, n_u64), dtype=np.uint64)
    for p in range(64):
        b_dst = (p * ks + sb) % ring_bits
        vp = v_flat[:, p]
        if b_dst + ks <= ring_bits:
            w_idx = b_dst >> 6
            sh = b_dst & 63
            words[:, w_idx] |= vp << np.uint64(sh)
            if sh + ks > 64:
                words[:, w_idx + 1] |= vp >> np.uint64(64 - sh)
        else:
            lo_bits = ring_bits - b_dst
            vp_lo = vp & np.uint64((1 << lo_bits) - 1)
            vp_hi = vp >> np.uint64(lo_bits)
            w_idx = b_dst >> 6
            sh = b_dst & 63
            words[:, w_idx] |= vp_lo << np.uint64(sh)
            if sh + lo_bits > 64:
                words[:, w_idx + 1] |= vp_lo >> np.uint64(64 - sh)
            words[:, 0] |= vp_hi

    u16_all = words.view(np.uint16)[:, :n_u16]
    u16_ab = u16_all.reshape(n_n32, n_k64, 2, 8, 4, ks)
    lane_u16 = u16_ab.transpose(0, 1, 3, 4, 2, 5).reshape(n_n32, n_k64, 32, 2 * ks)
    lane_w = lane_u16[..., 0::2].astype(np.uint32) | (
        lane_u16[..., 1::2].astype(np.uint32) << np.uint32(16)
    )
    out_u32 = np.empty((n_n32, n_k64, 32 * ks), dtype=np.uint32)
    if ks == 3:
        out_u32[:, :, 0:64] = lane_w[:, :, :, 0:2].reshape(n_n32, n_k64, 64)
        out_u32[:, :, 64:96] = lane_w[:, :, :, 2]
    elif ks == 4:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
    elif ks == 5:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
        out_u32[:, :, 128:160] = lane_w[:, :, :, 4]
    elif ks == 6:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
        out_u32[:, :, 128:192] = lane_w[:, :, :, 4:6].reshape(n_n32, n_k64, 64)
    elif ks == 7:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
        out_u32[:, :, 128:192] = lane_w[:, :, :, 4:6].reshape(n_n32, n_k64, 64)
        out_u32[:, :, 192:224] = lane_w[:, :, :, 6]
    elif ks == 8:
        out_u32[:, :, 0:128] = lane_w[:, :, :, 0:4].reshape(n_n32, n_k64, 128)
        out_u32[:, :, 128:256] = lane_w[:, :, :, 4:8].reshape(n_n32, n_k64, 128)
    else:
        raise ValueError(ks)
    return np.ascontiguousarray(out_u32.view(np.uint8))


def _unpack_single_plane_n32k64(
    codes_3d: np.ndarray,
    rate_id: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> np.ndarray:
    ks = _RATE_KSTEP[int(rate_id)]
    sb = _RATE_SBITS_FLAGSHIP[int(rate_id)]
    n_n32, n_k64, sb_bytes = codes_3d.shape
    assert sb_bytes == 128 * ks
    out_u32 = np.ascontiguousarray(codes_3d, dtype=np.uint8).view(np.uint32)
    lane_w = np.empty((n_n32, n_k64, 32, ks), dtype=np.uint32)
    if ks == 3:
        lane_w[:, :, :, 0:2] = out_u32[:, :, 0:64].reshape(n_n32, n_k64, 32, 2)
        lane_w[:, :, :, 2] = out_u32[:, :, 64:96]
    elif ks == 4:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
    elif ks == 5:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4] = out_u32[:, :, 128:160]
    elif ks == 6:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:6] = out_u32[:, :, 128:192].reshape(n_n32, n_k64, 32, 2)
    elif ks == 7:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:6] = out_u32[:, :, 128:192].reshape(n_n32, n_k64, 32, 2)
        lane_w[:, :, :, 6] = out_u32[:, :, 192:224]
    elif ks == 8:
        lane_w[:, :, :, 0:4] = out_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:8] = out_u32[:, :, 128:256].reshape(n_n32, n_k64, 32, 4)
    else:
        raise ValueError(ks)

    lane_u16 = np.empty((n_n32, n_k64, 32, 2 * ks), dtype=np.uint16)
    lane_u16[..., 0::2] = (lane_w & np.uint32(0xFFFF)).astype(np.uint16)
    lane_u16[..., 1::2] = (lane_w >> np.uint32(16)).astype(np.uint16)
    u16_ab = lane_u16.reshape(n_n32, n_k64, 8, 4, 2, ks).transpose(0, 1, 4, 2, 3, 5)
    n_k32 = n_k64 * 2
    u16_rings = np.ascontiguousarray(u16_ab.reshape(n_n32, n_k32, 8, 4 * ks))
    n_rings = n_n32 * n_k32 * 8
    ring_bits = 64 * ks
    win_len = sb + ks
    win_mask = np.uint32((1 << win_len) - 1)
    n_u64 = (ring_bits + 63) // 64
    u16_pad = np.zeros((n_rings, n_u64 * 4), dtype=np.uint16)
    u16_pad[:, : 4 * ks] = u16_rings.reshape(n_rings, 4 * ks)
    words = u16_pad.view(np.uint64)

    q_ring = np.empty((n_rings, 128), dtype=np.float32)
    for p in range(64):
        b0 = p * ks
        if b0 + win_len <= ring_bits:
            w_idx = b0 >> 6
            sh = b0 & 63
            lo = (words[:, w_idx] >> np.uint64(sh)).astype(np.uint64)
            if sh + win_len > 64:
                win = (lo | (words[:, w_idx + 1] << np.uint64(64 - sh))).astype(np.uint32) & win_mask
            else:
                win = lo.astype(np.uint32) & win_mask
        else:
            lo_bits = ring_bits - b0
            w_idx = b0 >> 6
            sh = b0 & 63
            part_lo = (words[:, w_idx] >> np.uint64(sh)).astype(np.uint64)
            if sh + lo_bits > 64:
                part_lo |= words[:, w_idx + 1] << np.uint64(64 - sh)
            part_lo &= np.uint64((1 << lo_bits) - 1)
            win = (part_lo | (words[:, 0] << np.uint64(lo_bits))).astype(np.uint32) & win_mask

        h = (win.astype(np.uint64) * np.uint64(_HYB_HMUL) + np.uint64(_HYB_HADD)).astype(np.uint32)
        if sign_xor_mode == "hash_msb_d2":
            raw_u16 = lut_u16[(h >> np.uint32(18)) & np.uint32(0xFFF)]
            b_lo = (raw_u16 & np.uint16(0xFF)).astype(np.uint8)
            b_hi = ((raw_u16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        else:
            raw_u16 = lut_u16[(h >> np.uint32(18)) & np.uint32(0x7FF)]
            b0_r = (raw_u16 & np.uint16(0xFF)).astype(np.uint8)
            b1_r = ((raw_u16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
            swap = (h & np.uint32(0x20000000)) != 0
            b_lo = np.where(swap, b1_r, b0_r)
            b_hi = np.where(swap, b0_r, b1_r)
        s0 = ((h >> np.uint32(23)) & np.uint32(0x80)).astype(np.uint8)
        s1 = ((h >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
        q_ring[:, 2 * p] = _E4M3_F32[b_lo ^ s0]
        q_ring[:, 2 * p + 1] = _E4M3_F32[b_hi ^ s1]

    blocks = (
        q_ring.reshape(n_n32, n_k32, 8, 4, 4, 8)
        .transpose(0, 4, 2, 1, 3, 5)
        .reshape(n_n32 * 32, n_k32, 32)[:, :, _K32_INV_ARR]
        .reshape(n_n32 * 32, n_k32 * 32)
    )
    return np.ascontiguousarray(blocks, dtype=np.float32)


def _unpack_expert_matrix(
    codes_1d: torch.Tensor,
    offset: int,
    rate_id: int,
    row_scales: torch.Tensor,
    n_rows: int,
    k_cols: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> torch.Tensor:
    """Unpack one expert matrix into transform-domain [N, K] float32 (scaled by FP16 row_scales)."""
    sb_bytes = _N32K64_RATE_SB_BYTES[int(rate_id)]
    n_n32 = n_rows // 32
    n_k64 = k_cols // 64
    nbytes = n_n32 * n_k64 * sb_bytes
    raw = codes_1d[offset : offset + nbytes].numpy().reshape(n_n32, n_k64, sb_bytes)
    rid = int(rate_id)
    if rid in (8, 12):
        r_hi = 3
        r_lo = 1 if rid == 12 else 3
        sb_hi = _N32K64_RATE_SB_BYTES[r_hi]
        q1 = _unpack_single_plane_n32k64(raw[:, :, :sb_hi], r_hi, lut_u16[:2048], "pair_msb_swap")
        q2 = _unpack_single_plane_n32k64(raw[:, :, sb_hi:], r_lo, lut_u16[2048:], "pair_msb_swap")
        q_raw = q1 + 0.25 * q2
    else:
        q_raw = _unpack_single_plane_n32k64(raw, rid, lut_u16, sign_xor_mode)
    return torch.from_numpy(q_raw) * row_scales.float()[:, None]


def _build_synthetic_n32k64_shard(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate: int,
    gated: bool,
    w1_rates: list[int],
    w2_rates: list[int],
    sign_xor_mode: str = "hash_msb_d2",
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    rng = np.random.default_rng(seed)
    lut_u16 = _make_deterministic_lut_u16(4096, seed=seed + 7)
    fc1_out = (2 if gated else 1) * intermediate

    w1_chunks: list[torch.Tensor] = []
    w1_offs: list[int] = []
    w2_chunks: list[torch.Tensor] = []
    w2_offs: list[int] = []
    cur1, cur2 = 0, 0
    for e in range(num_experts):
        r1 = int(w1_rates[e])
        r2 = int(w2_rates[e])
        if r1 in (8, 12):
            v1a = rng.integers(0, 1 << _RATE_KSTEP[3], size=(fc1_out // 32, hidden_size // 32, 8, 64), dtype=np.uint8)
            r1_lo = 1 if r1 == 12 else 3
            v1b = rng.integers(0, 1 << _RATE_KSTEP[r1_lo], size=(fc1_out // 32, hidden_size // 32, 8, 64), dtype=np.uint8)
            b1 = np.ascontiguousarray(
                np.concatenate([_pack_vsteps_n32k64(v1a, 3), _pack_vsteps_n32k64(v1b, r1_lo)], axis=-1)
            ).reshape(-1)
        else:
            v1 = rng.integers(0, 1 << _RATE_KSTEP[r1], size=(fc1_out // 32, hidden_size // 32, 8, 64), dtype=np.uint8)
            b1 = _pack_vsteps_n32k64(v1, r1).reshape(-1)
        w1_offs.append(cur1)
        w1_chunks.append(torch.from_numpy(b1.copy()))
        cur1 += int(b1.size)

        if r2 in (8, 12):
            v2a = rng.integers(0, 1 << _RATE_KSTEP[3], size=(hidden_size // 32, intermediate // 32, 8, 64), dtype=np.uint8)
            r2_lo = 1 if r2 == 12 else 3
            v2b = rng.integers(0, 1 << _RATE_KSTEP[r2_lo], size=(hidden_size // 32, intermediate // 32, 8, 64), dtype=np.uint8)
            b2 = np.ascontiguousarray(
                np.concatenate([_pack_vsteps_n32k64(v2a, 3), _pack_vsteps_n32k64(v2b, r2_lo)], axis=-1)
            ).reshape(-1)
        else:
            v2 = rng.integers(0, 1 << _RATE_KSTEP[r2], size=(hidden_size // 32, intermediate // 32, 8, 64), dtype=np.uint8)
            b2 = _pack_vsteps_n32k64(v2, r2).reshape(-1)
        w2_offs.append(cur2)
        w2_chunks.append(torch.from_numpy(b2.copy()))
        cur2 += int(b2.size)

    # Inhomogeneous per-row FP16 scales matching production range (including beta_fold on W2)
    w1_rs = torch.from_numpy(rng.uniform(0.02, 2.50, size=(num_experts, fc1_out)).astype(np.float16))
    beta_e = rng.uniform(0.95, 1.05, size=(num_experts, 1)).astype(np.float32)
    w2_rs = torch.from_numpy(
        (rng.uniform(0.01, 0.25, size=(num_experts, hidden_size)).astype(np.float32) * beta_e).astype(np.float16)
    )
    tensors = {
        "w1_codes": torch.cat(w1_chunks).contiguous(),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(w1_rates, dtype=torch.uint8),
        "w1_row_scales": w1_rs.contiguous(),
        "w2_codes": torch.cat(w2_chunks).contiguous(),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(w2_rates, dtype=torch.uint8),
        "w2_row_scales": w2_rs.contiguous(),
        "codebook_lut_u16": torch.from_numpy(lut_u16.view(np.int16).copy()).view(torch.uint16),
    }
    return tensors, lut_u16


def _moe_shard_forward_fp32(
    x: torch.Tensor,
    shard: dict[str, torch.Tensor],
    *,
    expert_id: int,
    hidden_size: int,
    intermediate: int,
    gated: bool,
    activation: str,
    clamp_scale: float,
    apply_h128_in: bool,
    apply_h128_mid: bool,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
) -> torch.Tensor:
    """Exact reference forward matching bvt33 runtime math for one shard & expert."""
    fc1_out = (2 if gated else 1) * intermediate
    w1_h = _unpack_expert_matrix(
        shard["w1_codes"],
        int(shard["w1_expert_offsets"][expert_id]),
        int(shard["w1_expert_rates"][expert_id]),
        shard["w1_row_scales"][expert_id],
        fc1_out,
        hidden_size,
        lut_u16,
        sign_xor_mode,
    )
    w2_h = _unpack_expert_matrix(
        shard["w2_codes"],
        int(shard["w2_expert_offsets"][expert_id]),
        int(shard["w2_expert_rates"][expert_id]),
        shard["w2_row_scales"][expert_id],
        hidden_size,
        intermediate,
        lut_u16,
        sign_xor_mode,
    )
    x_in = _fwht128_k32perm(x) if apply_h128_in else x.float()
    fc1 = x_in @ w1_h.t()
    if gated:
        gate = fc1[:, :intermediate]
        up = fc1[:, intermediate:]
        if clamp_scale > 0.0:
            gate = gate.clamp(max=clamp_scale)
            up = up.clamp(-clamp_scale, clamp_scale)
        mid = F.silu(gate) * up
    else:
        assert activation == "clamped_relu2"
        mid = F.relu(fc1).pow(2)
        if clamp_scale > 0.0:
            mid = clamp_scale * torch.tanh(mid / clamp_scale)
    mid_in = _fwht128_k32perm(mid) if apply_h128_mid else mid
    return mid_in @ w2_h.t()


def _write_manifest_checkpoint(
    root: Path,
    *,
    tp_degree: int,
    layers: tuple[int, ...] = (3,),
    num_experts: int = 4,
    hidden_in: int = 256,
    intermediate: int = 512,
    gated: bool = True,
    activation: str = "silu",
    clamp_scale: float = 0.0,
    apply_h128_mid: bool = True,
    tile_layout: str | None = "hyb_n32k64",
    sign_xor_mode: str = "hash_msb_d2",
    w2_output_h512_fused: bool = False,
    extra_key_mapping: dict[str, str] | None = None,
    real_shards: dict[tuple[int, int], dict[str, torch.Tensor]] | None = None,
    byte_ledger: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    qcfg: dict[str, Any] = {
        "quant_method": "bvt",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v4_n32k64",
        "codebook": "e4m3_pair8k",
        "tp_degree": tp_degree,
        "bvt_manifest": "bvt_manifest.json",
        "lut": {
            "tensor_name": "codebook_lut_u16",
            "lut_entries": 4096,
            "num_luts": 1,
            "sign_xor_mode": sign_xor_mode,
            "sha256": "a" * 64,
        },
    }
    if tile_layout is not None:
        qcfg["tile_layout"] = tile_layout
    (root / "config.json").write_text(
        json.dumps({"model_type": "glm_loop", "quantization_config": qcfg}),
        encoding="utf-8",
    )

    shards = []
    for li in layers:
        for rk in range(tp_degree):
            fname = f"bvt_layer_{li:02d}_r{rk}.safetensors"
            prefix = f"model.layers.{li}.mlp.bvt_tp{tp_degree}_r{rk}"
            km = {
                k: f"{prefix}.{k}"
                for k in (
                    "w1_codes",
                    "w1_expert_offsets",
                    "w1_expert_rates",
                    "w1_row_scales",
                    "w2_codes",
                    "w2_expert_offsets",
                    "w2_expert_rates",
                    "w2_row_scales",
                    "codebook_lut_u16",
                )
            }
            if extra_key_mapping:
                km.update(extra_key_mapping)
            if real_shards is not None and (li, rk) in real_shards:
                save_file(
                    {km[raw_k]: tensor for raw_k, tensor in real_shards[(li, rk)].items()},
                    str(root / fname),
                )
            else:
                (root / fname).write_bytes(b"\x00" * 4096)
            meta: dict[str, Any] = {
                "num_experts": num_experts,
                "hidden_in": hidden_in,
                "intermediate": intermediate,
                "gated": gated,
                "activation": activation,
                "clamp_scale": clamp_scale,
                "apply_h128_in": True,
                "apply_h128_mid": apply_h128_mid,
                "w2_output_h512_fused": w2_output_h512_fused,
                "sign_xor_mode": sign_xor_mode,
                "rate_ids": [0, 1, 3, 5, 6, 7],
                "rate_k_step": [3, 4, 5, 6, 7, 8],
                "rate_s_bits": [11, 11, 11, 10, 9, 8],
                "lut": qcfg["lut"],
            }
            if tile_layout is not None:
                meta["tile_layout"] = tile_layout
            if byte_ledger is not None:
                meta["byte_ledger"] = dict(byte_ledger)
            shards.append(
                {
                    "layer": li,
                    "rank": rk,
                    "file": fname,
                    "key_mapping": km,
                    "meta": meta,
                }
            )

    manifest: dict[str, Any] = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v4_n32k64",
        "codebook": "e4m3_pair8k",
        "tp_degree": tp_degree,
        "layers": list(layers),
        "ranks": list(range(tp_degree)),
        "sign_xor_mode": sign_xor_mode,
        "lut": qcfg["lut"],
        "shards": shards,
    }
    if tile_layout is not None:
        manifest["tile_layout"] = tile_layout
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# 1. Bit-exact unpack (0.0e+00) + end-to-end forward parity (< 1e-5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src_tp,target_tp,src_inter",
    [
        (4, 8, 512),   # GLM-5.4: TP=4 (I_local=512) -> TP=8 (I_local=256)
        (1, 2, 1024),  # Universal TP=1 -> TP=2 (I_local=512)
        (1, 4, 1024),  # Universal TP=1 -> TP=4 (I_local=256)
        (1, 8, 1024),  # Universal TP=1 -> TP=8 (I_local=128)
    ],
)
def test_gated_swiglu_bit_exact_unpack_and_forward_parity(
    src_tp: int, target_tp: int, src_inter: int
) -> None:
    split_factor = target_tp // src_tp
    sub_inter = src_inter // split_factor
    num_experts = 6
    hidden_size = 256
    # Exercise ALL 6 single-plane rates {0, 1, 3, 5, 6, 7} simultaneously!
    w1_rates = [0, 1, 3, 5, 6, 7]
    w2_rates = [7, 6, 5, 3, 1, 0]

    src_shard, lut_u16 = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=w1_rates,
        w2_rates=w2_rates,
        seed=100 + target_tp,
    )
    torch.manual_seed(777)
    x = torch.randn((4, hidden_size), dtype=torch.float32) * 0.5

    sub_shards = [
        slice_bvt_n32k64_shard(
            src_shard,
            split_factor=split_factor,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=True,
            apply_h128_mid=True,
        )
        for sub_idx in range(split_factor)
    ]

    for e in range(num_experts):
        w1_full = _unpack_expert_matrix(
            src_shard["w1_codes"],
            int(src_shard["w1_expert_offsets"][e]),
            int(src_shard["w1_expert_rates"][e]),
            src_shard["w1_row_scales"][e],
            2 * src_inter,
            hidden_size,
            lut_u16,
            "hash_msb_d2",
        )
        w2_full = _unpack_expert_matrix(
            src_shard["w2_codes"],
            int(src_shard["w2_expert_offsets"][e]),
            int(src_shard["w2_expert_rates"][e]),
            src_shard["w2_row_scales"][e],
            hidden_size,
            src_inter,
            lut_u16,
            "hash_msb_d2",
        )
        y_ref = _moe_shard_forward_fp32(
            x,
            src_shard,
            expert_id=e,
            hidden_size=hidden_size,
            intermediate=src_inter,
            gated=True,
            activation="silu",
            clamp_scale=0.0,
            apply_h128_in=True,
            apply_h128_mid=True,
            lut_u16=lut_u16,
            sign_xor_mode="hash_msb_d2",
        )
        y_sum = torch.zeros_like(y_ref)
        for sub_idx, sub in enumerate(sub_shards):
            s0, s1 = sub_idx * sub_inter, (sub_idx + 1) * sub_inter
            w1_sub = _unpack_expert_matrix(
                sub["w1_codes"],
                int(sub["w1_expert_offsets"][e]),
                int(sub["w1_expert_rates"][e]),
                sub["w1_row_scales"][e],
                2 * sub_inter,
                hidden_size,
                lut_u16,
                "hash_msb_d2",
            )
            w2_sub = _unpack_expert_matrix(
                sub["w2_codes"],
                int(sub["w2_expert_offsets"][e]),
                int(sub["w2_expert_rates"][e]),
                sub["w2_row_scales"][e],
                hidden_size,
                sub_inter,
                lut_u16,
                "hash_msb_d2",
            )
            w1_expected = torch.cat(
                [w1_full[s0:s1], w1_full[src_inter + s0 : src_inter + s1]], dim=0
            )
            w2_expected = w2_full[:, s0:s1]
            assert float((w1_sub - w1_expected).abs().max().item()) == 0.0
            assert float((w2_sub - w2_expected).abs().max().item()) == 0.0
            assert int(sub["w1_expert_offsets"][e]) % 128 == 0
            assert int(sub["w2_expert_offsets"][e]) % 128 == 0
            assert torch.equal(sub["w2_row_scales"], src_shard["w2_row_scales"])

            y_sum += _moe_shard_forward_fp32(
                x,
                sub,
                expert_id=e,
                hidden_size=hidden_size,
                intermediate=sub_inter,
                gated=True,
                activation="silu",
                clamp_scale=0.0,
                apply_h128_in=True,
                apply_h128_mid=True,
                lut_u16=lut_u16,
                sign_xor_mode="hash_msb_d2",
            )
        rel_err = float((y_sum - y_ref).abs().max().item()) / max(
            float(y_ref.abs().max().item()), 1e-6
        )
        assert rel_err < 1e-5, f"expert={e} rel_err={rel_err}"


@pytest.mark.parametrize(
    "src_tp,target_tp,src_inter",
    [
        (2, 4, 1792),  # NemoChonk-Flash-422B scaled (half of 3584 -> 896)
        (2, 8, 1024),  # TP=2 -> TP=8 (I_local=256)
        (1, 2, 1024),  # NemoChonk-Nano-95B scaled: TP=1 -> TP=2
        (1, 4, 1024),  # NemoChonk-Nano-95B scaled: TP=1 -> TP=4
        (1, 8, 1024),  # NemoChonk-Nano-95B scaled: TP=1 -> TP=8
    ],
)
def test_ungated_clamped_relu2_bit_exact_unpack_and_forward_parity(
    src_tp: int, target_tp: int, src_inter: int
) -> None:
    split_factor = target_tp // src_tp
    sub_inter = src_inter // split_factor
    num_experts = 6
    hidden_size = 256
    w1_rates = [1, 3, 5, 6, 7, 0]
    w2_rates = [3, 5, 6, 7, 0, 1]

    src_shard, lut_u16 = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=False,
        w1_rates=w1_rates,
        w2_rates=w2_rates,
        seed=200 + target_tp,
    )
    torch.manual_seed(999)
    x = torch.randn((4, hidden_size), dtype=torch.float32) * 0.5

    sub_shards = [
        slice_bvt_n32k64_shard(
            src_shard,
            split_factor=split_factor,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=False,
            apply_h128_mid=True,
        )
        for sub_idx in range(split_factor)
    ]

    for e in range(num_experts):
        w1_full = _unpack_expert_matrix(
            src_shard["w1_codes"],
            int(src_shard["w1_expert_offsets"][e]),
            int(src_shard["w1_expert_rates"][e]),
            src_shard["w1_row_scales"][e],
            src_inter,
            hidden_size,
            lut_u16,
            "hash_msb_d2",
        )
        w2_full = _unpack_expert_matrix(
            src_shard["w2_codes"],
            int(src_shard["w2_expert_offsets"][e]),
            int(src_shard["w2_expert_rates"][e]),
            src_shard["w2_row_scales"][e],
            hidden_size,
            src_inter,
            lut_u16,
            "hash_msb_d2",
        )
        y_ref = _moe_shard_forward_fp32(
            x,
            src_shard,
            expert_id=e,
            hidden_size=hidden_size,
            intermediate=src_inter,
            gated=False,
            activation="clamped_relu2",
            clamp_scale=16.0,
            apply_h128_in=True,
            apply_h128_mid=True,
            lut_u16=lut_u16,
            sign_xor_mode="hash_msb_d2",
        )
        y_sum = torch.zeros_like(y_ref)
        for sub_idx, sub in enumerate(sub_shards):
            s0, s1 = sub_idx * sub_inter, (sub_idx + 1) * sub_inter
            w1_sub = _unpack_expert_matrix(
                sub["w1_codes"],
                int(sub["w1_expert_offsets"][e]),
                int(sub["w1_expert_rates"][e]),
                sub["w1_row_scales"][e],
                sub_inter,
                hidden_size,
                lut_u16,
                "hash_msb_d2",
            )
            w2_sub = _unpack_expert_matrix(
                sub["w2_codes"],
                int(sub["w2_expert_offsets"][e]),
                int(sub["w2_expert_rates"][e]),
                sub["w2_row_scales"][e],
                hidden_size,
                sub_inter,
                lut_u16,
                "hash_msb_d2",
            )
            assert float((w1_sub - w1_full[s0:s1]).abs().max().item()) == 0.0
            assert float((w2_sub - w2_full[:, s0:s1]).abs().max().item()) == 0.0
            y_sum += _moe_shard_forward_fp32(
                x,
                sub,
                expert_id=e,
                hidden_size=hidden_size,
                intermediate=sub_inter,
                gated=False,
                activation="clamped_relu2",
                clamp_scale=16.0,
                apply_h128_in=True,
                apply_h128_mid=True,
                lut_u16=lut_u16,
                sign_xor_mode="hash_msb_d2",
            )
        rel_err = float((y_sum - y_ref).abs().max().item()) / max(
            float(y_ref.abs().max().item()), 1e-6
        )
        assert rel_err < 1e-5, f"expert={e} rel_err={rel_err}"


def test_vernier_dual_plane_rates_bit_exact_unpack() -> None:
    """Verify coupled Vernier dual-plane rates (8=R500, 12=R450) split bit-identically."""
    num_experts = 4
    hidden_size = 256
    src_inter = 512
    split_factor = 2
    sub_inter = 256
    w1_rates = [3, 6, 12, 8]
    w2_rates = [8, 12, 5, 7]

    src_shard, lut_u16 = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=w1_rates,
        w2_rates=w2_rates,
        sign_xor_mode="pair_msb_swap",
        seed=303,
    )
    for sub_idx in range(split_factor):
        sub = slice_bvt_n32k64_shard(
            src_shard,
            split_factor=split_factor,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=True,
            apply_h128_mid=True,
            sign_xor_mode="pair_msb_swap",
        )
        s0, s1 = sub_idx * sub_inter, (sub_idx + 1) * sub_inter
        for e in range(num_experts):
            w1_full = _unpack_expert_matrix(
                src_shard["w1_codes"],
                int(src_shard["w1_expert_offsets"][e]),
                int(src_shard["w1_expert_rates"][e]),
                src_shard["w1_row_scales"][e],
                2 * src_inter,
                hidden_size,
                lut_u16,
                "pair_msb_swap",
            )
            w2_full = _unpack_expert_matrix(
                src_shard["w2_codes"],
                int(src_shard["w2_expert_offsets"][e]),
                int(src_shard["w2_expert_rates"][e]),
                src_shard["w2_row_scales"][e],
                hidden_size,
                src_inter,
                lut_u16,
                "pair_msb_swap",
            )
            w1_sub = _unpack_expert_matrix(
                sub["w1_codes"],
                int(sub["w1_expert_offsets"][e]),
                int(sub["w1_expert_rates"][e]),
                sub["w1_row_scales"][e],
                2 * sub_inter,
                hidden_size,
                lut_u16,
                "pair_msb_swap",
            )
            w2_sub = _unpack_expert_matrix(
                sub["w2_codes"],
                int(sub["w2_expert_offsets"][e]),
                int(sub["w2_expert_rates"][e]),
                sub["w2_row_scales"][e],
                hidden_size,
                sub_inter,
                lut_u16,
                "pair_msb_swap",
            )
            w1_exp = torch.cat([w1_full[s0:s1], w1_full[src_inter + s0 : src_inter + s1]], dim=0)
            assert float((w1_sub - w1_exp).abs().max().item()) == 0.0
            assert float((w2_sub - w2_full[:, s0:s1]).abs().max().item()) == 0.0


def test_apply_h128_mid_false_permits_64_aligned_split() -> None:
    """When apply_h128_mid=False, I_sub=192 (%64==0, %128!=0) is exact and permitted."""
    num_experts = 2
    hidden_size = 256
    src_inter = 384
    split_factor = 2
    sub_inter = 192
    src_shard, lut_u16 = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=[3, 5],
        w2_rates=[5, 6],
        seed=404,
    )
    # Must fail when apply_h128_mid=True
    with pytest.raises(ValueError, match="I_sub % 128 == 0"):
        slice_bvt_n32k64_shard(
            src_shard,
            split_factor=split_factor,
            sub_idx=0,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=True,
            apply_h128_mid=True,
        )
    # Must succeed bit-exactly when apply_h128_mid=False
    x = torch.randn((3, hidden_size), dtype=torch.float32)
    y_ref = _moe_shard_forward_fp32(
        x,
        src_shard,
        expert_id=0,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        activation="silu",
        clamp_scale=0.0,
        apply_h128_in=True,
        apply_h128_mid=False,
        lut_u16=lut_u16,
        sign_xor_mode="hash_msb_d2",
    )
    y_sum = torch.zeros_like(y_ref)
    for sub_idx in range(split_factor):
        sub = slice_bvt_n32k64_shard(
            src_shard,
            split_factor=split_factor,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=True,
            apply_h128_mid=False,
        )
        y_sum += _moe_shard_forward_fp32(
            x,
            sub,
            expert_id=0,
            hidden_size=hidden_size,
            intermediate=sub_inter,
            gated=True,
            activation="silu",
            clamp_scale=0.0,
            apply_h128_in=True,
            apply_h128_mid=False,
            lut_u16=lut_u16,
            sign_xor_mode="hash_msb_d2",
        )
    rel_err = float((y_sum - y_ref).abs().max().item()) / max(float(y_ref.abs().max().item()), 1e-6)
    assert rel_err < 1e-5


# ---------------------------------------------------------------------------
# 2. Real model metadata & header verification (GLM-5.4, Flash-422B, Nano-95B)
# ---------------------------------------------------------------------------


def test_real_model_metadata_contracts(tmp_path: Path) -> None:
    # A. GLM-5.4 3.30 bpw: tp_degree=4, I_global=2048 -> I_src=512 -> TP=8 (I_local=256)
    glm_dir = _write_manifest_checkpoint(
        tmp_path / "glm54_330",
        tp_degree=4,
        layers=(3, 4),
        num_experts=256,
        hidden_in=6144,
        intermediate=512,
        gated=True,
        activation="silu",
        apply_h128_mid=True,
    )
    glm_src = detect_bvt_checkpoint(glm_dir, expected_layers=(3, 4), world_size=8)
    assert glm_src is not None
    assert glm_src.split_factor_for(4) == 1
    assert glm_src.split_factor_for(8) == 2
    assert glm_src.supports_world_size(4)
    assert glm_src.supports_world_size(8)
    assert not glm_src.supports_world_size(2)
    assert not glm_src.supports_world_size(6)
    entry_r5, sf, sub_idx = glm_src.resolve_source_shard(3, tp_rank=5, world_size=8)
    assert (entry_r5.rank, sf, sub_idx) == (2, 2, 1)

    # B. NemoChonk-Flash-422B 2.55 bpw: tp_degree=2, I_global=7168 -> I_src=3584 -> TP=4, 8
    flash_dir = _write_manifest_checkpoint(
        tmp_path / "flash422b_255",
        tp_degree=2,
        layers=(5,),
        num_experts=512,
        hidden_in=1536,
        intermediate=3584,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
        apply_h128_mid=True,
    )
    flash_src = detect_bvt_checkpoint(flash_dir, expected_layers=(5,), world_size=8)
    assert flash_src is not None
    assert flash_src.split_factor_for(2) == 1
    assert flash_src.split_factor_for(4) == 2
    assert flash_src.split_factor_for(8) == 4
    assert not flash_src.supports_world_size(1)

    # C. NemoChonk-Nano-95B 3.00 bpw: tp_degree=1, I_global=4096 -> TP=1, 2, 4, 8 + real byte_ledger
    nano_ledger = {
        "total_weights": 3221225472,
        "w1_codes_bytes": 708575232,
        "w2_codes_bytes": 671416320,
        "w1_row_scales_bytes": 4194304,
        "w2_row_scales_bytes": 786432,
        "metadata_bytes": 9216,
        "total_resident_bytes": 1384981504,
        "lut_bytes": 8192,
    }
    nano_dir = _write_manifest_checkpoint(
        tmp_path / "nano95b_300",
        tp_degree=1,
        layers=(5, 7),
        num_experts=512,
        hidden_in=768,
        intermediate=4096,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
        apply_h128_mid=True,
        byte_ledger=nano_ledger,
    )
    nano_src = detect_bvt_checkpoint(nano_dir, expected_layers=(5, 7), world_size=8)
    assert nano_src is not None
    sharded_per_layer = 708575232 + 671416320 + 4194304
    replicated_per_layer = 786432 + 9216 + 8192
    for ws in (1, 2, 4, 8):
        assert nano_src.split_factor_for(ws) == ws
        expected_bytes = 2 * (sharded_per_layer // ws + replicated_per_layer)
        assert estimate_bvt_rank_bytes(nano_src, rank=ws - 1, world_size=ws) == expected_bytes


# ---------------------------------------------------------------------------
# 3. Fail-closed negative tests
# ---------------------------------------------------------------------------


def test_fail_closed_negative_cases(tmp_path: Path) -> None:
    # 1. world_size < tp_degree (cannot merge distinct w2_row_scales)
    d_tp4 = _write_manifest_checkpoint(tmp_path / "tp4", tp_degree=4, intermediate=512)
    with pytest.raises(ValueError, match="cannot be merged"):
        detect_bvt_checkpoint(d_tp4, world_size=2)

    # 2. Non-divisor world_size=6 for tp_degree=4
    with pytest.raises(ValueError, match="does not evenly divide"):
        detect_bvt_checkpoint(d_tp4, world_size=6)

    # 3. DS-4.1 I=2304 at TP=8 -> I_sub=288 (%128 != 0) MUST fail closed!
    d_ds41 = _write_manifest_checkpoint(
        tmp_path / "ds41_tp1",
        tp_degree=1,
        num_experts=256,
        hidden_in=7168,
        intermediate=2304,
        apply_h128_mid=True,
    )
    ds_src = detect_bvt_checkpoint(d_ds41, world_size=1)
    assert ds_src is not None
    for ok_ws in (1, 2, 3, 6):
        assert ds_src.supports_world_size(ok_ws)
    for bad_ws in (4, 8):
        assert not ds_src.supports_world_size(bad_ws)
        with pytest.raises(ValueError, match="violating alignment"):
            detect_bvt_checkpoint(d_ds41, world_size=bad_ws)

    # 4. I_sub < 128 fails closed
    d_small = _write_manifest_checkpoint(
        tmp_path / "small_i", tp_degree=1, intermediate=128, apply_h128_mid=False
    )
    with pytest.raises(ValueError, match="violating alignment"):
        detect_bvt_checkpoint(d_small, world_size=2)

    # 5. Legacy tile_layout != "hyb_n32k64" MUST fail closed when S > 1 (but pass at S == 1!)
    for legacy_layout in ("n16k128", "hyb_4x32", None):
        d_leg = _write_manifest_checkpoint(
            tmp_path / f"legacy_{legacy_layout}",
            tp_degree=2,
            intermediate=512,
            tile_layout=legacy_layout,
        )
        assert detect_bvt_checkpoint(d_leg, world_size=2) is not None
        with pytest.raises(ValueError, match="hyb_n32k64"):
            detect_bvt_checkpoint(d_leg, world_size=4)

    # 6. Unexpected extra tensor key MUST fail closed when S > 1
    d_extra = _write_manifest_checkpoint(
        tmp_path / "extra_key",
        tp_degree=1,
        intermediate=512,
        extra_key_mapping={"mystery_per_channel_bias": "model.layers.3.mystery"},
    )
    assert detect_bvt_checkpoint(d_extra, world_size=1) is not None
    with pytest.raises(ValueError, match="unexpected tensor keys"):
        detect_bvt_checkpoint(d_extra, world_size=2)

    # 7. w2_output_h512_fused=True MUST fail closed when S > 1
    d_h512 = _write_manifest_checkpoint(
        tmp_path / "h512", tp_degree=1, intermediate=512, w2_output_h512_fused=True
    )
    with pytest.raises(ValueError, match="w2_output_h512_fused"):
        detect_bvt_checkpoint(d_h512, world_size=2)

    # 8. Dual-plane Vernier rate with wrong sign_xor_mode MUST fail closed
    shard_bad, _ = _build_synthetic_n32k64_shard(
        num_experts=2,
        hidden_size=256,
        intermediate=256,
        gated=True,
        w1_rates=[8, 5],
        w2_rates=[5, 6],
        sign_xor_mode="pair_msb_swap",
    )
    with pytest.raises(ValueError, match="pair_msb_swap"):
        slice_bvt_n32k64_shard(
            shard_bad,
            split_factor=2,
            sub_idx=0,
            num_experts=2,
            hidden_size=256,
            src_intermediate=256,
            gated=True,
            sign_xor_mode="hash_msb_d2",
        )

    # 9. Corrupt/overlapping offsets MUST fail closed
    shard_corrupt = dict(shard_bad)
    shard_corrupt["w1_expert_offsets"] = torch.tensor([0, 0], dtype=torch.int64)
    with pytest.raises(ValueError, match="Invalid w1_expert_offsets"):
        slice_bvt_n32k64_shard(
            shard_corrupt,
            split_factor=2,
            sub_idx=0,
            num_experts=2,
            hidden_size=256,
            src_intermediate=256,
            gated=True,
            sign_xor_mode="pair_msb_swap",
        )


# ---------------------------------------------------------------------------
# 4. Exact estimate_bvt_rank_bytes + load_bvt_pair8k_layer streaming test
# ---------------------------------------------------------------------------


def test_estimate_bvt_rank_bytes_matches_exact_sliced_safetensors_bytes(tmp_path: Path) -> None:
    """Without byte_ledger (GLM-5.4 layout), safetensors header sizing matches exact sliced bytes."""
    num_experts = 6
    hidden_size = 256
    src_inter = 1024
    shard_l3, _ = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=[0, 1, 3, 5, 6, 7],
        w2_rates=[7, 6, 5, 3, 1, 0],
        seed=505,
    )
    shard_l4, _ = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=[3, 5, 6, 6, 5, 3],
        w2_rates=[5, 6, 6, 5, 3, 3],
        seed=606,
    )
    ckpt_dir = _write_manifest_checkpoint(
        tmp_path / "real_sf_ckpt",
        tp_degree=1,
        layers=(3, 4),
        num_experts=num_experts,
        hidden_in=hidden_size,
        intermediate=src_inter,
        gated=True,
        real_shards={(3, 0): shard_l3, (4, 0): shard_l4},
        byte_ledger=None,
    )
    src = detect_bvt_checkpoint(ckpt_dir, expected_layers=(3, 4), world_size=1)
    assert src is not None

    for ws in (2, 4, 8):
        est = estimate_bvt_rank_bytes(src, rank=ws - 1, world_size=ws)
        actual = 0
        for sh in (shard_l3, shard_l4):
            sliced = slice_bvt_n32k64_shard(
                sh,
                split_factor=ws,
                sub_idx=ws - 1,
                num_experts=num_experts,
                hidden_size=hidden_size,
                src_intermediate=src_inter,
                gated=True,
            )
            actual += sum(t.numel() * t.element_size() for t in sliced.values())
        assert est == actual, f"ws={ws}: est={est} != actual={actual}"

    # Verify strict monotonic decrease as TP increases
    b2 = estimate_bvt_rank_bytes(src, rank=0, world_size=2)
    b4 = estimate_bvt_rank_bytes(src, rank=0, world_size=4)
    b8 = estimate_bvt_rank_bytes(src, rank=0, world_size=8)
    assert b2 > b4 > b8


def test_load_bvt_pair8k_layer_streams_and_slices_bit_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify load_bvt_pair8k_layer maps (layer, tp_rank // S), slices sub_idx, and passes exact args."""
    num_experts = 4
    hidden_size = 256
    src_inter = 512
    # Two source ranks (tp_degree=2), serving at world_size=4 (S=2, local_inter=256)
    shard_r0, _ = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=[0, 3, 5, 7],
        w2_rates=[1, 5, 6, 7],
        seed=701,
    )
    shard_r1, _ = _build_synthetic_n32k64_shard(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate=src_inter,
        gated=True,
        w1_rates=[1, 5, 6, 3],
        w2_rates=[3, 6, 7, 5],
        seed=702,
    )
    ckpt_dir = _write_manifest_checkpoint(
        tmp_path / "stream_ckpt",
        tp_degree=2,
        layers=(3,),
        num_experts=num_experts,
        hidden_in=hidden_size,
        intermediate=src_inter,
        gated=True,
        real_shards={(3, 0): shard_r0, (3, 1): shard_r1},
    )
    src = detect_bvt_checkpoint(ckpt_dir, expected_layers=(3,), world_size=4)
    assert src is not None

    captured: list[dict[str, Any]] = []

    class _FakeRuntime:
        persistent_tensors = ()

        def __init__(self, tensors, metadata, **kwargs):
            self.tensors = dict(tensors)
            self.metadata = dict(metadata)
            self.kwargs = dict(kwargs)
            self.sidecar_manifest_sha256 = ""

    def _fake_prepare(runtime, meta_str, *, top_k, global_intermediate_size):
        captured.append(
            {
                "runtime": runtime,
                "meta_str": dict(meta_str),
                "top_k": top_k,
                "global_intermediate_size": global_intermediate_size,
            }
        )
        return types.SimpleNamespace(_impl=types.SimpleNamespace(representation=None))

    @contextmanager
    def _fake_transient_scope():
        yield

    # Stub b12x & packer modules so the full CPU loader executes without CUDA/b12x
    b12x_rt_mod = types.ModuleType("b12x.moe._shared.p8.bvt33.runtime")
    b12x_rt_mod.Bvt33Pair8kNativeTPMoE = _FakeRuntime  # type: ignore[attr-defined]
    b12x_prep_mod = types.ModuleType("b12x.moe.fused_moe.trellismx_p8")
    b12x_prep_mod.prepare_trellismx_bvt32_experts = _fake_prepare  # type: ignore[attr-defined]
    packer_mod = types.ModuleType("hyperflare_recipes.components.tiered_moe.packer")
    packer_mod.layer_transient_scope = _fake_transient_scope  # type: ignore[attr-defined]

    for mod_name, mod_obj in (
        ("b12x", types.ModuleType("b12x")),
        ("b12x.moe", types.ModuleType("b12x.moe")),
        ("b12x.moe._shared", types.ModuleType("b12x.moe._shared")),
        ("b12x.moe._shared.p8", types.ModuleType("b12x.moe._shared.p8")),
        ("b12x.moe._shared.p8.bvt33", types.ModuleType("b12x.moe._shared.p8.bvt33")),
        ("b12x.moe._shared.p8.bvt33.runtime", b12x_rt_mod),
        ("b12x.moe.fused_moe", types.ModuleType("b12x.moe.fused_moe")),
        ("b12x.moe.fused_moe.trellismx_p8", b12x_prep_mod),
        ("hyperflare_recipes.components.tiered_moe", types.ModuleType("hyperflare_recipes.components.tiered_moe")),
        ("hyperflare_recipes.components.tiered_moe.packer", packer_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    for tp_rank in range(4):
        captured.clear()
        load_bvt_pair8k_layer(
            src,
            layer=3,
            tp_rank=tp_rank,
            world_size=4,
            device=torch.device("cpu"),
            num_experts=num_experts,
            top_k=2,
            hidden_size=hidden_size,
            local_intermediate_size=256,
            global_intermediate_size=1024,
        )
        assert len(captured) == 1
        rec = captured[0]
        rt = rec["runtime"]
        assert rt.kwargs["tp_rank"] == tp_rank
        assert rt.kwargs["world_size"] == 4
        assert rt.kwargs["intermediate"] == 256
        assert rec["global_intermediate_size"] == 1024
        assert rec["meta_str"]["tp_size"] == "4"
        assert rec["meta_str"]["rank"] == str(tp_rank)

        parent_shard = shard_r0 if tp_rank < 2 else shard_r1
        expected = slice_bvt_n32k64_shard(
            parent_shard,
            split_factor=2,
            sub_idx=tp_rank % 2,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            gated=True,
        )
        assert set(rt.tensors.keys()) == set(expected.keys())
        for k, exp_t in expected.items():
            assert torch.equal(rt.tensors[k], exp_t), f"Mismatch on rank={tp_rank} key={k}"
