# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA tests for DeepSeek V4.1 Schema-v2 Smart Steering (rank 1..3, oblique, clamping, gating)."""

from __future__ import annotations

from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components.steering import project_subspace_steering
from hyperflare_recipes.recipes.deepseek41.steering import (
    SmartLayerSteering,
    SteeringSidecar,
    steer_attention,
    steer_shared_expert,
    steering_structural_signature,
)

HIDDEN = 5120


def _orthonormal_rows(rank: int, dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn((rank, dim), generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw.t(), mode="reduced")
    return q.t().contiguous()


def _unit_vec(dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn((dim,), generator=g, dtype=torch.float32)
    return (v / v.norm()).contiguous()


def _write_smart_v2_sidecar(
    path: Path,
    *,
    layers: tuple[int, ...] = (12, 20),
    rank: int = 3,
    with_oblique: bool = True,
    with_gate: bool = True,
    clamp_negative: bool = True,
    with_gain: bool = True,
    with_shared: bool = False,
) -> Path:
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        p = f"layers.{layer}."
        tensors[p + "basis"] = _orthonormal_rows(rank, HIDDEN, seed=100 + layer)
        tensors[p + "strength"] = torch.linspace(0.4, 0.9, rank, dtype=torch.float32)
        if with_oblique:
            tensors[p + "read_basis"] = _orthonormal_rows(rank, HIDDEN, seed=200 + layer)
        if with_gate:
            tensors[p + "gate_dir"] = _unit_vec(HIDDEN, seed=300 + layer)
            # tau=1.5, beta=6.0, clamp_negative=1.0/0.0
            tensors[p + "gate_params"] = torch.tensor(
                [1.5, 6.0, 1.0 if clamp_negative else 0.0], dtype=torch.float32
            )
        elif clamp_negative:
            tensors[p + "clamp_negative"] = torch.tensor(1.0, dtype=torch.float32)
        if with_gain:
            g = torch.Generator().manual_seed(400 + layer)
            tensors[p + "attn_row_gain"] = (
                torch.ones((HIDDEN,), dtype=torch.float32)
                + 0.02 * torch.randn((HIDDEN,), generator=g, dtype=torch.float32)
            ).to(torch.bfloat16)
        if with_shared:
            tensors[p + "shared_basis"] = _orthonormal_rows(1, HIDDEN, seed=500 + layer)
            tensors[p + "shared_strength"] = torch.tensor(0.5, dtype=torch.float32)
    save_file(
        tensors,
        str(path),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2", "read_site": "post_o_proj"},
    )
    return path


def test_smart_v2_loader_validation_and_shared_partial_guard(tmp_path: Path) -> None:
    path = _write_smart_v2_sidecar(tmp_path / "smart_v2.safetensors", with_shared=True)
    sc = SteeringSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN, layer_count=40)
    assert sc.schema_version == "2"
    assert set(sc.layers) == {12, 20}
    assert isinstance(sc.layers[12], SmartLayerSteering)
    assert sc.layers[12].attention is not None
    assert sc.layers[12].attention.clamp_negative is True
    assert sc.layers[12].shared is not None
    # Same structural shape across layers -> identical stage template signature!
    assert steering_structural_signature(sc.layers[12]) == steering_structural_signature(sc.layers[20])

    # Reject nonlinear gating on shared_ (runs before TP all-reduce).
    bad_shared = tmp_path / "bad_shared_gate.safetensors"
    save_file(
        {
            "layers.12.shared_basis": _orthonormal_rows(1, HIDDEN, seed=1),
            "layers.12.shared_strength": torch.tensor(0.5, dtype=torch.float32),
            "layers.12.shared_gate_dir": _unit_vec(HIDDEN, seed=2),
            "layers.12.shared_gate_params": torch.tensor([0.5, 4.0, 1.0], dtype=torch.float32),
        },
        str(bad_shared),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"},
    )
    with pytest.raises(ValueError, match="unexpected DeepSeek V4.1 steering sidecar tensor key|shared-expert steering runs before TP all-reduce"):
        SteeringSidecar.load(bad_shared, torch.device("cpu"), hidden_size=HIDDEN, layer_count=40)


def test_smart_v2_one_sided_clamping_and_context_gate_zero_ulp_cpu(tmp_path: Path) -> None:
    path = _write_smart_v2_sidecar(
        tmp_path / "gated.safetensors", layers=(12,), rank=2, with_oblique=True, with_gate=True, clamp_negative=True, with_gain=False
    )
    sc = SteeringSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN, layer_count=40)
    layer = sc.layers[12]
    attn = layer.attention
    assert attn is not None and attn.gate_dir is not None and attn.read_basis is not None

    # Row 0: scale=0.0 -> 0-ULP exact
    # Row 1: scale=1.0, strong negative alignment with gate_dir (g_dot = -4.0 << tau=1.5 -> sigmoid < 1e-14 -> floored to 0.0) -> 0-ULP exact!
    # Row 2: scale=1.0, strong positive gate (g_dot = +4.0) but NEGATIVE read_basis projections -> clamped to 0.0, untouched!
    # Row 3: scale=1.0, strong positive gate AND positive read_basis projections -> steered!
    x = torch.zeros((4, HIDDEN), dtype=torch.bfloat16)
    x[0] = (3.0 * attn.gate_dir + 2.0 * attn.read_basis[0]).to(torch.bfloat16)
    x[1] = (-4.0 * attn.gate_dir + 2.0 * attn.read_basis[0]).to(torch.bfloat16)
    # Construct row 2 orthogonal to gate_dir drift: positive gate, negative read_basis
    r0 = attn.read_basis[0]
    r1 = attn.read_basis[1]
    x[2] = (5.0 * attn.gate_dir - 3.0 * r0 - 3.0 * r1).to(torch.bfloat16)
    x[3] = (5.0 * attn.gate_dir + 3.0 * r0 + 2.0 * r1).to(torch.bfloat16)
    scales = torch.tensor([[0.0], [1.0], [1.0], [1.0]], dtype=torch.float32)

    out = steer_attention(x, layer, scales)
    assert torch.equal(out[0].view(torch.uint16), x[0].view(torch.uint16))
    assert torch.equal(out[1].view(torch.uint16), x[1].view(torch.uint16))
    # Row 2 had negative projections onto read_basis -> clamped to 0!
    if float((x[2].float() @ r0).item()) <= 0.0 and float((x[2].float() @ r1).item()) <= 0.0:
        assert torch.equal(out[2].view(torch.uint16), x[2].view(torch.uint16))
    # Row 3 actively steered!
    assert not torch.equal(out[3].view(torch.uint16), x[3].view(torch.uint16))

    # Shared branch is None -> steer_shared_expert passes through or adds addend cleanly.
    addend = torch.ones_like(x)
    assert steer_shared_expert(x, layer, scales) is x
    assert torch.equal(steer_shared_expert(x, layer, scales, addend=addend), x + addend)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_smart_v2_triton_cuda_parity_zero_ulp_and_cuda_graph(tmp_path: Path) -> None:
    device = torch.device("cuda:0")
    path = _write_smart_v2_sidecar(
        tmp_path / "cuda_smart_v2.safetensors",
        layers=(15,),
        rank=3,
        with_oblique=True,
        with_gate=True,
        clamp_negative=True,
        with_gain=True,
    )
    sc_cpu = SteeringSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN, layer_count=40)
    sc_gpu = SteeringSidecar.load(path, device, hidden_size=HIDDEN, layer_count=40)
    layer_cpu = sc_cpu.layers[15]
    layer_gpu = sc_gpu.layers[15]
    attn_cpu = layer_cpu.attention
    assert attn_cpu is not None and attn_cpu.gate_dir is not None and attn_cpu.read_basis is not None

    g = torch.Generator().manual_seed(999)
    x_cpu = torch.randn((8, HIDDEN), generator=g, dtype=torch.bfloat16)
    # Row 0: scale=0; Row 1: gated off (g_dot << tau); Row 2..7: mixed positive/negative projections
    x_cpu[1] = (-5.0 * attn_cpu.gate_dir + 2.0 * attn_cpu.read_basis[0]).to(torch.bfloat16)
    x_cpu[2] = (5.0 * attn_cpu.gate_dir + 2.5 * attn_cpu.read_basis[0] - 1.5 * attn_cpu.read_basis[1] + 1.0 * attn_cpu.read_basis[2]).to(torch.bfloat16)
    scales_cpu = torch.tensor([[0.0], [1.0], [1.0], [0.5], [1.0], [0.0], [0.75], [1.0]], dtype=torch.float32)

    ref_cpu = steer_attention(x_cpu, layer_cpu, scales_cpu)
    x_gpu = x_cpu.to(device)
    scales_gpu = scales_cpu.to(device)
    out_gpu = steer_attention(x_gpu, layer_gpu, scales_gpu)
    torch.cuda.synchronize()

    # Exact 0-ULP bit parity on scale=0 (rows 0, 5) AND gated-off benign row (row 1)!
    for idx in (0, 1, 5):
        assert torch.equal(out_gpu[idx].cpu().view(torch.uint16), x_cpu[idx].view(torch.uint16))
    # Close parity with Torch CPU reference on all active rows!
    max_diff = (out_gpu.cpu().float() - ref_cpu.float()).abs().max().item()
    assert max_diff <= 2e-2, f"max_diff={max_diff}"

    # CUDA Graph capture + replay safety (in-place mode):
    buf = x_gpu.clone()
    sc_buf = scales_gpu.clone()
    # Warmup
    steer_attention(buf, layer_gpu, sc_buf, inplace=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    buf.copy_(x_gpu)
    with torch.cuda.graph(graph):
        steer_attention(buf, layer_gpu, sc_buf, inplace=True)
    buf.copy_(x_gpu)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf.view(torch.uint16), out_gpu.view(torch.uint16))
