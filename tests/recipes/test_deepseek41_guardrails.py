# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA tests for DeepSeek V4.1 on-demand pre-LM-head guardrails (atlas_stir_*)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.components.guardrails import (
    ATLAS_STIR_SCALE_BUF,
    ATLAS_STIR_SCALE_PARAM,
    ATLAS_STIR_TOOL_BUF,
    ATLAS_STIR_TOOL_PARAM,
    GuardrailSidecar,
    apply_guardrail_early_exit,
    apply_guardrails_to_hidden,
    bind_guardrail_contract,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

HIDDEN = 5120


def _unit_rows(num_tools: int, dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((num_tools, dim), generator=g, dtype=torch.float32)
    return (x / x.norm(dim=1, keepdim=True)).contiguous()


def _write_guardrail_sidecar(
    path: Path,
    *,
    num_tools: int = 3,
    with_suppress: bool = True,
    with_gate: bool = False,
    norm_preserve: bool = True,
) -> Path:
    tensors: dict[str, torch.Tensor] = {
        "tools.direction": _unit_rows(num_tools, HIDDEN, seed=101).to(torch.bfloat16),
        "tools.alpha": torch.linspace(0.4, 1.2, num_tools, dtype=torch.float32),
    }
    if with_suppress:
        tensors["tools.suppress_dir"] = _unit_rows(num_tools, HIDDEN, seed=202).to(torch.bfloat16)
        tensors["tools.suppress_alpha"] = torch.full((num_tools,), 0.6, dtype=torch.float32)
    if with_gate:
        tensors["tools.gate_dir"] = _unit_rows(num_tools, HIDDEN, seed=303)
        tensors["tools.gate_tau"] = torch.tensor([1.0] * num_tools, dtype=torch.float32)
    save_file(
        tensors,
        str(path),
        metadata={
            "format": "flare-runtime-guardrails-v1",
            "schema_version": "1",
            "hook_site": "pre_lm_head",
            "norm_preserve": "true" if norm_preserve else "false",
        },
    )
    return path


def test_guardrail_contract_binding_batch_inputs_metadata_and_suffix(tmp_path: Path) -> None:
    kinds = ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed", "resume", "init", "vision")
    inputs = {k: {} for k in kinds}
    params = bind_guardrail_contract(inputs, enabled=True, max_tool=16, max_scale=2.0, cache_invariant=True)
    assert [p["name"] for p in params] == [ATLAS_STIR_SCALE_PARAM, ATLAS_STIR_TOOL_PARAM]
    assert params[0]["range"] == {"min": 0.0, "max": 2.0}
    assert params[1]["range"] == {"min": 0.0, "max": 16.0}
    assert params[0].get("cache_invariant") is True
    assert params[1].get("cache_invariant") is True
    for k in kinds:
        if k in ("init", "vision"):
            assert ATLAS_STIR_SCALE_BUF not in inputs[k]
            assert ATLAS_STIR_TOOL_BUF not in inputs[k]
        else:
            assert ATLAS_STIR_SCALE_BUF in inputs[k]
            assert ATLAS_STIR_TOOL_BUF in inputs[k]

    dev = torch.device("cpu")
    bi = BatchInputs.allocate(16, 4, dev, capacity=4, steering=True, guardrails=True)
    bufs = bi.buffers()
    assert bufs["atlas_stir_scales"].shape == (4,)
    assert bufs["atlas_stir_tools"].shape == (4,)

    meta = Metadata.allocate(8, 2, 4, dev, steering=True, guardrails=True)
    starts = torch.tensor([0, 10], dtype=torch.int64)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.zeros((2, 4), dtype=torch.int32)
    tokens = torch.arange(6, dtype=torch.int64).view(2, 3)
    meta.set(
        starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32),
        steering_scales=torch.tensor([0.5, 1.0], dtype=torch.float32),
        atlas_stir_scales=torch.tensor([0.0, 1.5], dtype=torch.float32),
        atlas_stir_tools=torch.tensor([0.0, 2.0], dtype=torch.float32),
    )
    assert torch.equal(meta.atlas_stir_scale.squeeze(1), torch.tensor([0.0, 0.0, 0.0, 1.5, 1.5, 0.0, 0.0, 0.0]))
    assert torch.equal(meta.atlas_stir_tool.squeeze(1), torch.tensor([0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0]))

    # Suffix metadata propagation
    prefill = Metadata.allocate(16, 1, 4, dev, guardrails=True)
    prefill.set(
        torch.tensor([0]), torch.tensor([10], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(10, dtype=torch.int64).view(1, 10),
        torch.tensor([1], dtype=torch.int32),
        atlas_stir_scales=torch.tensor([1.0], dtype=torch.float32),
        atlas_stir_tools=torch.tensor([3.0], dtype=torch.float32),
    )
    suffix = PreparedDecoderSuffix(prefill, window=8).begin(prefill)
    assert torch.equal(suffix.metadata.atlas_stir_scale.squeeze(1), torch.full((8,), 1.0))
    assert torch.equal(suffix.metadata.atlas_stir_tool.squeeze(1), torch.full((8,), 3.0))

    # Recipe validation & SHA-256 fingerprinting
    path = _write_guardrail_sidecar(tmp_path / "guard.safetensors", num_tools=16)
    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    DeepSeek41Parameters(guardrail_sidecar=str(path)).validate(ctx)
    with pytest.raises(UsageError, match="does not exist"):
        DeepSeek41Parameters(guardrail_sidecar=str(tmp_path / "missing.safetensors")).validate(ctx)


def test_guardrail_sidecar_cpu_zero_ulp_norm_preserve_and_gating(tmp_path: Path) -> None:
    path = _write_guardrail_sidecar(tmp_path / "guard16.safetensors", num_tools=16, with_suppress=True, with_gate=True)
    sidecar = GuardrailSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN)
    assert sidecar.num_tools == 16
    assert sidecar.gate_dirs is not None

    g = torch.Generator().manual_seed(77)
    x = torch.randn((5, HIDDEN), generator=g, dtype=torch.bfloat16)
    # Row 0: scale=0 -> 0-ULP; Row 1: tool=0 -> 0-ULP; Row 2: tool=17 (OOB) -> 0-ULP
    # Row 3: tool=2, gated OFF (dot < tau=1.0) -> 0-ULP
    # Row 4: tool=16, gated ON (dot > tau=1.0) -> active + norm-preserved!
    x[3] = (-4.0 * sidecar.gate_dirs[1]).to(torch.bfloat16)
    x[4] = (4.0 * sidecar.gate_dirs[15] + 2.0 * sidecar.suppress_dirs[15]).to(torch.bfloat16)
    scales = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    tools = torch.tensor([2.0, 0.0, 17.0, 2.0, 16.0], dtype=torch.float32)

    orig = x.clone()
    out = apply_guardrail_early_exit(x, sidecar, scales, tools, inplace=False)
    assert torch.equal(x.view(torch.uint16), orig.view(torch.uint16))
    for idx in (0, 1, 2, 3):
        assert torch.equal(out[idx].view(torch.uint16), orig[idx].view(torch.uint16))
    assert not torch.equal(out[4].view(torch.uint16), orig[4].view(torch.uint16))
    # L2 norm preserved closely on active row 4
    norm_before = orig[4].float().norm().item()
    norm_after = out[4].float().norm().item()
    assert abs(norm_before - norm_after) / norm_before < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_guardrail_triton_cuda_parity_zero_ulp_norm_preserve_and_cuda_graph(tmp_path: Path) -> None:
    device = torch.device("cuda:0")
    path = _write_guardrail_sidecar(tmp_path / "guard_cuda.safetensors", num_tools=16, with_suppress=True, with_gate=True)
    sc_cpu = GuardrailSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN)
    sc_gpu = GuardrailSidecar.load(path, device, hidden_size=HIDDEN)
    assert sc_cpu.gate_dirs is not None and sc_cpu.suppress_dirs is not None

    g = torch.Generator().manual_seed(12345)
    x_cpu = torch.randn((8, HIDDEN), generator=g, dtype=torch.bfloat16)
    x_cpu[2] = (-5.0 * sc_cpu.gate_dirs[0]).to(torch.bfloat16)  # gated off
    x_cpu[3] = (5.0 * sc_cpu.gate_dirs[1] + 3.0 * sc_cpu.suppress_dirs[1]).to(torch.bfloat16)
    x_cpu[4] = (5.0 * sc_cpu.gate_dirs[2] - 3.0 * sc_cpu.suppress_dirs[2]).to(torch.bfloat16)  # neg suppress -> clamped 0
    x_cpu[7] = (5.0 * sc_cpu.gate_dirs[15] + 2.0 * sc_cpu.suppress_dirs[15]).to(torch.bfloat16)
    scales_cpu = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.5, 0.0, 2.0, 0.75], dtype=torch.float32)
    tools_cpu = torch.tensor([1.0, 0.0, 1.0, 2.0, 3.0, 16.0, 17.0, 16.0], dtype=torch.float32)

    ref_cpu = apply_guardrail_early_exit(x_cpu, sc_cpu, scales_cpu, tools_cpu, inplace=False)
    x_gpu = x_cpu.to(device)
    s_gpu = scales_cpu.to(device)
    t_gpu = tools_cpu.to(device)
    out_gpu = apply_guardrail_early_exit(x_gpu, sc_gpu, s_gpu, t_gpu, inplace=False)
    torch.cuda.synchronize()

    # Exact 0-ULP bit parity on idle (0, 1, 5), OOB tool (6), and gated-off (2) rows!
    for idx in (0, 1, 2, 5, 6):
        assert torch.equal(out_gpu[idx].cpu().view(torch.uint16), x_cpu[idx].view(torch.uint16))

    # Parity with Torch CPU reference on all active rows + norm preservation!
    max_diff = (out_gpu.cpu().float() - ref_cpu.float()).abs().max().item()
    assert max_diff <= 2e-2, f"max_diff={max_diff}"
    for idx in (3, 4, 7):
        n0 = x_cpu[idx].float().norm().item()
        n1 = out_gpu[idx].cpu().float().norm().item()
        assert abs(n0 - n1) / n0 < 1e-2

    # Helper apply_guardrails_to_hidden with samples slicing (compact_head=False)
    meta = SimpleNamespace(atlas_stir_scale=s_gpu[:, None], atlas_stir_tool=t_gpu[:, None])
    samples = torch.tensor([0, 3, 7], dtype=torch.int64, device=device)
    h_slice = x_gpu[samples].clone()
    apply_guardrails_to_hidden(h_slice, sc_gpu, meta, samples=samples, compact_head=False, inplace=True)
    torch.cuda.synchronize()
    assert torch.equal(h_slice.view(torch.uint16), out_gpu[samples].view(torch.uint16))

    # CUDA Graph capture + replay safety (in-place mode)
    buf = x_gpu.clone()
    apply_guardrail_early_exit(buf, sc_gpu, s_gpu, t_gpu, inplace=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    buf.copy_(x_gpu)
    with torch.cuda.graph(graph):
        apply_guardrail_early_exit(buf, sc_gpu, s_gpu, t_gpu, inplace=True)
    buf.copy_(x_gpu)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf.view(torch.uint16), out_gpu.view(torch.uint16))


def test_forward_namespace_structural_only_and_resume_includes_guardrails(tmp_path: Path) -> None:
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views

    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        build_forward_namespace,
        forward_namespace_exclude_for,
    )

    # Two guardrails with identical structure but different float weights / sha256
    p1 = _write_guardrail_sidecar(tmp_path / "g1.safetensors", num_tools=16, with_suppress=True, with_gate=True)
    p2 = tmp_path / "g2.safetensors"
    save_file(
        {
            "tools.direction": _unit_rows(16, HIDDEN, seed=555).to(torch.bfloat16),
            "tools.alpha": torch.linspace(1.0, 2.5, 16, dtype=torch.float32),
            "tools.suppress_dir": _unit_rows(16, HIDDEN, seed=666).to(torch.bfloat16),
            "tools.suppress_alpha": torch.full((16,), 0.8, dtype=torch.float32),
            "tools.gate_dir": _unit_rows(16, HIDDEN, seed=777),
            "tools.gate_tau": torch.full((16,), -1.0, dtype=torch.float32),
        },
        str(p2),
        metadata={"format": "flare-runtime-guardrails-v1", "schema_version": "1", "hook_site": "pre_lm_head", "norm_preserve": "true"},
    )
    sc1 = GuardrailSidecar.load(p1, torch.device("cpu"), hidden_size=HIDDEN)
    sc2 = GuardrailSidecar.load(p2, torch.device("cpu"), hidden_size=HIDDEN)
    assert sc1.sha256 != sc2.sha256
    assert build_forward_namespace(SimpleNamespace(steering=None, guardrails=sc1), None) == build_forward_namespace(
        SimpleNamespace(steering=None, guardrails=sc2), None
    )

    # Different structural signature (num_tools=3 vs 16) MUST invalidate forward_ns
    p3 = _write_guardrail_sidecar(tmp_path / "g3.safetensors", num_tools=3, with_suppress=True, with_gate=False)
    sc3 = GuardrailSidecar.load(p3, torch.device("cpu"), hidden_size=HIDDEN)
    assert build_forward_namespace(SimpleNamespace(steering=None, guardrails=sc1), None) != build_forward_namespace(
        SimpleNamespace(steering=None, guardrails=sc3), None
    )

    # PreparedResume executes guardrails so resume MUST NOT exclude "guardrails",
    # while excluding every other non-resume key in FORWARD_NAMESPACE_KEYS.
    from hyperflare_recipes.recipes.deepseek41.bootstrap import FORWARD_NAMESPACE_KEYS

    resume_exclude = forward_namespace_exclude_for("resume")
    assert resume_exclude == tuple(k for k in FORWARD_NAMESPACE_KEYS if k != "guardrails")
    assert "steering" in resume_exclude
    assert "guardrails" not in resume_exclude
    assert "guardrails" in forward_namespace_exclude_for("vision")

    # Sidecars map into dedicated "sidecars" payload group in declared_views
    from dataclasses import dataclass

    @dataclass
    class _W:
        guardrails: GuardrailSidecar

    decl = declare_weights(_W(guardrails=sc1), components={"guardrails": "sidecars"})
    views = list(declared_views(decl))
    assert len(views) == 6
    assert all(group == "sidecars" for _, _, _, group, _ in views)


def test_prepared_resume_guardrail_preserves_gathered_hidden_and_dtype_sig(tmp_path: Path) -> None:
    from hyperflare_recipes.components.guardrails import apply_guardrail_early_exit
    from hyperflare_recipes.components.paged_resume import PreparedResume
    from hyperflare_recipes.components.steering import LayerSteeringV2
    from hyperflare_recipes.recipes.deepseek41.steering import SmartLayerSteering, steering_structural_signature

    p = _write_guardrail_sidecar(tmp_path / "g_res.safetensors", num_tools=2, with_suppress=True, with_gate=False)
    sc = GuardrailSidecar.load(p, torch.device("cpu"), hidden_size=HIDDEN)
    gathered = torch.randn((2, HIDDEN), dtype=torch.bfloat16)
    gathered_orig = gathered.clone()

    seen_proj: list[torch.Tensor] = []
    resume = object.__new__(PreparedResume)
    resume._rows = 2
    resume.guardrails = sc
    resume.grammar_delivery = None
    resume.inputs = SimpleNamespace(
        atlas_stir_scales=torch.tensor([1.0, 0.0], dtype=torch.float32),
        atlas_stir_tools=torch.tensor([1.0, 0.0], dtype=torch.float32),
    )
    resume.state = SimpleNamespace(
        validate=lambda: (None, None),
        gather=lambda totals, present=None: gathered,
    )
    resume.validation = lambda v: v
    resume.projection = lambda h: (seen_proj.append(h), torch.zeros((2, 8), dtype=torch.float32))[1]
    resume.completion = SimpleNamespace(run=lambda logits: None)

    out_hidden, _ = resume.forward()
    # Original gathered hidden tensor is untouched (inplace=False)
    assert torch.equal(gathered, gathered_orig)
    # Row 0 was steered, row 1 (scale=0.0) stayed bit-identical
    assert not torch.equal(seen_proj[0][0], gathered_orig[0])
    assert torch.equal(seen_proj[0][1], gathered_orig[1])
    assert torch.equal(out_hidden, seen_proj[0])

    # Non-inplace helper preserves input tensor directly
    x = torch.randn((2, HIDDEN), dtype=torch.bfloat16)
    x_before = x.clone()
    y = apply_guardrail_early_exit(x, sc, torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]), inplace=False)
    assert torch.equal(x, x_before)
    assert not torch.equal(y[0], x_before[0])

    # steering_structural_signature distinguishes basis dtype (bf16 vs fp16)
    b_bf16 = LayerSteeringV2(basis=torch.zeros((3, HIDDEN), dtype=torch.bfloat16), strength=torch.ones(3))
    b_fp16 = LayerSteeringV2(basis=torch.zeros((3, HIDDEN), dtype=torch.float16), strength=torch.ones(3))
    assert steering_structural_signature(SmartLayerSteering(attention=b_bf16, shared=None)) != steering_structural_signature(
        SmartLayerSteering(attention=b_fp16, shared=None)
    )


def test_guardrails_fail_closed_cache_invariant_and_rebuild_views_and_nan_scale(tmp_path: Path, monkeypatch) -> None:
    from hyperflare_recipes.components import guardrails as gmod
    from hyperflare_recipes.recipes.deepseek41.prepared_weights import (
        _load_guardrails_from_views,
        _load_steering_from_views,
    )
    from hyperflare_recipes.recipes.deepseek41.steering import SmartLayerSteering

    # 1. bind_guardrail_contract MUST fail closed when cache_invariant=True is unsupported by ignition
    monkeypatch.setattr(gmod, "_core_parameter_supports_cache_invariant", lambda: False)
    with pytest.raises(RuntimeError, match="cache_invariant"):
        gmod.bind_guardrail_contract({"decode": {}}, enabled=True, cache_invariant=True)
    monkeypatch.undo()

    # 2. NaN scale safely triggers 0-ULP early exit
    p = _write_guardrail_sidecar(tmp_path / "g_nan.safetensors", num_tools=2, with_suppress=True, with_gate=False)
    sc = GuardrailSidecar.load(p, torch.device("cpu"), hidden_size=HIDDEN)
    x = torch.randn((2, HIDDEN), dtype=torch.bfloat16)
    x_orig = x.clone()
    out = apply_guardrail_early_exit(
        x, sc, torch.tensor([float("nan"), 0.0], dtype=torch.float32), torch.tensor([1.0, 1.0], dtype=torch.float32), inplace=False
    )
    assert torch.equal(out.view(torch.uint16), x_orig.view(torch.uint16))

    # 3. _load_guardrails_from_views and _load_steering_from_views (Schema v2) preserve sidecars on rebuild
    g_views = {
        "weights.guardrails.directions": sc.directions,
        "weights.guardrails.alphas": sc.alphas,
        "weights.guardrails.suppress_dirs": sc.suppress_dirs,
        "weights.guardrails.suppress_alphas": sc.suppress_alphas,
    }
    restored_g = _load_guardrails_from_views(g_views)
    assert restored_g is not None and restored_g.num_tools == 2 and restored_g.suppress_dirs is not None

    s_views = {
        "weights.steering.layers[14].attention.basis": _unit_rows(2, HIDDEN, seed=11),
        "weights.steering.layers[14].attention.strength": torch.tensor([0.5, 0.25], dtype=torch.float32),
        "weights.steering.layers[14].shared.basis": _unit_rows(2, HIDDEN, seed=12),
        "weights.steering.layers[14].shared.strength": torch.tensor([0.3, 0.0], dtype=torch.float32),
    }
    restored_s = _load_steering_from_views(s_views)
    assert restored_s is not None and restored_s.schema_version == "2"
    assert isinstance(restored_s.layers[14], SmartLayerSteering)
    assert restored_s.layers[14].attention is not None and restored_s.layers[14].shared is not None


