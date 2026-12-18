# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 GPU parity, torch.compile, and CUDA-graph capture tests for PDL fusion wave components."""

from __future__ import annotations

import os

import pytest
import torch
from b12x import gemm
from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import fused_rope_nvfp4_kv
from b12x.gemm import blockscaled
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8, nvfp4
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, declare

from hyperflare_recipes.components.dense_epilogues import PreparedFusedActDown
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.mhc import PreparedMHCCombineNormMXFP8
from hyperflare_recipes.components.mlp import PreparedMLP, PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedMoeCombineNorm
from hyperflare_recipes.components.paged_attention import (
    PreparedFusedRoPENVFP4KVWriter,
    PreparedPagedAttention,
)
from hyperflare_recipes.components.weights import MLPWeights


def _requires_sm12x() -> None:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run GPU tests")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability(0)
    if major != 12:
        pytest.skip(f"SM120/SM121 required, found sm_{major}x")


def _quantize_nvfp4_linear_weight(
    w_bf16: torch.Tensor,
    *,
    act_global_scale: float = 1.0,
    global_scale_kind: str = "reciprocal",
) -> blockscaled.NVFP4LinearWeight:
    out_features, in_features = (int(d) for d in w_bf16.shape)
    device = w_bf16.device
    amax = float(w_bf16.float().abs().max().item())
    w_gs_val = (448.0 * 6.0) / max(amax, 1e-4)
    w_gs = torch.tensor([w_gs_val], dtype=torch.float32, device=device)
    q_plan = nvfp4.plan(
        out_features,
        in_features,
        invocation={"dtype": "bfloat16"},
    )
    q_out = nvfp4.allocate_outputs(q_plan, device=device)
    with PreparationSession(device=device) as q_sess:
        q_sess.prepare(
            (
                q_plan.request(
                    name="quant_w",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: nvfp4.run(
                            plan=q_plan,
                            x=w_bf16,
                            global_scale=w_gs,
                            outputs=q_out,
                        )
                    ),
                ),
            ),
            autotune=False,
        )
        nvfp4.run(plan=q_plan, x=w_bf16, global_scale=w_gs, outputs=q_out)
        torch.cuda.synchronize()
    scale_mma = as_grouped_scale_view(
        q_out.scale_storage.reshape(1, -1), out_features, in_features
    )
    stored_gs = w_gs if global_scale_kind == "reciprocal" else (1.0 / w_gs)
    act_gs = torch.tensor([act_global_scale], dtype=torch.float32, device=device)
    return blockscaled.NVFP4LinearWeight(
        values=q_out.packed_a_storage.squeeze(0).contiguous(),
        scale_mma=scale_mma,
        global_scale=stored_gs,
        global_scale_kind=global_scale_kind,
        in_features=in_features,
        out_features=out_features,
        activation_global_scale=act_gs,
    )


def _quantize_mxfp8_linear_weight(w_bf16: torch.Tensor) -> blockscaled.MXFP8LinearWeight:
    out_features, in_features = (int(d) for d in w_bf16.shape)
    device = w_bf16.device
    val_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
        out_features, in_features
    )
    values = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.full(row_shape, 127, dtype=torch.uint8, device=device)
    scale_mma = torch.full(mma_shape, 127, dtype=torch.uint8, device=device)
    rows = mxfp8.dense_rows_from_bases(values, scale_rows, scale_mma)
    mxfp8.quantize_mxfp8_rows_cute(w_bf16, rows.values, rows.scale_rows, rows.scale_mma)
    torch.cuda.synchronize()
    return blockscaled.MXFP8LinearWeight(
        weight=rows,
        in_features=in_features,
        out_features=out_features,
        padded_in_features=in_features,
    )


def _capture_and_replay(session, fn, *args):
    fn(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with session.capture(), torch.cuda.graph(graph):
        out = fn(*args)
    alloc_before = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == alloc_before
    return out


def test_fused_rope_nvfp4_kv_writer_and_paged_attention_readback_cuda() -> None:
    _requires_sm12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(11)

    m, hq, hkv, d, p = 4, 16, 4, 128, 64
    num_pages = 4
    q = torch.randn((m, hq, d), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((m, hkv, d), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((m, hkv, d), dtype=torch.bfloat16, device=device) * 0.5
    q_out = torch.empty_like(q)
    k_cache = torch.zeros((num_pages, p, hkv, d // 2), dtype=torch.uint8, device=device)
    v_cache = torch.zeros((num_pages, p, hkv, d // 2), dtype=torch.uint8, device=device)
    k_scales = torch.zeros((num_pages, p, hkv, d // 16), dtype=torch.uint8, device=device)
    v_scales = torch.zeros((num_pages, p, hkv, d // 16), dtype=torch.uint8, device=device)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32, device=device) / d)
    )
    q_norm_w = torch.ones((d,), dtype=torch.bfloat16, device=device)
    k_norm_w = torch.ones((d,), dtype=torch.bfloat16, device=device)

    # Decode query reading the 4 KV entries written by PreparedFusedRoPENVFP4KVWriter.
    q_dec = torch.randn((1, hq, d), dtype=torch.bfloat16, device=device) * 0.5
    page_table = torch.zeros((1, num_pages), dtype=torch.int32, device=device)
    lengths = torch.tensor([m], dtype=torch.int32, device=device)
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device=device)
    attn_out = torch.empty((1, hq, d), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="pdl-wave-rope-kv",
        workload_schema="test",
        numerical_policy="nvfp4-kv",
        autotune_effort="off",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        writer = PreparedFusedRoPENVFP4KVWriter(
            q,
            k,
            v,
            q_out,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            slots,
            positions,
            inv_freq,
            session=session,
            name="test_rope_nvfp4_kv",
            q_norm_weight=q_norm_w,
            k_norm_weight=k_norm_w,
            eps=1e-6,
            kv_4o6_v=False,
        )
        fn_writer = writer.functional()
        attn = PreparedPagedAttention(
            q_dec,
            k_cache,
            v_cache,
            page_table,
            lengths,
            cu_seqlens,
            attn_out,
            mode="decode",
            k_scales=k_scales,
            v_scales=v_scales,
            session=session,
            workspace=arena,
            name="test_nvfp4_decode",
        ).functional(session=session)
        session.tune(show_progress=False)

        def _step(q_, k_, v_, sl_, pos_, qd_):
            qo = fn_writer(q_, k_, v_, sl_, pos_)
            ao = attn(qd_)
            return qo, ao

        compiled_step = torch.compile(_step, fullgraph=True)
        with kernel_resolution_guard():
            got_q, got_attn = _capture_and_replay(
                session, compiled_step, q, k, v, slots, positions, q_dec
            )

    ref_q = torch.empty_like(q)
    ref_kc = torch.zeros_like(k_cache)
    ref_ks = torch.zeros_like(k_scales)
    ref_vc = torch.zeros_like(v_cache)
    ref_vs = torch.zeros_like(v_scales)
    fused_rope_nvfp4_kv.fused_qk_norm_rope_nvfp4_kv_write_reference(
        query=q,
        key=k,
        value=v,
        q_out=ref_q,
        k_cache=ref_kc,
        k_scales=ref_ks,
        v_cache=ref_vc,
        v_scales=ref_vs,
        slot_mapping=slots,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=q_norm_w,
        k_norm_weight=k_norm_w,
        eps=1e-6,
        kv_4o6_v=False,
    )
    torch.testing.assert_close(got_q.float(), ref_q.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(k_cache, ref_kc)
    assert torch.equal(k_scales, ref_ks)
    assert torch.equal(v_cache, ref_vc)
    assert torch.equal(v_scales, ref_vs)

    # Verify PreparedPagedAttention readback matches reference attention on dequantized K/V.
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=device,
    )

    def _dequant_nvfp4(packed_u8: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
        lo = e2m1_lut[(packed_u8 & 0xF).long()]
        hi = e2m1_lut[((packed_u8 >> 4) & 0xF).long()]
        vals = torch.stack((lo, hi), dim=-1).reshape(*packed_u8.shape[:-1], -1)
        scales_f32 = scales_u8.view(torch.float8_e4m3fn).float()
        return (vals.view(*scales_f32.shape, 16) * scales_f32.unsqueeze(-1)).reshape(vals.shape)

    k_deq = _dequant_nvfp4(k_cache[0, :m], k_scales[0, :m])
    v_deq = _dequant_nvfp4(v_cache[0, :m], v_scales[0, :m])
    # Expand GQA heads: [m, hkv, d] -> [m, hq, d]
    rep = hq // hkv
    k_exp = k_deq.repeat_interleave(rep, dim=1)
    v_exp = v_deq.repeat_interleave(rep, dim=1)
    scores = torch.einsum("hd,mhd->hm", q_dec[0].float(), k_exp) * (d ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    ref_attn = torch.einsum("hm,mhd->hd", probs, v_exp).to(torch.bfloat16).unsqueeze(0)
    torch.testing.assert_close(got_attn.float(), ref_attn.float(), atol=3e-2, rtol=3e-2)


def test_prepared_mlp_nvfp4_and_ungated_relu2_parity_and_capture_cuda() -> None:
    _requires_sm12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(22)

    from b12x.norm import hyperconnection

    from hyperflare_recipes.components.linear import QuantizedProjection

    # Non-128-multiple M >= NVFP4_FUSED_GATED_MIN_AUTO_ROWS exercises M-tail scale padding
    # in auto mode for silu_and_mul, swigluoai, and relu2 NVFP4/MXFP8.
    m, hidden, inter = 257, 512, 1024
    x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.25
    w_gu_bf16 = torch.randn((2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.05
    w_up_bf16 = torch.randn((inter, hidden), dtype=torch.bfloat16, device=device) * 0.05
    w_down_bf16 = torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.05

    x_gs = (448.0 * 6.0) / max(float(x.float().abs().max().item()), 1e-4)
    gu_ref = (x.float() @ w_gu_bf16.float().T).to(torch.bfloat16)
    g, u = gu_ref[:, :inter].float(), gu_ref[:, inter:].float()
    swiglu_ref = (torch.nn.functional.silu(g).to(torch.bfloat16).float() * u).to(torch.bfloat16)
    swiglu_gs = (448.0 * 6.0) / max(float(swiglu_ref.float().abs().max().item()), 1e-4)
    oai_g = g.clamp(max=7.0)
    oai_u = u.clamp(min=-7.0, max=7.0)
    swigluoai_ref = ((oai_g * torch.sigmoid(1.702 * oai_g)).to(torch.bfloat16).float() * (oai_u + 1.0)).to(
        torch.bfloat16
    )
    swigluoai_gs = (448.0 * 6.0) / max(float(swigluoai_ref.float().abs().max().item()), 1e-4)
    up_ref = (x.float() @ w_up_bf16.float().T).to(torch.bfloat16)
    r2_ref = torch.relu(up_ref.float()).square().to(torch.bfloat16)
    r2_gs = (448.0 * 6.0) / max(float(r2_ref.float().abs().max().item()), 1e-4)

    w_gu_nvfp4 = _quantize_nvfp4_linear_weight(w_gu_bf16, act_global_scale=x_gs)
    w_up_nvfp4 = _quantize_nvfp4_linear_weight(w_up_bf16, act_global_scale=x_gs)
    w_down_nvfp4_swi = _quantize_nvfp4_linear_weight(w_down_bf16, act_global_scale=swiglu_gs)
    w_down_nvfp4_oai = _quantize_nvfp4_linear_weight(w_down_bf16, act_global_scale=swigluoai_gs)
    w_down_nvfp4_r2 = _quantize_nvfp4_linear_weight(w_down_bf16, act_global_scale=r2_gs)
    w_up_mxfp8 = _quantize_mxfp8_linear_weight(w_up_bf16)
    w_down_mxfp8 = _quantize_mxfp8_linear_weight(w_down_bf16)

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="pdl-wave-mlp",
        workload_schema="test",
        numerical_policy="nvfp4-mxfp8",
        autotune_effort="off",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        # 1) PreparedMLP NVFP4 silu_and_mul (functional) + unfused QuantizedProjection baseline
        mlp_nvfp4 = PreparedMLP(
            x,
            MLPWeights(w_gu_nvfp4, w_down_nvfp4_swi),
            torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="mlp_nvfp4",
            workspace=arena,
            activation_mode="auto",
        ).functional(session=session)
        assert isinstance(mlp_nvfp4.fused_act_down, PreparedFusedActDown)

        unfused_swi_down = QuantizedProjection(
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            w_down_nvfp4_swi,
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="unfused_swi_down",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)
        unfused_swi_plan = hyperconnection.plan(
            hyperconnection.Caps(device=device, max_tokens=m, hidden_size=inter),
            invocation={"operation": "swiglu", "limit": float("inf"), "round_silu": True},
        )
        gu_decl = torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device)
        inter_decl = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
        declare(
            session,
            (
                unfused_swi_plan.request(
                    name="unfused_swi",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.launch(gu_decl, gu_decl, inter_decl)
                    ),
                ),
            ),
        )

        # 1b) PreparedMLP NVFP4 swigluoai (functional) + unfused baseline
        mlp_oai = PreparedMLP(
            x,
            MLPWeights(w_gu_nvfp4, w_down_nvfp4_oai),
            torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="mlp_oai",
            workspace=arena,
            swiglu_limit=7.0,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            activation_mode="auto",
        ).functional(session=session)
        assert isinstance(mlp_oai.fused_act_down, PreparedFusedActDown)
        assert mlp_oai.fused_act_down.activation == "swigluoai"

        unfused_oai_down = QuantizedProjection(
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            w_down_nvfp4_oai,
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="unfused_oai_down",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)
        unfused_oai_plan = hyperconnection.plan(
            hyperconnection.Caps(device=device, max_tokens=m, hidden_size=inter),
            invocation={
                "operation": "swiglu",
                "limit": 7.0,
                "round_silu": True,
                "swiglu_alpha": 1.702,
                "swiglu_beta": 1.0,
            },
        )
        declare(
            session,
            (
                unfused_oai_plan.request(
                    name="unfused_oai",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.launch(gu_decl, gu_decl, inter_decl)
                    ),
                ),
            ),
        )

        # 2) PreparedUngatedMLP relu2 NVFP4 (functional) + unfused baseline
        ungated_nvfp4 = PreparedUngatedMLP(
            x,
            w_up_nvfp4,
            w_down_nvfp4_r2,
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            activation="relu2",
            session=session,
            name="ungated_nvfp4",
            workspace=arena,
            activation_mode="auto",
        ).functional(session=session)
        assert isinstance(ungated_nvfp4.fused_act_down, PreparedFusedActDown)
        unfused_r2_nvfp4_down = QuantizedProjection(
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            w_down_nvfp4_r2,
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="unfused_r2_nvfp4_down",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)

        # 3) PreparedUngatedMLP relu2 MXFP8 (functional) + unfused baseline
        ungated_mxfp8 = PreparedUngatedMLP(
            x,
            w_up_mxfp8,
            w_down_mxfp8,
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            activation="relu2",
            session=session,
            name="ungated_mxfp8",
            workspace=arena,
            activation_mode="auto",
        ).functional(session=session)
        assert isinstance(ungated_mxfp8.fused_act_down, PreparedFusedActDown)
        unfused_r2_mxfp8_down = QuantizedProjection(
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            w_down_mxfp8,
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="unfused_r2_mxfp8_down",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)

        session.tune(show_progress=False)

        def _run_all(inp):
            # Fused paths
            y_mlp = mlp_nvfp4(inp)
            y_oai = mlp_oai(inp)
            y_r2_n = ungated_nvfp4(inp)
            y_r2_m = ungated_mxfp8(inp)
            # Unfused baselines using the exact same up projections and quantized down weights
            gu = mlp_nvfp4.up_projection(inp)
            swi_buf = torch.empty((m, inter), dtype=torch.bfloat16, device=inp.device)
            hyperconnection.run_swiglu(gu, limit=float("inf"), round_silu=True, out=swi_buf, plan=unfused_swi_plan)
            b_mlp = unfused_swi_down(swi_buf)

            gu_oai = mlp_oai.up_projection(inp)
            oai_buf = torch.empty((m, inter), dtype=torch.bfloat16, device=inp.device)
            hyperconnection.run_swiglu(gu_oai, limit=7.0, round_silu=True, out=oai_buf, plan=unfused_oai_plan)
            b_oai = unfused_oai_down(oai_buf)

            up_n = ungated_nvfp4.up_projection(inp)
            b_r2_n = unfused_r2_nvfp4_down(torch.relu(up_n).square())

            up_m = ungated_mxfp8.up_projection(inp)
            b_r2_m = unfused_r2_mxfp8_down(torch.relu(up_m).square())
            return y_mlp, b_mlp, y_oai, b_oai, y_r2_n, b_r2_n, y_r2_m, b_r2_m

        compiled = torch.compile(_run_all, fullgraph=True)
        with kernel_resolution_guard():
            (
                out_mlp,
                base_mlp,
                out_oai,
                base_oai,
                out_r2_nvfp4,
                base_r2_nvfp4,
                out_r2_mxfp8,
                base_r2_mxfp8,
            ) = _capture_and_replay(session, compiled, x)

    # Parity vs unfused quantized baselines (identical quantized weights & activations).
    # swigluoai adds beta=1.0 to up, scaling activation and output magnitude ~3x relative to silu_and_mul.
    torch.testing.assert_close(out_mlp.float(), base_mlp.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_oai.float(), base_oai.float(), atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(out_r2_nvfp4.float(), base_r2_nvfp4.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_r2_mxfp8.float(), base_r2_mxfp8.float(), atol=2e-2, rtol=2e-2)
    assert torch.nn.functional.cosine_similarity(out_mlp.float().flatten(), base_mlp.float().flatten(), dim=0) > 0.9995
    assert torch.nn.functional.cosine_similarity(out_oai.float().flatten(), base_oai.float().flatten(), dim=0) > 0.9995
    assert torch.nn.functional.cosine_similarity(out_r2_nvfp4.float().flatten(), base_r2_nvfp4.float().flatten(), dim=0) > 0.9995
    assert torch.nn.functional.cosine_similarity(out_r2_mxfp8.float().flatten(), base_r2_mxfp8.float().flatten(), dim=0) > 0.9999

    # Sanity checks against unquantized BF16/FP32 math (2-layer NVFP4 quantization floor ~0.97).
    mlp_ref = swiglu_ref.float() @ w_down_bf16.float().T
    oai_ref = swigluoai_ref.float() @ w_down_bf16.float().T
    ungated_ref = r2_ref.float() @ w_down_bf16.float().T
    assert torch.nn.functional.cosine_similarity(out_mlp.float().flatten(), mlp_ref.flatten(), dim=0) > 0.96
    assert torch.nn.functional.cosine_similarity(out_oai.float().flatten(), oai_ref.flatten(), dim=0) > 0.96
    assert torch.nn.functional.cosine_similarity(out_r2_nvfp4.float().flatten(), ungated_ref.flatten(), dim=0) > 0.96
    assert torch.nn.functional.cosine_similarity(out_r2_mxfp8.float().flatten(), ungated_ref.flatten(), dim=0) > 0.995


def test_concurrent_shared_expert_fused_act_down_parity_cuda() -> None:
    _requires_sm12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(33)

    from b12x.norm import hyperconnection

    from hyperflare_recipes.components.linear import QuantizedProjection

    m, hidden, inter = 17, 512, 1024
    x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.25
    routed = torch.zeros((m, hidden), dtype=torch.bfloat16, device=device)
    w_gu_bf16 = torch.randn((2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.05
    w_up_bf16 = torch.randn((inter, hidden), dtype=torch.bfloat16, device=device) * 0.05
    w_down_bf16 = torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.05

    w_gu_nvfp4 = _quantize_nvfp4_linear_weight(w_gu_bf16, act_global_scale=4.0)
    w_up_nvfp4 = _quantize_nvfp4_linear_weight(w_up_bf16, act_global_scale=4.0)
    w_down_nvfp4 = _quantize_nvfp4_linear_weight(w_down_bf16, act_global_scale=4.0)
    w_up_mxfp8 = _quantize_mxfp8_linear_weight(w_up_bf16)
    w_down_mxfp8 = _quantize_mxfp8_linear_weight(w_down_bf16)

    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint="pdl-wave-overlap",
        workload_schema="test",
        numerical_policy="nvfp4-mxfp8",
        autotune_effort="off",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        # Standalone reference MLPs and concurrent overlapped shared experts (relu2 + swigluoai).
        mlp_nvfp4_ref = PreparedUngatedMLP(
            x,
            w_up_nvfp4,
            w_down_nvfp4,
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            activation="relu2",
            session=session,
            name="ref_nvfp4",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)
        mlp_nvfp4_ov = PreparedUngatedMLP(
            x,
            w_up_nvfp4,
            w_down_nvfp4,
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            activation="relu2",
            session=session,
            name="ov_nvfp4",
            workspace=arena,
            activation_mode="quantized",
        )
        cse_nvfp4 = ConcurrentSharedExpert(
            mlp_nvfp4_ov,
            parallel_plans=(mlp_nvfp4_ref.up_projection.plan,),
            session=session,
            workspace=arena,
        ).functional(session=session)

        mlp_mxfp8_ref = PreparedUngatedMLP(
            x,
            w_up_mxfp8,
            w_down_mxfp8,
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            activation="relu2",
            session=session,
            name="ref_mxfp8",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)
        mlp_mxfp8_ov = PreparedUngatedMLP(
            x,
            w_up_mxfp8,
            w_down_mxfp8,
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            activation="relu2",
            session=session,
            name="ov_mxfp8",
            workspace=arena,
            activation_mode="quantized",
        )
        cse_mxfp8 = ConcurrentSharedExpert(
            mlp_mxfp8_ov,
            parallel_plans=(mlp_mxfp8_ref.up_projection.plan,),
            session=session,
            workspace=arena,
        ).functional(session=session)

        # GLM53-style finite swiglu_limit=10.0 with default (swiglu_alpha=1.0, swiglu_beta=0.0)
        # and OAI-style (swiglu_alpha=1.702, swiglu_beta=1.0) overlapped shared experts.
        mlp_glm_ref = PreparedMLP(
            x,
            MLPWeights(w_gu_nvfp4, w_down_nvfp4),
            torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="ref_glm",
            workspace=arena,
            swiglu_limit=10.0,
            activation_mode="quantized",
        ).functional(session=session)
        mlp_glm_ov = PreparedMLP(
            x,
            MLPWeights(w_gu_nvfp4, w_down_nvfp4),
            torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="ov_glm",
            workspace=arena,
            swiglu_limit=10.0,
            activation_mode="quantized",
        )
        cse_glm = ConcurrentSharedExpert(
            mlp_glm_ov,
            parallel_plans=(mlp_glm_ref.up_projection.plan,),
            session=session,
            workspace=arena,
        ).functional(session=session)

        mlp_oai_ref = PreparedMLP(
            x,
            MLPWeights(w_gu_nvfp4, w_down_nvfp4),
            torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="ref_oai",
            workspace=arena,
            swiglu_limit=7.0,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            activation_mode="quantized",
        ).functional(session=session)
        mlp_oai_ov = PreparedMLP(
            x,
            MLPWeights(w_gu_nvfp4, w_down_nvfp4),
            torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="ov_oai",
            workspace=arena,
            swiglu_limit=7.0,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            activation_mode="quantized",
        )
        cse_oai = ConcurrentSharedExpert(
            mlp_oai_ov,
            parallel_plans=(mlp_oai_ref.up_projection.plan,),
            session=session,
            workspace=arena,
        ).functional(session=session)

        unfused_glm_down = QuantizedProjection(
            torch.empty((m, inter), dtype=torch.bfloat16, device=device),
            w_down_nvfp4,
            torch.empty((m, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="unfused_glm_down",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)
        unfused_glm_plan = hyperconnection.plan(
            hyperconnection.Caps(device=device, max_tokens=m, hidden_size=inter),
            invocation={
                "operation": "swiglu",
                "limit": 10.0,
                "round_silu": True,
                "swiglu_alpha": 1.0,
                "swiglu_beta": 0.0,
            },
        )
        gu_decl = torch.empty((m, 2 * inter), dtype=torch.bfloat16, device=device)
        inter_decl = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
        declare(
            session,
            (
                unfused_glm_plan.request(
                    name="unfused_glm_act",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.launch(gu_decl, gu_decl, inter_decl)
                    ),
                ),
            ),
        )

        session.tune(show_progress=False)

        def _run_ov(inp, r):
            ref_n = mlp_nvfp4_ref(inp)
            p_n = cse_nvfp4.start(inp)
            got_n = cse_nvfp4.finish(p_n, r)
            ref_m = mlp_mxfp8_ref(inp)
            p_m = cse_mxfp8.start(inp)
            got_m = cse_mxfp8.finish(p_m, r)
            ref_g = mlp_glm_ref(inp)
            p_g = cse_glm.start(inp)
            got_g = cse_glm.finish(p_g, r)
            ref_o = mlp_oai_ref(inp)
            p_o = cse_oai.start(inp)
            got_o = cse_oai.finish(p_o, r)
            gu_g = mlp_glm_ref.up_projection(inp)
            swi_g = torch.empty((m, inter), dtype=torch.bfloat16, device=inp.device)
            hyperconnection.run_swiglu(gu_g, limit=10.0, round_silu=True, out=swi_g, plan=unfused_glm_plan)
            base_g = unfused_glm_down(swi_g)
            return ref_n, got_n, ref_m, got_m, ref_g, got_g, ref_o, got_o, base_g

        compiled = torch.compile(_run_ov, fullgraph=True)
        with kernel_resolution_guard():
            # Poison reusable arena scratch before capture/replay to verify M-tail hygiene.
            if arena.tensor.numel() > 0:
                arena.tensor.fill_(0xFF)
            ref_n, got_n, ref_m, got_m, ref_g, got_g, ref_o, got_o, base_g = _capture_and_replay(
                session, compiled, x, routed
            )

    assert torch.equal(got_n, ref_n)
    assert torch.equal(got_m, ref_m)
    assert torch.equal(got_g, ref_g)
    assert torch.equal(got_o, ref_o)
    # Confirm GLM53 (1.0, 0.0) and OAI (1.702, 1.0) produce distinct outputs and match unfused.
    assert not torch.equal(got_g, got_o)
    torch.testing.assert_close(got_g.float(), base_g.float(), atol=2e-2, rtol=2e-2)
    assert torch.nn.functional.cosine_similarity(got_g.float().flatten(), base_g.float().flatten(), dim=0) > 0.9995


def test_prepared_moe_combine_norm_and_mhc_combine_norm_mxfp8_cuda() -> None:
    _requires_sm12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(44)

    m, h, top_k = 32, 1024, 8
    exp_out = torch.randn((m * top_k, h), dtype=torch.bfloat16, device=device) * 0.25
    perm = torch.randperm(m * top_k, dtype=torch.int32, device=device).view(m, top_k)
    exp_w = torch.softmax(torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1)
    shared = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    residual = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    norm_w = torch.ones((h,), dtype=torch.bfloat16, device=device)
    moe_out = torch.empty((m, h), dtype=torch.bfloat16, device=device)

    mhc_state = torch.randn((m, 4, h), dtype=torch.bfloat16, device=device) * 0.5
    pre_mix = torch.softmax(torch.randn((m, 4), dtype=torch.float32, device=device), dim=-1)
    mhc_norm_w = torch.ones((h,), dtype=torch.bfloat16, device=device)

    # Downstream MXFP8 projection consuming mhc_cn (fp8_out, scale_out) directly.
    w_proj_bf16 = torch.randn((h, h), dtype=torch.bfloat16, device=device) * 0.05
    w_proj_mxfp8 = _quantize_mxfp8_linear_weight(w_proj_bf16)
    proj_out = torch.empty((m, h), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="pdl-wave-moe-mhc",
        workload_schema="test",
        numerical_policy="mxfp8",
        autotune_effort="off",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        moe_cn = PreparedMoeCombineNorm(
            exp_out,
            perm,
            exp_w,
            moe_out,
            session=session,
            name="moe_cn",
            shared_expert=shared,
            residual=residual,
            norm_weight=norm_w,
            norm_dtype="fp32",
            eps=1e-6,
        ).functional()

        mhc_cn = PreparedMHCCombineNormMXFP8(
            mhc_state,
            mhc_norm_w,
            session=session,
            name="mhc_cn",
            pre_mix=pre_mix,
            eps=1e-6,
            scale_layout="swizzled_128x4",
            emit_norm_bf16=True,
        ).functional()

        from hyperflare_recipes.components.dense_epilogues import (
            _scale_mma_physical_base,
            _scale_mma_view_from_physical,
        )

        fp8_decl = torch.empty(mhc_cn.fp8_shape, dtype=torch.float8_e4m3fn, device=device)
        sf_decl = torch.full(mhc_cn.scale_shape, 127, dtype=torch.uint8, device=device)
        w_vals = w_proj_mxfp8.weight.values
        w_sf_base = _scale_mma_physical_base(w_proj_mxfp8.weight.scale_mma)
        mm_query = blockscaled.query_from_call(
            (fp8_decl.view(m, h, 1), _scale_mma_view_from_physical(sf_decl)),
            (w_vals.view(h, h, 1), w_proj_mxfp8.weight.scale_mma),
            out=proj_out.view(m, h, 1),
            ab_dtype="float8_e4m3fn",
            sf_dtype="float8_e8m0fnu",
            sf_vec_size=32,
        )
        from dataclasses import replace

        mm_plan = blockscaled.plan(
            replace(mm_query, workspace_form="provided", workspace_nbytes=None)
        )
        ws_empty = torch.empty(0, dtype=torch.uint8, device=device)
        declare(
            session,
            (
                mm_plan.request(
                    name="mhc_downstream_mm",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            fp8_decl.view(m, h, 1),
                            _scale_mma_view_from_physical(sf_decl),
                            w_vals.view(h, h, 1),
                            w_proj_mxfp8.weight.scale_mma,
                            None,
                            proj_out.view(m, h, 1),
                            ws_empty.view(torch.float32),
                            torch.bfloat16,
                            None,
                        )
                    ),
                ),
            ),
        )
        session.tune(show_progress=False)
        mm_ws = torch.empty(
            mm_plan.memory_requirements().scratch_nbytes, dtype=torch.uint8, device=device
        )

        def _step(eo, idx, ew, sh, res, st, pm):
            y_moe = moe_cn(eo, idx, ew, shared_expert=sh, residual=res)
            fp8_a, sf_a, norm_bf16, _ = mhc_cn(st, pre_mix=pm)
            y_mm = torch.empty((m, h), dtype=torch.bfloat16, device=device)
            gemm.mxfp8_mm_bases(fp8_a, sf_a, w_vals, w_sf_base, y_mm, mm_ws, plan=mm_plan)
            return y_moe, fp8_a, sf_a, norm_bf16, y_mm

        compiled = torch.compile(_step, fullgraph=True)
        with kernel_resolution_guard():
            got_moe, got_fp8, got_sf, got_norm, got_mm = _capture_and_replay(
                session, compiled, exp_out, perm, exp_w, shared, residual, mhc_state, pre_mix
            )

    gathered = exp_out[perm.long()].float()
    combined = (gathered * exp_w.unsqueeze(-1).float()).sum(dim=1)
    combined = combined + shared.float() + residual.float()
    inv_rms = torch.rsqrt(combined.square().mean(dim=-1, keepdim=True) + 1e-6)
    ref_moe = (combined * inv_rms * norm_w.float()).to(torch.bfloat16)
    torch.testing.assert_close(got_moe.float(), ref_moe.float(), atol=2e-2, rtol=2e-2)

    combined = (mhc_state.float() * pre_mix.unsqueeze(-1).float()).sum(dim=1).to(torch.bfloat16)
    inv_rms = torch.rsqrt(combined.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    ref_norm = (combined.float() * inv_rms * mhc_norm_w.float()).to(torch.bfloat16)
    val_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(m, h)
    ref_fp8 = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
    ref_sr = torch.full(row_shape, 127, dtype=torch.uint8, device=device)
    ref_sf = torch.full(mma_shape, 127, dtype=torch.uint8, device=device)
    ref_rows = mxfp8.dense_rows_from_bases(ref_fp8, ref_sr, ref_sf)
    mxfp8.quantize_mxfp8_rows_cute(ref_norm, ref_rows.values, ref_rows.scale_rows, ref_rows.scale_mma)
    torch.cuda.synchronize()
    assert torch.equal(got_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(got_sf, ref_sf)
    torch.testing.assert_close(got_norm.float(), ref_norm.float(), atol=2e-2, rtol=2e-2)

    ref_mm = ref_norm.float() @ w_proj_bf16.float().T
    cos_mm = torch.nn.functional.cosine_similarity(
        got_mm.float().flatten(), ref_mm.flatten(), dim=0
    )
    assert cos_mm > 0.998, f"mHC->MXFP8 GEMM cosine similarity too low: {cos_mm:.4f}"


def test_prepared_fused_act_down_autotune_default_cuda() -> None:
    """Exercise PreparedFusedActDown._benchmark_gemm candidate races under autotune_effort='default'."""
    _requires_sm12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(55)

    from b12x.norm import hyperconnection

    from hyperflare_recipes.components.linear import QuantizedProjection

    m_nvfp4, m_mxfp8, hidden, inter = 257, 129, 512, 1024
    gu = torch.randn((m_nvfp4, 2 * inter), dtype=torch.bfloat16, device=device) * 0.25
    proj = torch.randn((m_mxfp8, inter), dtype=torch.bfloat16, device=device) * 0.25
    w_down_bf16 = torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.05

    g, u = gu[:, :inter].float(), gu[:, inter:].float()
    swi_ref = (torch.nn.functional.silu(g).to(torch.bfloat16).float() * u).to(torch.bfloat16)
    swi_gs = (448.0 * 6.0) / max(float(swi_ref.float().abs().max().item()), 1e-4)
    w_down_nvfp4 = _quantize_nvfp4_linear_weight(w_down_bf16, act_global_scale=swi_gs)
    w_down_mxfp8 = _quantize_mxfp8_linear_weight(w_down_bf16)

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="pdl-wave-autotune-default",
        workload_schema="test",
        numerical_policy="nvfp4-mxfp8",
        autotune_effort="default",
        compile_workers=4,
    ) as session:
        session.register_scratch(arena)
        fused_nvfp4 = PreparedFusedActDown(
            gu,
            w_down_nvfp4,
            torch.empty((m_nvfp4, hidden), dtype=torch.bfloat16, device=device),
            activation="silu_and_mul",
            session=session,
            name="autotune_fused_nvfp4",
            workspace=arena,
        ).functional(session=session)
        fused_mxfp8 = PreparedFusedActDown(
            proj,
            w_down_mxfp8,
            torch.empty((m_mxfp8, hidden), dtype=torch.bfloat16, device=device),
            activation="relu2",
            session=session,
            name="autotune_fused_mxfp8",
            workspace=arena,
        ).functional(session=session)

        unfused_nvfp4 = QuantizedProjection(
            torch.empty((m_nvfp4, inter), dtype=torch.bfloat16, device=device),
            w_down_nvfp4,
            torch.empty((m_nvfp4, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="autotune_unfused_nvfp4",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)
        unfused_mxfp8 = QuantizedProjection(
            torch.empty((m_mxfp8, inter), dtype=torch.bfloat16, device=device),
            w_down_mxfp8,
            torch.empty((m_mxfp8, hidden), dtype=torch.bfloat16, device=device),
            session=session,
            name="autotune_unfused_mxfp8",
            workspace=arena,
            activation_mode="quantized",
        ).functional(session=session)
        swi_plan = hyperconnection.plan(
            hyperconnection.Caps(device=device, max_tokens=m_nvfp4, hidden_size=inter),
            invocation={"operation": "swiglu", "limit": float("inf"), "round_silu": True},
        )
        inter_decl = torch.empty((m_nvfp4, inter), dtype=torch.bfloat16, device=device)
        declare(
            session,
            (
                swi_plan.request(
                    name="autotune_unfused_swi",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.launch(gu, gu, inter_decl)
                    ),
                ),
            ),
        )
        session.tune(show_progress=False)

        def _step(gu_in, proj_in):
            y_n = fused_nvfp4(gu_in)
            y_m = fused_mxfp8(proj_in)
            swi_buf = torch.empty((m_nvfp4, inter), dtype=torch.bfloat16, device=gu_in.device)
            hyperconnection.run_swiglu(gu_in, limit=float("inf"), round_silu=True, out=swi_buf, plan=swi_plan)
            b_n = unfused_nvfp4(swi_buf)
            b_m = unfused_mxfp8(torch.relu(proj_in).square())
            return y_n, b_n, y_m, b_m

        compiled = torch.compile(_step, fullgraph=True)
        with kernel_resolution_guard():
            if arena.tensor.numel() > 0:
                arena.tensor.fill_(0xFF)
            got_n, base_n, got_m, base_m = _capture_and_replay(session, compiled, gu, proj)

    torch.testing.assert_close(got_n.float(), base_n.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_m.float(), base_m.float(), atol=2e-2, rtol=2e-2)
    assert torch.nn.functional.cosine_similarity(got_n.float().flatten(), base_n.float().flatten(), dim=0) > 0.9995
    assert torch.nn.functional.cosine_similarity(got_m.float().flatten(), base_m.float().flatten(), dim=0) > 0.9999
