"""CPU SM120 PTX verification for exact IEEE FP32 math in DeepSeek-V4.1 Triton kernels."""

from __future__ import annotations

import triton
from triton.backends.compiler import GPUTarget


def test_engram_both_triton_fallbacks_sm120_ptx_use_libdevice_exp_cpu() -> None:
    """Both Engram Triton fallback kernels must lower to libdevice __nv_expf and IEEE div_rn/sqrt_rn."""
    from hyperflare_recipes.recipes.deepseek41 import engram

    for has_mask in (False, True):
        src_b4 = triton.compiler.ASTSource(
            fn=engram._engram_mix_blocks4_kernel,
            signature={
                "STATE": "*bf16",
                "B0": "*bf16",
                "B1": "*bf16",
                "B2": "*bf16",
                "B3": "*bf16",
                "NORM_W": "*fp32",
                "MASK": "*i1" if has_mask else "*bf16",
                "OUT": "*bf16",
                "EPS": "fp32",
            },
            constexprs={
                "HIDDEN": 5120,
                "BLOCK_OUT": 6400,
                "STREAMS": 4,
                "TILE": 256,
                "HAS_MASK": has_mask,
            },
        )
        compiled_b4 = triton.compile(
            src_b4, target=GPUTarget("cuda", 120, 32), options={"num_warps": 8}
        )
        ttir_b4 = compiled_b4.asm["ttir"]
        ptx_b4 = compiled_b4.asm["ptx"]
        assert "__nv_expf" in ttir_b4
        assert "0f3FB8AA3B" in ptx_b4 and "0f32A57060" in ptx_b4
        assert "sqrt.rn.f32" in ptx_b4 and "div.rn.f32" in ptx_b4
        assert "sqrt.approx" not in ptx_b4 and "rsqrt.approx" not in ptx_b4 and "div.full.f32" not in ptx_b4

        src_flat = triton.compiler.ASTSource(
            fn=engram._engram_mix_flat_inplace_kernel,
            signature={
                "STATE": "*bf16",
                "PROJ": "*bf16",
                "NORM_W": "*fp32",
                "MASK": "*i1" if has_mask else "*bf16",
                "EPS": "fp32",
            },
            constexprs={"HIDDEN": 5120, "STREAMS": 4, "TILE": 256, "HAS_MASK": has_mask},
        )
        compiled_flat = triton.compile(
            src_flat, target=GPUTarget("cuda", 120, 32), options={"num_warps": 8}
        )
        ttir_flat = compiled_flat.asm["ttir"]
        ptx_flat = compiled_flat.asm["ptx"]
        assert "__nv_expf" in ttir_flat
        assert "0f3FB8AA3B" in ptx_flat and "0f32A57060" in ptx_flat
        assert "sqrt.rn.f32" in ptx_flat and "div.rn.f32" in ptx_flat
        assert "sqrt.approx" not in ptx_flat and "rsqrt.approx" not in ptx_flat and "div.full.f32" not in ptx_flat


def test_dspark_markov_and_attention_sm120_ptx_precision_cpu() -> None:
    """DSpark KV commit, Markov sampling normalize, and Attention RMSNorm/prologue avoid approx div/rsqrt."""
    from hyperflare_recipes.components import dspark, markov_sampling
    from hyperflare_recipes.recipes.deepseek41 import attention

    # 1. DSpark 3-layer draft KV commit: zero div.full.f32 / rsqrt.approx
    src_ds = triton.compiler.ASTSource(
        fn=dspark._draft_kv_commit_3l_kernel,
        signature={
            "KV": "*bf16",
            "Weights": "*bf16",
            "Angles": "*fp32",
            "Slots": "*i32",
            "Positions": "*i32",
            "Requests": "*i32",
            "Starts": "*i32",
            "Counts": "*i32",
            "StateRows": "*i32",
            "Cache0": "*u8",
            "Cache1": "*u8",
            "Cache2": "*u8",
            "KV_STRIDE": "i64",
        },
        constexprs={
            "CACHE_STRIDE0": 65536,
            "CACHE_STRIDE1": 65536,
            "CACHE_STRIDE2": 65536,
            "SLOT_CAP0": 1024,
            "SLOT_CAP1": 1024,
            "SLOT_CAP2": 1024,
            "EPS": 1e-6,
            "COMPUTE_SLOT": True,
        },
    )
    ptx_ds = triton.compile(src_ds, target=GPUTarget("cuda", 120, 32)).asm["ptx"]
    assert "div.full.f32" not in ptx_ds and "rsqrt.approx" not in ptx_ds
    assert "div.rn.f32" in ptx_ds and "sqrt.rn.f32" in ptx_ds

    # 2. Markov sampling _normalize_fast and _normalize: zero div.full.f32
    src_nf = triton.compiler.ASTSource(
        fn=markov_sampling._normalize_fast,
        signature={
            "Scores": "*fp32",
            "OutMax": "*fp32",
            "OutTotal": "*fp32",
            "Valid": "*i1",
            "TileMass": "*fp32",
        },
        constexprs={
            "V": 129280,
            "DEPTH": 4,
            "ACTIVE_DEPTH": 4,
            "BLOCK": 128,
            "BLOCKS": 1010,
            "HAS_MASSES": True,
        },
    )
    ptx_nf = triton.compile(src_nf, target=GPUTarget("cuda", 120, 32)).asm["ptx"]
    assert "div.full.f32" not in ptx_nf and "div.rn.f32" in ptx_nf

    src_n = triton.compiler.ASTSource(
        fn=markov_sampling._normalize,
        signature={
            "Scores": "*fp32",
            "LseMax": "*fp32",
            "LseSum": "*fp32",
            "Bad": "*i8",
            "Maximum": "*fp32",
            "Arg": "*i32",
            "Tokens": "*i32",
            "Valid": "*i1",
            "Slots": "*i32",
            "Generations": "*i32",
            "LiveRows": "*i32",
            "Generation": "*i32",
            "Status": "*i32",
        },
        constexprs={
            "V": 129280,
            "DEPTH": 4,
            "ACTIVE_DEPTH": 4,
            "BLOCKS": 1010,
            "PAD": 1024,
            "CAPACITY": 64,
            "BATCH": 8,
            "RUNNING": 1,
            "BLOCK": 128,
        },
    )
    ptx_n = triton.compile(src_n, target=GPUTarget("cuda", 120, 32)).asm["ptx"]
    assert "div.full.f32" not in ptx_n and "div.rn.f32" in ptx_n

    # 3. Attention RMSNorm & Decode prologue RoPE: exact IEEE div_rn/sqrt_rn & 0 B .local stack
    src_rms = triton.compiler.ASTSource(
        fn=attention._rms_norm_kernel,
        signature={"X": "*bf16", "W": "*bf16", "Out": "*bf16", "STRIDE_X": "i64", "STRIDE_OUT": "i64"},
        constexprs={"WIDTH": 1280, "BLOCK": 2048, "EPS": 1e-6},
    )
    ptx_rms = triton.compile(src_rms, target=GPUTarget("cuda", 120, 32)).asm["ptx"]
    assert "div.full.f32" not in ptx_rms and "rsqrt.approx" not in ptx_rms and "sqrt.approx" not in ptx_rms
    assert "div.rn.f32" in ptx_rms and "sqrt.rn.f32" in ptx_rms

    src_dp = triton.compiler.ASTSource(
        fn=attention._decode_prologue_fused_all_kernel,
        signature={
            "Positions": "*i32",
            "Requests": "*i32",
            "StateRows": "*i32",
            "Starts": "*i32",
            "ReqLengths": "*i32",
            "PageTable": "*i32",
            "TokenIds": "*i32",
            "WindowSlots": "*i32",
            "WindowLengths": "*i32",
            "WindowIndicesOut": "*i32",
            "PositionOut": "*i32",
            "R1Lengths": "*i32",
            "R1IndexLengths": "*i32",
            "R1ActiveWidth": "*i32",
            "R1Slots": "*i32",
            "R1Position": "*i32",
            "R2Lengths": "*i32",
            "R2IndexLengths": "*i32",
            "R2ActiveWidth": "*i32",
            "R2Slots": "*i32",
            "R2Position": "*i32",
            "ImageMaskOut": "*i1",
            "PreMixOut": "*i1",
            "RawPosOut": "*i32",
            "FreqUncomp": "*fp32",
            "FreqComp": "*fp32",
            "OutUncomp": "*fp32",
            "OutComp0": "*fp32",
            "OutComp2": "*fp32",
            "DcpRank": "*i32",
            "R1ForceNewest": "*i32",
            "page_table_stride": "i64",
        },
        constexprs={
            "N": 8,
            "N_PAD": 8,
            "MODE": 0,
            "IS_DRAFT": False,
            "WIDTH": 128,
            "W_PAD": 128,
            "WINDOW_PAGE_SIZE": 256,
            "PAGE_TABLE_COLS": 64,
            "HAS_R1": True,
            "HAS_R2": True,
            "EMIT_IMAGE_MASK": False,
            "EMIT_PRE_MIX": False,
            "EMIT_RAW_POS": False,
            "ANGLE_MODE": 2,
            "DCP_DEGREE": 1,
            "DCP_LOCAL_PAGE_TOKENS": 128,
            "DCP_GROUP_TOKENS": 16,
        },
    )
    ptx_dp = triton.compile(src_dp, target=GPUTarget("cuda", 120, 32)).asm["ptx"]
    assert ".local" not in ptx_dp, "decode prologue RoPE should have 0 B .local stack"
    assert "fma.rn.f64" in ptx_dp or "mul.f64" in ptx_dp


def test_mhc_overlap_fp32_addend_wiring_and_namespace_cpu(monkeypatch) -> None:
    """mhc_overlap and bootstrap forward namespace isolate B12X_PCIE_FP32_ADDEND gracefully."""
    from types import SimpleNamespace
    from hyperflare_recipes.components import mhc_overlap
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    # Verify graceful fallback when b12x.norm.mhc lacks pcie_fp32_addend_enabled,
    # and active wiring when b12x exposes pcie_fp32_addend_enabled.
    import b12x.norm.mhc as mhc_pkg

    obj = object.__new__(mhc_overlap.PreparedFusedMhcAllReducePostYNorm)
    obj.has_addend = True
    obj._is_roce = False
    obj.runtime = object()
    obj.tokens = 4
    obj.hidden = 5120
    monkeypatch.setattr(mhc_overlap, "_resolve_oneshot_channel", lambda rt: object())
    monkeypatch.setattr(mhc_overlap, "_channel_sentinel_capacity_bytes", lambda ch: 4 * 5120 * 4)

    monkeypatch.setattr(mhc_pkg, "pcie_fp32_addend_enabled", lambda: True, raising=False)
    assert obj._fp32_addend_wire() is True
    assert "pcie_fp32_addend" not in bootstrap.build_forward_namespace(SimpleNamespace(), None)

    monkeypatch.setattr(mhc_overlap, "_channel_sentinel_capacity_bytes", lambda ch: 4 * 5120 * 2)
    assert obj._fp32_addend_wire() is False

    monkeypatch.setattr(mhc_pkg, "pcie_fp32_addend_enabled", lambda: False, raising=False)
    monkeypatch.setattr(mhc_overlap, "_channel_sentinel_capacity_bytes", lambda ch: 4 * 5120 * 4)
    assert obj._fp32_addend_wire() is False
    ns_off = bootstrap.build_forward_namespace(SimpleNamespace(), None)
    assert ns_off.get("pcie_fp32_addend") is False
    assert "pcie_fp32_addend" in bootstrap.forward_namespace_exclude_for("vision")
