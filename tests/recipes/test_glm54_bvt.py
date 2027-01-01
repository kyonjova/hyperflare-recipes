# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU planning, validation, frontend, and loader contract tests for GLM-5.4 BVT checkpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.glm54 import frontend
from hyperflare_recipes.recipes.glm54.model import Glm54Config
from hyperflare_recipes.recipes.glm54.recipe import (
    _VISION_TOTAL_BYTES,
    RECIPE,
    Glm54Checkpoint,
    Glm54Parameters,
    TieredMoeOffloadParameters,
    _inspect_glm54_replacement,
    _mxfp8_bytes,
    _padded_local_vocab_rows,
)
from hyperflare_recipes.recipes.glm54.weights import Glm54WeightLoader
from ignition.declaration import Checkpoint
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


def _make_glm54_bvt_snapshot(
    tmp_path: Path,
    *,
    layers: tuple[int, ...] = tuple(range(3, 79)),
    tp_degree: int = 4,
    shard_bytes: int = 1_000_000_000,
    on_disk_mxfp8: bool = True,
) -> Path:
    snap = tmp_path / "glm54_bvt_snap"
    snap.mkdir(parents=True, exist_ok=True)
    shards = []
    for li in layers:
        for rk in range(tp_degree):
            fname = f"bvt_layer_{li:02d}_r{rk}.safetensors"
            (snap / fname).write_bytes(b"0" * 16)
            pref = f"model.language_model.layers.{li}.mlp.bvt_tp{tp_degree}_r{rk}"
            shards.append(
                {
                    "layer": li,
                    "rank": rk,
                    "file": fname,
                    "key_mapping": {
                        k: f"{pref}.{k}"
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
                    },
                    "meta": {
                        "codec_contract": "bvt_pair_e4m3_v1",
                        "tile_layout": "hyb_n32k64",
                        "sign_xor_mode": "hash_msb_d2",
                        "gated": True,
                        "activation": "silu",
                        "apply_h128_in": True,
                        "apply_h128_mid": True,
                        "w2_output_h512_fused": False,
                        "num_experts": 256,
                        "hidden_in": 6144,
                        "intermediate": 2048 // tp_degree,
                        "byte_ledger": {
                            "total_resident_bytes": shard_bytes,
                            "w2_row_scales_bytes": 256 * 6144 * 2,
                            "metadata_bytes": 256 * 18,
                            "lut_bytes": 8192,
                        },
                    },
                }
            )
    qcfg: dict[str, object] = {
        "quant_method": "bvt",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v33_pair8k",
        "codebook": "e4m3_pair8k",
        "tp_degree": tp_degree,
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": [0, 1, 3, 5, 6, 7],
        "rate_k_step": [3, 4, 5, 6, 7, 8],
        "rate_s_bits": [11, 11, 11, 10, 9, 8],
        "bvt_manifest": "bvt_manifest.json",
    }
    if on_disk_mxfp8:
        qcfg["fmt"] = "e4m3"
        qcfg["scale_fmt"] = "ue8m0"
        qcfg["weight_block_size"] = [1, 32]
    cfg_dict = dict(Glm54Config().to_dict())
    cfg_dict["quantization_config"] = qcfg
    (snap / "config.json").write_text(
        json.dumps(cfg_dict),
        encoding="utf-8",
    )
    (snap / "bvt_manifest.json").write_text(
        json.dumps(
            {
                "schema": "bvt_hf_standalone_v1",
                "codec_contract": "bvt_pair_e4m3_v1",
                "format": "bvt_v33_pair8k",
                "codebook": "e4m3_pair8k",
                "tp_degree": tp_degree,
                "shards": shards,
            }
        ),
        encoding="utf-8",
    )
    return snap


def _inspect_bvt_checkpoint(snap: Path) -> Glm54Checkpoint:
    base = Checkpoint(
        alias="eidonix/GLM-5.4-BVT-HYB-E4M3-3.30bpw",
        repository="eidonix/GLM-5.4-BVT-HYB-E4M3-3.30bpw",
        revision="a09ace2bcfd182be50cdfe9d62094164da2602f8",
        architecture="GlmLoopForConditionalGeneration",
        stored_bytes=325_546_995_716,
        device_bytes=325_546_995_716,
    )
    inspected = _inspect_glm54_replacement(snap, base)
    assert isinstance(inspected, Glm54Checkpoint)
    assert inspected.bvt_source is not None
    return inspected


def _gpu_sm121(index: int) -> SimpleNamespace:
    return SimpleNamespace(index=index, capability=(12, 1), memory_bytes=128 << 30)


def test_glm54_bvt_filter_world_sizes_and_dcp_sm121_rejection(tmp_path: Path) -> None:
    snap = _make_glm54_bvt_snapshot(tmp_path, tp_degree=4)
    ckpt = _inspect_bvt_checkpoint(snap)
    params = Glm54Parameters()
    ctx = ParameterContext(checkpoint=ckpt, world_size=4, gpus=tuple(_gpu_sm121(i) for i in range(4)))
    assert params.filter_world_sizes((1, 2, 4, 8), ctx) == (4, 8)

    # Gap 3: --dcp stays rejected on SM121 and multi-host.
    dcp_params = replace(params, dcp=True)
    with pytest.raises(UsageError):
        dcp_params.validate(ctx)


def test_glm54_bvt_rejects_tiered_offload_and_hides_relief(tmp_path: Path) -> None:
    # Gap 2: fail closed on --enable-offload for BVT checkpoints.
    snap = _make_glm54_bvt_snapshot(tmp_path, tp_degree=4)
    ckpt = _inspect_bvt_checkpoint(snap)
    gpus = tuple(_gpu_sm121(i) for i in range(4))
    ctx = ParameterContext(checkpoint=ckpt, world_size=4, gpus=gpus)

    offload_params = Glm54Parameters(
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True, offload_only=True)
    )
    with pytest.raises(UsageError, match="tiered MoE offload.*not supported.*BVT"):
        offload_params.validate(ctx)

    base_params = Glm54Parameters()
    relief = base_params.capacity_relief_options(lambda candidate: candidate, ctx)
    assert all("--enable-offload" not in opt for opt in relief)


def test_glm54_bvt_adjust_weights_bytes_accounts_for_vision_and_ondisk_mxfp8(tmp_path: Path) -> None:
    # Gap 1: full vision adds _VISION_TOTAL_BYTES; on-disk MXFP8 non-experts don't inflate on --no-online-mxfp8.
    snap = _make_glm54_bvt_snapshot(tmp_path, tp_degree=4, on_disk_mxfp8=True)
    ckpt = _inspect_bvt_checkpoint(snap)
    assert ckpt.on_disk_mxfp8_non_experts is True
    gpus = tuple(_gpu_sm121(i) for i in range(4))
    ctx = ParameterContext(checkpoint=ckpt, world_size=4, gpus=gpus)

    full_vis = RECIPE.parameters
    lm_only = replace(full_vis, vision=replace(full_vis.vision, language_model_only=True))
    b_vis = full_vis.adjust_weights_bytes(1, ctx)
    b_lm = lm_only.adjust_weights_bytes(1, ctx)
    assert b_vis - b_lm == _VISION_TOTAL_BYTES

    no_online = replace(full_vis, online_mxfp8=replace(full_vis.online_mxfp8, enabled=False))
    b_no_online = no_online.adjust_weights_bytes(1, ctx)
    # Only lm_head stays BF16 instead of MXFP8 when on-disk non-experts are already MXFP8.
    lm_bf16 = _padded_local_vocab_rows(4) * 6144 * 2
    assert b_no_online - b_vis == lm_bf16 - _mxfp8_bytes(lm_bf16)


def test_glm54_chat_template_asset_zai_fallback_and_corrupt_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Known zai-org/GLM-5.4 template hash triggers downloaded_template_asset fallback.
    snap = tmp_path / "snap_zai"
    snap.mkdir()
    zai_bytes = b"synthetic zai template"
    (snap / "chat_template.jinja").write_bytes(zai_bytes)
    monkeypatch.setattr(
        frontend,
        "_ZAI_GLM54_CHAT_TEMPLATE_SHA256",
        hashlib.sha256(zai_bytes).hexdigest(),
    )
    called: list[tuple[Path, object]] = []

    def _fake_download(patch_path: Path, *, cache_dir=None):
        called.append((patch_path, cache_dir))
        return {"sha256": "fallback", "text": "ok"}

    monkeypatch.setattr(frontend, "downloaded_template_asset", _fake_download)
    out = frontend.chat_template_asset(snap, cache_dir=tmp_path)
    assert out == {"sha256": "fallback", "text": "ok"}
    assert len(called) == 1 and called[0][0].name == "chat_template.patch.json"

    # Arbitrary/corrupt template bytes still fail closed.
    bad_snap = tmp_path / "snap_bad"
    bad_snap.mkdir()
    (bad_snap / "chat_template.jinja").write_bytes(b"corrupted template")
    with pytest.raises(ValueError, match="does not match"):
        frontend.chat_template_asset(bad_snap, cache_dir=tmp_path)


def test_glm54_weight_loader_bvt_selected_names_quant_and_mxfp8_dequant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap = _make_glm54_bvt_snapshot(tmp_path, layers=(3, 78), tp_degree=4)
    tensors = {
        "model.language_model.layers.0.self_attn.kv_b_proj.weight": SimpleNamespace(shard="non_expert.safetensors"),
        "model.language_model.layers.0.self_attn.kv_b_proj.weight_scale_inv": SimpleNamespace(shard="non_expert.safetensors"),
        "model.language_model.layers.3.mlp.bvt_tp4_r0.w1_codes": SimpleNamespace(shard="bvt_layer_03_r0.safetensors"),
        "model.language_model.layers.3.mlp.bvt_tp4_r0.codebook_lut_u16": SimpleNamespace(shard="bvt_layer_03_r0.safetensors"),
        "model.language_model.layers.78.mlp.bvt_tp4_r0.w1_codes": SimpleNamespace(shard="bvt_layer_78_r0.safetensors"),
        "model.visual.blocks.0.attn.proj.weight": SimpleNamespace(shard="model-00282.safetensors"),
        "lm_head.weight": SimpleNamespace(shard="model-00001.safetensors"),
    }
    manifest = SimpleNamespace(metadata_path=snap, snapshot=snap, tensors=tensors)
    loader = Glm54WeightLoader(
        manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(rank=0, world_size=4),
        mtp=True,
        compress_expert_scales=True,
    )

    # Gap 5: _selected_names excludes BVT keys (avoids opening 304 BVT shards / U16 LUT in b12x.loader).
    selected = loader._selected_names()
    assert "model.language_model.layers.0.self_attn.kv_b_proj.weight" in selected
    assert "model.language_model.layers.0.self_attn.kv_b_proj.weight_scale_inv" in selected
    assert "lm_head.weight" in selected
    assert "model.language_model.layers.3.mlp.bvt_tp4_r0.w1_codes" not in selected
    assert "model.language_model.layers.3.mlp.bvt_tp4_r0.codebook_lut_u16" not in selected
    assert "model.visual.blocks.0.attn.proj.weight" not in selected

    # Quantization map synthesizes MXFP8 entries from *.weight_scale_inv.
    assert loader.quantization == {
        "model.language_model.layers.0.self_attn.kv_b_proj": {"quant_algo": "MXFP8", "group_size": 32}
    }

    # Verify MXFP8 UE8M0 dequantization into BF16 matches exact 2**(scale - 127) formula.
    w_f32 = torch.linspace(-2.0, 2.0, 64, dtype=torch.float32).reshape(2, 32)
    w_fp8 = w_f32.to(torch.float8_e4m3fn)
    sc_u8 = torch.tensor([[128], [126]], dtype=torch.uint8)  # 2^1 = 2.0, 2^-1 = 0.5
    loader._sources = {
        "model.language_model.layers.0.self_attn.kv_b_proj.weight": w_fp8,
        "model.language_model.layers.0.self_attn.kv_b_proj.weight_scale_inv": sc_u8,
    }
    monkeypatch.setattr(
        loader,
        "load_tensor",
        lambda name, extent=None, temporary=False: loader._sources[name],
    )
    import ignition.preparation.persistent as persistent_mod

    monkeypatch.setattr(persistent_mod, "persistent_copy", lambda t: t.clone())
    deq = loader._load_bf16_or_dequant_mxfp8("model.language_model.layers.0.self_attn.kv_b_proj")
    expected = (w_fp8.to(torch.float32) * torch.tensor([[2.0], [0.5]])).to(torch.bfloat16)
    assert deq.dtype == torch.bfloat16
    assert torch.equal(deq, expected)

    # needs_expert_scale_scratch returns False when all routed layers (3..78) are BVT-covered.
    full_snap = _make_glm54_bvt_snapshot(tmp_path / "full", layers=tuple(range(3, 79)), tp_degree=4)
    full_loader = Glm54WeightLoader(
        SimpleNamespace(metadata_path=full_snap, snapshot=full_snap, tensors={}),
        torch.device("cpu"),
        shard=TensorParallelShard(rank=0, world_size=4),
        mtp=True,
        compress_expert_scales=True,
    )
    assert full_loader.needs_expert_scale_scratch(mtp=True) is False


def test_glm54_vision_direct_weight_loader_handles_bvt_quant_method(tmp_path: Path) -> None:
    from hyperflare_recipes.recipes.glm54.weights import _Glm54DirectWeightLoader

    snap = _make_glm54_bvt_snapshot(tmp_path, layers=(3,), tp_degree=4)
    manifest = SimpleNamespace(
        metadata_path=snap,
        snapshot=snap,
        tensors={
            "model.visual.blocks.0.attn.qkv.weight": SimpleNamespace(shard="model-00282.safetensors"),
            "model.visual.blocks.0.attn.qkv.bias": SimpleNamespace(shard="model-00282.safetensors"),
        },
    )
    vision_loader = _Glm54DirectWeightLoader(
        manifest,
        torch.device("cpu"),
        prefixes=("model.visual.",),
    )
    vision_loader._sources = {
        "model.visual.blocks.0.attn.qkv.weight": torch.zeros((3072, 1024), dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.bias": torch.zeros((3072,), dtype=torch.bfloat16),
    }
    # Must not invoke modelopt quantized_layers() on quant_method="bvt" checkpoints.
    assert vision_loader.quantization == {}
    assert vision_loader.linear_format("model.visual.blocks.0.attn.qkv") == "bfloat16"
