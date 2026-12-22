# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for DeepSeek V4.1 prepared-weight rebuild and CSF catalog registration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x._lib.quant.csf_blocks import CsfBlockPayload, Nvfp4CompactBlockPlane
from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
from b12x.moe.fused_moe._impl import B12XFP4ExpertWeights
from b12x.moe.fused_moe.weights import PreparedExperts

from hyperflare_recipes.components import weights as _component_weights  # noqa: F401 - registers CONTAINER_FIELDS
from hyperflare_recipes.recipes.deepseek41 import recipe as ds41_recipe
from hyperflare_recipes.recipes.deepseek41.engram import Tables
from hyperflare_recipes.recipes.deepseek41.prepared_weights import reconstruct_model_config
from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS, declare_weights, declared_views


def test_csf_containers_registered_and_enumerated_by_declare_weights():
    assert "nvfp4_csf" in CONTAINER_FIELDS["b12x.moe.fused_moe._impl.B12XFP4ExpertWeights"]
    assert "first" in CONTAINER_FIELDS["b12x._lib.quant.nvfp4_csf.Nvfp4CsfDecoder"]
    assert "scales" in CONTAINER_FIELDS["b12x._lib.quant.csf_blocks.Nvfp4CompactBlockPlane"]
    assert "storage" in CONTAINER_FIELDS["b12x._lib.quant.csf_blocks.CsfBlockPayload"]

    s1 = torch.zeros(64, dtype=torch.uint8)
    s2 = torch.zeros(64, dtype=torch.uint8)
    p1 = Nvfp4CompactBlockPlane(CsfBlockPayload(s1, 576, 160, 768, "mxfp4", True, 3, 3, 2), layout=0)
    p2 = Nvfp4CompactBlockPlane(CsfBlockPayload(s2, 5120, 18, 384, "mxfp4", True, 3, 3, 1), layout=0)
    decoder = Nvfp4CsfDecoder(
        first=p1,
        second=p2,
        programs=(),
        routing_programs=(),
        active=torch.zeros(1, dtype=torch.int32),
    )
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._impl import (
        PreparedWeightLayout,
        _PreparedW4A8Weights,
        _PreparedWeightRepresentation,
    )

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=4, hidden_size=5120, intermediate_size=576),
        constraints=moe.WeightPlanConstraints(scale_compression="csf"),
    )
    w1_fp4 = torch.zeros(4, 8, dtype=torch.int32)
    w2_fp4 = torch.zeros(4, 4, dtype=torch.int32)
    w1_bs = torch.empty(0, device="meta")
    w2_bs = torch.empty(0, device="meta")
    rep = _PreparedWeightRepresentation(
        quant_mode="w4a8_mx",
        layout=PreparedWeightLayout.QMMA_REPACKED,
        value=_PreparedW4A8Weights(
            w13_rp=w1_fp4,
            w13_sfb=w1_bs,
            w2_rp=w2_fp4,
            w2_sfb=w2_bs,
            num_experts=4,
            hidden_size=5120,
            intermediate_size=576,
            params_dtype=torch.bfloat16,
            n64_repack=True,
        ),
    )
    impl = B12XFP4ExpertWeights(
        plan=plan._impl,
        a1_gscale=torch.ones(4),
        w1_fp4=w1_fp4,
        w1_blockscale=w1_bs,
        w1_alphas=torch.ones(4),
        a2_gscale=torch.ones(4),
        w2_fp4=w2_fp4,
        w2_blockscale=w2_bs,
        w2_alphas=torch.ones(4),
        representation=rep,
        nvfp4_csf=decoder,
    )
    experts = PreparedExperts(plan=plan, _impl=impl)
    decl = declare_weights({"experts": experts}, components=("experts",))
    view_names = {name for name, *_ in declared_views(decl)}
    assert "experts._impl.nvfp4_csf.first.scales.storage" in view_names
    assert "experts._impl.nvfp4_csf.second.scales.storage" in view_names
    assert "experts._impl.w1_fp4" in view_names


def test_deepseek41_recipe_declares_rebuild_and_reconstructs_config():
    assert ds41_recipe.RECIPE.rebuild is ds41_recipe.rebuild

    fake_engram = {
        "token_map": [0, 1, 2, 3],
        "pad_token_id": 2,
        "compressed_vocabulary": 99092,
        "tables": [
            {
                "layer": 1,
                "rows": 368637184,
                "embedding_width": 256,
                "scale_block": 32,
                "encoding": "FP8_E4M3_E8M0",
                "hash": {"method": "XOR_MODULO", "orders": [2], "multipliers": [1], "primes": [3], "offsets": [0]},
                "shards": [
                    {
                        "rank": 0,
                        "first_row": 0,
                        "rows": 100,
                        "weights": [{"path": "/tmp/engram.safetensors", "offset": 0, "nbytes": 25600}],
                        "scales": [{"path": "/tmp/engram.safetensors", "offset": 25600, "nbytes": 800}],
                    }
                ],
            },
            {
                "layer": 14,
                "rows": 368637184,
                "embedding_width": 256,
                "scale_block": 32,
                "encoding": "FP8_E4M3_E8M0",
                "hash": {"method": "XOR_MODULO", "orders": [2], "multipliers": [1], "primes": [3], "offsets": [0]},
                "shards": [
                    {
                        "rank": 0,
                        "first_row": 0,
                        "rows": 100,
                        "weights": [{"path": "/tmp/engram.safetensors", "offset": 26400, "nbytes": 25600}],
                        "scales": [{"path": "/tmp/engram.safetensors", "offset": 52000, "nbytes": 800}],
                    }
                ],
            },
        ],
    }
    fake_cat = SimpleNamespace(views={"weights.vision['vision.patch']": None, "weights.draft.norm": None})
    fake_importer = SimpleNamespace(
        rank_catalog=lambda r=0: fake_cat,
        engram_manifest=lambda: fake_engram,
        serving_contract={"max_sequence_tokens": 1048576},
    )
    cfg = reconstruct_model_config(fake_importer, rank=0)
    assert cfg.layers == 40
    assert cfg.vision is not None
    assert cfg.draft.layers == 3
    assert cfg.draft.block_size == 5
    assert cfg.draft.noise_token == 128799
    assert cfg.draft.target_layers == (37, 38, 39)
    assert cfg.text["rms_norm_eps"] == 1e-20
    assert cfg.text["rope_theta"] == 10000
    assert cfg.text["compress_rope_theta"] == 160000
    assert cfg.text["rope_scaling"]["rope_type"] == "yarn"
    assert cfg.text["swiglu_limit"] == 10.0
    assert cfg.text["routed_scaling_factor"] == 1.5
    assert cfg.text["hc_sinkhorn_iters"] == 20
    assert cfg.text["hc_eps"] == 1e-6
    assert cfg.text["engram_layer_ids"] == [1, 14]
    assert cfg.text["engram_vocab_size"] == 16000000
    assert cfg.text["engram_compressed_vocab_size"] == 99092

    from b12x.sequence import engram as b12x_engram
    geom = b12x_engram.build_geometry(
        layer_ids=tuple(cfg.text["engram_layer_ids"]),
        base_table_size=cfg.text["engram_vocab_size"],
        compressed_vocab_size=cfg.text["engram_compressed_vocab_size"],
    )
    assert geom.num_embeddings == (384006168, 384016682)

    # Tables.export_metadata() preserves prepared_manifest spans verbatim.
    tables = Tables(
        geometry=SimpleNamespace(layer_ids=(1, 14)),
        token_map=(0, 1, 2, 3),
        sources={},
        inputs={},
        mailboxes={},
        sequence=torch.zeros(1, dtype=torch.int64),
        shard=SimpleNamespace(rank=0, world_size=4),
        row_mapping={},
        columns=torch.zeros(1, dtype=torch.int64),
        prefetch_mailboxes={1: None, 14: None},
        prepared_manifest=fake_engram,
    )
    exported = tables.export_metadata()
    assert exported["compressed_vocabulary"] == 99092
    assert len(exported["tables"]) == 2
    assert exported["tables"][0]["prefetch_buffer"] == "engram_1_prefetch"
    assert exported["tables"][0]["shards"][0]["weights"][0]["path"] == "/tmp/engram.safetensors"
    assert tables.resident_catalog() is None
