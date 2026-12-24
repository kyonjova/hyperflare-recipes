# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit, planning, parameter, model-tree, pool, and contract tests for GLM-5.4 (`glm54`)."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from google.protobuf import json_format
import pytest
import torch

from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.cli.config import Configuration
from ignition.errors import CapacityError, UsageError
from ignition.preparation import contract as ignition_contract
from ignition.preparation import rebuild_manifest
from ignition.preparation import runtime_core_pb2 as proto
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.glm54 import contract as glm54_contract
from hyperflare_recipes.recipes.glm54.model import (
    Glm54Config,
    Glm54TextConfig,
    create_model_tree,
    indexer_owner_layer,
    is_full_indexer_layer,
)
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool, page_bytes, swa_slot_bytes
from hyperflare_recipes.recipes.glm54.recipe import (
    RECIPE,
    Glm54Parameters,
    _EMBED_BYTES,
    _OFFLOADED_EXPERT_BYTES,
    _nvfp4_draft_head_bytes,
)
from hyperflare_recipes.recipes.glm54.state import continuation_layout

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30
MIB = 1 << 20
SM120_96G_BYTES = int(95.59 * GIB)


def _find_cached_hub(model) -> Path | None:
    candidates: list[Path] = []
    if env_hub := os.environ.get("HF_HUB_CACHE"):
        candidates.append(Path(env_hub))
    if env_home := os.environ.get("HF_HOME"):
        candidates.append(Path(env_home) / "hub")
    candidates.extend((Path("/data/cache/huggingface/hub"), Path.home() / ".cache/huggingface/hub"))
    for root in candidates:
        if model.cached(root):
            return root
    return None


def _gpu(index: int, free_bytes: int, capability: tuple[int, int] = (12, 0), *, total_bytes: int | None = None):
    total = free_bytes if total_bytes is None else total_bytes
    name = "NVIDIA B300" if capability == (10, 3) else "NVIDIA RTX PRO 6000 Blackwell"
    return planning.Gpu(index, name, f"GPU-{index:04d}", total, free_bytes, capability)


def _resolve_cli(argv: list[str], *, configuration: Configuration | None = None):
    model = resolve("glm-5.4-nvfp4")
    args = parse_args(argv, recipes=recipes())
    return preparation.resolve_parameters(model, args, configuration)


# ---------------------------------------------------------------------------
# Registration, lazy import, and checkpoint declaration
# ---------------------------------------------------------------------------


def test_glm54_registration_aliases_and_lazy_import():
    assert "glm-5.4-nvfp4" in aliases()
    model = resolve("glm-5.4-nvfp4")
    assert model.recipe is RECIPE
    assert model.recipe.name == "glm54"
    assert model.recipe.served_model_name == "GLM-5.4"
    ckpt = model.checkpoint
    assert ckpt.repository == "RadixArk/GLM-5.4-NVFP4"
    assert ckpt.revision == "846b0582a7c70ddbfc435c6f4a974833139c2c97"
    assert ckpt.architecture == "GlmLoopForConditionalGeneration"
    assert resolve(ckpt.repository).checkpoint is ckpt
    assert resolve(f"{ckpt.repository}@{ckpt.revision}").checkpoint is ckpt
    assert RECIPE.context == 1_048_576
    assert RECIPE.page_tokens == 64
    assert RECIPE.tensor_parallel == (4, 8)
    assert RECIPE.b12x_environment == {"B12X_W4A16_A4_PREFILL": "1"}
    assert RECIPE.sampling_defaults.as_dict() == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
        "seed": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }

    # Importing the recipe declaration must not pull PyTorch or serving libraries.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import hyperflare_recipes.recipes.glm54 as pkg;"
            " from hyperflare_recipes.recipes.glm54.recipe import RECIPE;"
            " assert RECIPE.name == 'glm54';"
            " assert not {'torch', 'transformers', 'flare_heliopause', 'huggingface_hub', 'pynvml'} & set(sys.modules)",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_glm54_cached_checkpoint_bytes_match_declaration():
    model = resolve("glm-5.4-nvfp4")
    hub = _find_cached_hub(model)
    if hub is None:
        pytest.skip("RadixArk/GLM-5.4-NVFP4 is not cached locally")
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    tensors = inspect_indexed_checkpoint(model.snapshot(hub)).tensors
    ckpt = model.checkpoint
    assert ckpt.stored_bytes == sum(t.nbytes for t in tensors.values())
    assert ckpt.device_bytes == ckpt.stored_bytes
    assert ckpt.draft_bytes == sum(
        t.nbytes for name, t in tensors.items() if name.startswith("model.language_model.layers.78.")
    )
    assert _OFFLOADED_EXPERT_BYTES == sum(
        t.nbytes
        for name, t in tensors.items()
        if ".mlp.experts." in name
        and not name.startswith("model.language_model.layers.78.")
        and (name.endswith(".weight") or name.endswith(".weight_scale"))
    )


# ---------------------------------------------------------------------------
# Planner behavior across SM120 95.6 GiB (TP4 offload / TP8 resident) and 180 GiB TP4
# ---------------------------------------------------------------------------


def test_planner_rejects_tp4_resident_on_95g_sm120_and_accepts_offload():
    model = resolve("glm-5.4-nvfp4")
    gpus_4x96 = tuple(_gpu(i, SM120_96G_BYTES, (12, 0), total_bytes=96 * GIB) for i in range(4))

    resident_fit = planning.fit(model.recipe, model.checkpoint, gpus_4x96, parameters=model.recipe.parameters, reserve_bytes=0)
    assert not resident_fit.fits
    assert 99.0 * GIB < resident_fit.weights_bytes < 100.5 * GIB

    with pytest.raises(CapacityError) as exc_info:
        planning.plan(model.recipe, model.checkpoint, gpus_4x96, selected=(0, 1, 2, 3), parameters=model.recipe.parameters, reserve_bytes=0)
    assert "--enable-offload --offload-only" in str(exc_info.value)

    # TP4 with --enable-offload fits comfortably on 4x 95.59 GiB SM120.
    offload_params = _resolve_cli(["debug-serve", "glm-5.4-nvfp4", "--enable-offload"])
    assert offload_params.tiered_moe_offload.enabled is True
    assert offload_params.tiered_moe_offload.resolved_predictor_mode(world_size=4) == "none"
    offload_plan = planning.plan(
        model.recipe, model.checkpoint, gpus_4x96, selected=(0, 1, 2, 3), parameters=offload_params, reserve_bytes=0
    )
    assert offload_plan.fits
    assert offload_plan.world_size == 4
    assert 8.5 * GIB < offload_plan.weights_bytes < 10.0 * GIB

    # Export with --enable-offload --offload-only also fits on 4x 95.59 GiB SM120.
    export_offload = _resolve_cli(["export", "glm-5.4-nvfp4", "--enable-offload", "--offload-only"])
    export_plan = planning.plan(
        model.recipe, model.checkpoint, gpus_4x96, selected=(0, 1, 2, 3), parameters=export_offload, reserve_bytes=0
    )
    assert export_plan.fits
    assert export_plan.weights_bytes == offload_plan.weights_bytes


def test_planner_accepts_tp8_resident_on_95g_sm120_and_tp4_resident_on_180g():
    model = resolve("glm-5.4-nvfp4")

    # 8x 95.59 GiB SM120: auto-selection skips TP4 (does not fit) and lands on TP8 resident.
    gpus_8x96 = tuple(_gpu(i, SM120_96G_BYTES, (12, 0), total_bytes=96 * GIB) for i in range(8))
    tp8_plan = planning.plan(model.recipe, model.checkpoint, gpus_8x96, parameters=model.recipe.parameters, reserve_bytes=0)
    assert tp8_plan.fits
    assert tp8_plan.world_size == 8
    assert 51.0 * GIB < tp8_plan.weights_bytes < 52.5 * GIB
    assert tp8_plan.page_tokens == 64

    # 4x 180 GiB SM120 and 4x 180 GiB SM103 both accept TP4 resident.
    for capability in ((12, 0), (10, 3)):
        gpus_4x180 = tuple(_gpu(i, 180 * GIB, capability) for i in range(4))
        tp4_plan = planning.plan(
            model.recipe, model.checkpoint, gpus_4x180, parameters=model.recipe.parameters, reserve_bytes=0
        )
        assert tp4_plan.fits
        assert tp4_plan.world_size == 4
        assert tp4_plan.page_tokens == 64


# ---------------------------------------------------------------------------
# Glm54Parameters CLI parsing, validation, weight/cost adjustments, serialization
# ---------------------------------------------------------------------------


def test_glm54_parameters_cli_resolution_and_validation(tmp_path):
    model = resolve("glm-5.4-nvfp4")
    config_path = tmp_path / "flare.toml"
    config_path.write_text("")
    configuration = Configuration.load(config_path)

    defaults = _resolve_cli(["export", "glm-5.4-nvfp4"], configuration=configuration)
    assert isinstance(defaults, Glm54Parameters)
    assert defaults.online_mxfp8.enabled is True
    assert defaults.compress_expert_scales is True
    assert defaults.draft_expert_quantization == "nvfp4_w4a16"
    assert defaults.draft_projection_quantization == "nvfp4"
    assert defaults.draft_quantization.draft_head_quantization == "nvfp4"
    assert defaults.host_embedding is False
    assert defaults.paged_swa is False
    assert defaults.stream_overlap.enabled is True

    overridden = _resolve_cli(
        [
            "export",
            "glm-5.4-nvfp4",
            "--no-online-mxfp8",
            "--no-compress-expert-scales",
            "--draft-expert-quantization",
            "bf16",
            "--draft-projection-quantization",
            "mxfp8",
            "--draft-head-quantization",
            "bf16",
            "--host-embedding",
            "--paged-swa",
            "--no-stream-overlap",
        ],
        configuration=configuration,
    )
    assert overridden.online_mxfp8.enabled is False
    assert overridden.compress_expert_scales is False
    assert overridden.draft_expert_quantization == "bf16"
    assert overridden.draft_projection_quantization == "mxfp8"
    assert overridden.draft_quantization.draft_head_quantization == "bf16"
    assert overridden.host_embedding is True
    assert overridden.paged_swa is True
    assert overridden.stream_overlap.enabled is False

    # --no-mtp clears draft quantization and rejects explicit draft flags.
    no_mtp = _resolve_cli(["export", "glm-5.4-nvfp4", "--no-mtp"], configuration=configuration)
    assert no_mtp.speculation is None
    assert no_mtp.draft_expert_quantization is None
    assert no_mtp.draft_projection_quantization is None
    assert no_mtp.draft_quantization.draft_head_quantization is None

    for flag_pair in (
        ("--draft-expert-quantization", "bf16"),
        ("--draft-projection-quantization", "bf16"),
        ("--draft-head-quantization", "bf16"),
    ):
        with pytest.raises(UsageError, match="disables speculation"):
            _resolve_cli(["export", "glm-5.4-nvfp4", "--no-mtp", *flag_pair], configuration=configuration)
        with pytest.raises(UsageError, match="positive learned draft depth"):
            _resolve_cli(["export", "glm-5.4-nvfp4", "--mtp-draft-tokens", "0", *flag_pair], configuration=configuration)

    # --mtp-draft-tokens 0 without explicit draft flags validates cleanly.
    depth_zero = _resolve_cli(["export", "glm-5.4-nvfp4", "--mtp-draft-tokens", "0"], configuration=configuration)
    assert depth_zero.speculation is not None and depth_zero.speculation.draft_tokens == 0

    # Explicit --compress-expert-scales is rejected on SM103; implicit default falls back cleanly.
    sm103_gpus = tuple(_gpu(i, 180 * GIB, (10, 3)) for i in range(4))
    explicit_csf = _resolve_cli(["export", "glm-5.4-nvfp4", "--compress-expert-scales"], configuration=configuration)
    with pytest.raises(UsageError, match="SM120/SM121"):
        planning.plan(
            model.recipe,
            model.checkpoint,
            sm103_gpus,
            selected=(0, 1, 2, 3),
            parameters=explicit_csf,
            explicit_flags=frozenset({"--compress-expert-scales"}),
            reserve_bytes=0,
        )

    # Direct constructor type and choice checks.
    with pytest.raises(TypeError, match="compress_expert_scales"):
        Glm54Parameters(compress_expert_scales="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="draft_expert_quantization"):
        Glm54Parameters(draft_expert_quantization="fp8")
    with pytest.raises(ValueError, match="draft_projection_quantization"):
        Glm54Parameters(draft_projection_quantization="fp8")
    with pytest.raises(TypeError, match="host_embedding"):
        Glm54Parameters(host_embedding=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="paged_swa"):
        Glm54Parameters(paged_swa=0)  # type: ignore[arg-type]


@pytest.mark.parametrize("world_size", [4, 8])
def test_glm54_adjust_weights_bytes_tracks_every_diet_component(world_size):
    ckpt = RECIPE.checkpoints[0]
    base = RECIPE.parameters

    diet_dev = RECIPE.weights_bytes(ckpt, world_size, base)
    diet_host = RECIPE.weights_bytes(ckpt, world_size, replace(base, host_embedding=True))
    assert diet_dev - diet_host == _EMBED_BYTES

    no_mxfp8 = RECIPE.weights_bytes(ckpt, world_size, replace(base, online_mxfp8=replace(base.online_mxfp8, enabled=False)))
    assert no_mxfp8 > diet_dev

    no_csf = RECIPE.weights_bytes(ckpt, world_size, replace(base, compress_expert_scales=False))
    assert no_csf > diet_dev

    bf16_draft_experts = RECIPE.weights_bytes(ckpt, world_size, replace(base, draft_expert_quantization="bf16"))
    assert bf16_draft_experts > diet_dev

    bf16_draft_proj = RECIPE.weights_bytes(ckpt, world_size, replace(base, draft_projection_quantization="bf16"))
    assert bf16_draft_proj > diet_dev

    bf16_draft_head = RECIPE.weights_bytes(
        ckpt,
        world_size,
        replace(base, draft_quantization=replace(base.draft_quantization, draft_head_quantization="bf16")),
    )
    assert diet_dev - bf16_draft_head == _nvfp4_draft_head_bytes(world_size)

    no_mtp = RECIPE.weights_bytes(ckpt, world_size, base.without_speculation())
    assert no_mtp < diet_dev

    offload = RECIPE.weights_bytes(
        ckpt,
        world_size,
        replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True, offload_only=True)),
    )
    assert offload < diet_dev // 4


def test_glm54_manifest_reproduction_and_to_dict(monkeypatch):
    monkeypatch.setattr("ignition.preparation.source_identity.source_identity", lambda: "test-source")
    model = resolve("glm-5.4-nvfp4")
    gpus = tuple(_gpu(i, 180 * GIB, (12, 0)) for i in range(4))

    # Default parameters
    default_plan = planning.plan(model.recipe, model.checkpoint, gpus, parameters=model.recipe.parameters, reserve_bytes=0)
    default_dict = default_plan.to_dict()
    assert default_dict["online_mxfp8"] is True
    assert default_dict["compress_expert_scales"] is True
    assert default_dict["host_embedding"] is False
    assert default_dict["paged_swa"] is False
    assert default_dict["speculation"]["draft_head_quantization"] == "nvfp4"
    assert default_dict["speculation"]["draft_expert_quantization"] == "nvfp4_w4a16"
    assert default_dict["speculation"]["draft_projection_quantization"] == "nvfp4"

    manifest_dict = rebuild_manifest.from_plan(SimpleNamespace(directory=None), default_plan, compiled_forwards=True)
    encoded = json_format.ParseDict(manifest_dict, proto.PreparationManifest())
    decoded = proto.PreparationManifest.FromString(encoded.SerializeToString())
    manifest_keys = {entry.key for entry in decoded.parameters}
    assert {
        "online_mxfp8",
        "compress_expert_scales",
        "host_embedding",
        "paged_swa",
        "speculation.draft_head_quantization",
        "speculation.draft_expert_quantization",
        "speculation.draft_projection_quantization",
    } <= manifest_keys

    # Non-default parameters reproduce cleanly and round-trip through from_manifest.
    custom_params = _resolve_cli(
        [
            "export",
            "glm-5.4-nvfp4",
            "--no-online-mxfp8",
            "--no-compress-expert-scales",
            "--draft-expert-quantization",
            "bf16",
            "--draft-projection-quantization",
            "mxfp8",
            "--draft-head-quantization",
            "bf16",
            "--host-embedding",
            "--paged-swa",
        ]
    )
    custom_plan = planning.plan(model.recipe, model.checkpoint, gpus, parameters=custom_params, reserve_bytes=0)
    repro = custom_plan.parameters.reproduction_args(custom_plan.parameter_context)
    assert "--no-online-mxfp8" in repro
    assert "--no-compress-expert-scales" in repro
    assert "--host-embedding" in repro
    assert "--paged-swa" in repro
    assert "--draft-expert-quantization" in repro and "bf16" in repro
    assert "--draft-projection-quantization" in repro and "mxfp8" in repro
    assert "--draft-head-quantization" in repro

    raw_manifest = {
        k: v
        for k, _, v in custom_plan.parameters.manifest_parameters(custom_plan.parameter_context)
    }
    hydrated = model.recipe.parameters.from_manifest(raw_manifest)
    assert hydrated.online_mxfp8.enabled is False
    assert hydrated.compress_expert_scales is False
    assert hydrated.host_embedding is True
    assert hydrated.paged_swa is True
    assert hydrated.draft_expert_quantization == "bf16"
    assert hydrated.draft_projection_quantization == "mxfp8"
    assert hydrated.draft_quantization.draft_head_quantization == "bf16"

    # --no-mtp omits draft quantization entries from manifest, reproduction_args, and to_dict.
    no_mtp_params = model.recipe.parameters.without_speculation()
    no_mtp_plan = planning.plan(model.recipe, model.checkpoint, gpus, parameters=no_mtp_params, reserve_bytes=0)
    no_mtp_ctx = no_mtp_plan.parameter_context
    no_mtp_keys = {k for k, _, _ in no_mtp_params.manifest_parameters(no_mtp_ctx)}
    assert "speculation.draft_head_quantization" not in no_mtp_keys
    assert "speculation.draft_expert_quantization" not in no_mtp_keys
    assert "speculation.draft_projection_quantization" not in no_mtp_keys
    no_mtp_repro = no_mtp_params.reproduction_args(no_mtp_ctx)
    assert "--no-mtp" in no_mtp_repro
    assert "--draft-expert-quantization" not in no_mtp_repro
    assert "--draft-projection-quantization" not in no_mtp_repro
    assert "--draft-head-quantization" not in no_mtp_repro
    assert no_mtp_plan.to_dict()["speculation"] is None


# ---------------------------------------------------------------------------
# Glm54Config and create_model_tree validation
# ---------------------------------------------------------------------------


def test_glm54_config_and_model_tree_invariants(tmp_path):
    import hyperflare_recipes.recipes.glm54 as glm54_pkg

    cfg = Glm54Config(text_config=Glm54TextConfig())
    text = cfg.text_config
    assert text.loop_prelude_layers + text.loop_layers + text.loop_coda_layers == text.num_hidden_layers == 78
    assert text.effective_num_hidden_layers == 106
    assert text.mrope_section == (8, 12, 12)
    assert sum(text.mrope_section) * 2 == text.qk_rope_head_dim == 64

    full_layers = text.full_indexer_layers
    assert len(full_layers) == 21
    assert full_layers == (0, 1, 2, *range(6, 78, 4))
    shared_layers = tuple(i for i in range(78) if i not in full_layers)
    assert len(shared_layers) == 57
    for idx in shared_layers:
        owner = indexer_owner_layer(cfg, idx)
        assert owner < idx and is_full_indexer_layer(cfg, owner)
    assert is_full_indexer_layer(cfg, 78)

    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    assert glm54_pkg.create_model_tree is create_model_tree
    tree = create_model_tree(tmp_path)
    lm = tree.model.language_model
    assert len(lm.layers) == 78
    assert len(lm.loop_damp_gates) == 2
    for gate in lm.loop_damp_gates:
        assert tuple(gate.weight.shape) == (1, 6144)
        assert tuple(gate.bias.shape) == (1,)
    assert sum(layer.self_attn.indexer is not None for layer in lm.layers) == 21
    assert sum(layer.is_moe for layer in lm.layers) == 75

    # Invalid configuration invariants fail closed.
    with pytest.raises(ValueError, match="num_hidden_layers"):
        Glm54TextConfig(loop_prelude_layers=20, loop_layers=28, loop_coda_layers=24)
    with pytest.raises(ValueError, match="loop_cycles"):
        Glm54TextConfig(loop_cycles=1)
    with pytest.raises(ValueError, match="mrope_section"):
        Glm54TextConfig(
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 8_000_000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [8, 8, 8],
            }
        )
    with pytest.raises(ValueError, match="layer 0"):
        Glm54TextConfig(indexer_types=("shared",) + ("full",) * 77)


# ---------------------------------------------------------------------------
# Continuation layout, ContinuationPool, codec encodings, and Helios contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("paged_swa", [False, True])
def test_glm54_rank_costs_match_continuation_layout_and_page_bytes(world_size, mtp, paged_swa):
    from hyperflare_recipes.recipes.glm54.bootstrap import PreparationConfig

    cfg = Glm54Config(text_config=Glm54TextConfig())
    params = replace(
        RECIPE.parameters if mtp else RECIPE.parameters.without_speculation(),
        paged_swa=paged_swa,
    )
    gpus = tuple(_gpu(i, 180 * GIB, (12, 0)) for i in range(world_size))
    plan = planning.fit(RECIPE, RECIPE.checkpoints[0], gpus, parameters=params, reserve_bytes=0)
    prep = PreparationConfig(parameters=params, devices=tuple(range(world_size)))

    assert plan.page_tokens == prep.page_tokens == 64

    layout = continuation_layout(
        cfg,
        page_tokens=plan.page_tokens,
        mtp=mtp,
        paged_swa=paged_swa,
    )
    expected_page_bytes = page_bytes(
        cfg,
        page_tokens=plan.page_tokens,
        mtp=mtp,
        paged_swa=paged_swa,
    )
    assert plan.costs.state_row_bytes == layout.row_bytes
    assert plan.costs.page_bytes == expected_page_bytes
    assert swa_slot_bytes(cfg) == 2_351_104


def test_glm54_checkpoint_encoding():
    latent_enc = glm54_contract.checkpoint_encoding("cache.0.latent", torch.uint8, (4, 64, 656))
    expected_latent = getattr(ignition_contract.CodecEncoding, "LATENT_656", ignition_contract.CodecEncoding.BYTES)
    assert latent_enc == expected_latent
    assert (
        glm54_contract.checkpoint_encoding("layer0.latent_page", torch.uint8, (64, 656)) == expected_latent
    )
    assert (
        glm54_contract.checkpoint_encoding("layer26.loop1.latent", torch.uint8, (128, 656)) == expected_latent
    )
    assert (
        glm54_contract.checkpoint_encoding("cache.0.index", torch.uint8, (4, 64, 132))
        == ignition_contract.CodecEncoding.INDEX_132
    )
    assert (
        glm54_contract.checkpoint_encoding("layer0.index_page", torch.uint8, (64, 132))
        == ignition_contract.CodecEncoding.INDEX_132
    )
    assert (
        glm54_contract.checkpoint_encoding("last_hidden", torch.bfloat16, (6144,))
        == ignition_contract.default_field_encoding("last_hidden", torch.bfloat16, (6144,))
    )


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("paged_swa", [False, True])
def test_glm54_pool_history_regions_and_helios_contract(mtp, paged_swa):
    cfg = Glm54Config(text_config=Glm54TextConfig())
    pt = 64
    pool = ContinuationPool.allocate(
        cfg,
        slots=5,
        pages=4,
        device="meta",
        page_tokens=pt,
        mtp=mtp,
        paged_swa=paged_swa,
    )
    assert len(pool.decoder.layers) == 78
    assert len(pool.decoder.loop_layers) == 28
    assert len(pool.decoder.full_indexer_layers) == 21
    assert (pool.draft is not None) is mtp

    # Ring-mode cycle-1 SWA caches are strided views directly into state_pool spanning all rows.
    first_loop = pool.loop_layer(26)
    if paged_swa:
        assert tuple(first_loop.cache.shape) == (4, 64, 656)
        assert first_loop.cache.is_contiguous()
    else:
        assert tuple(first_loop.cache.shape) == (5, 128, 656)
        assert tuple(first_loop.cache.stride()) == (pool.layout.row_bytes, 656, 1)

    buffers: dict[str, torch.Tensor] = {
        "state_pool": pool.backing,
        "request_pending_token": torch.empty((5,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((4, 16), dtype=torch.int32, device="meta"),
    }
    if mtp:
        buffers["draft_page_tables"] = torch.empty((4, 16), dtype=torch.int32, device="meta")

    regions = pool.history_regions(buffers, replicated=True)
    expected_count = (129 if mtp else 127) if paged_swa else (101 if mtp else 99)
    assert len(regions) == expected_count

    loop_regions = [r for r in regions if ".loop1.latent" in r["storage"]["buffer"]]
    full_latent_regions = [
        r
        for r in regions
        if r["storage"]["buffer"].endswith(".latent") and ".loop1.latent" not in r["storage"]["buffer"]
    ]
    index_regions = [r for r in regions if r["storage"]["buffer"].endswith(".index")]

    assert len(loop_regions) == (28 if paged_swa else 0)
    assert len(full_latent_regions) == (79 if mtp else 78)
    assert len(index_regions) == (22 if mtp else 21)

    for r in full_latent_regions + index_regions + loop_regions:
        assert r["kind"] == proto.PAGED_LATENT
        assert r["window_tokens"] == 0
        assert r["tokens_per_record"] == 1
        assert r["replicated"] is True

    # Verify full Helios ModelContract assembly passes Protobuf schema validation.
    signatures = {
        "decode1": GraphSignature(
            kind="decode",
            batch_capacity=1,
            token_capacity=1,
            inputs=("request_state_rows", "row_slot_ids", "row_generations", "live_rows"),
        ),
    }
    model_contract = glm54_contract.prepare(
        signatures,
        buffers,
        pool,
        page_tokens=pt,
        draft_lag=1 if mtp else None,
        rows=1,
        regions=regions,
    )
    parsed = json_format.ParseDict(model_contract, proto.ModelContract())
    assert parsed.vocabulary == 154_880
    assert parsed.cache.page_tokens == pt
    assert len(parsed.cache.regions) == 1 + expected_count
    assert len(parsed.cache.page_tables) == (2 if mtp else 1)
    assert len(parsed.cache.codec_layout.fields) > 0
    assert parsed.frontend.position_dimensions == 0
    assert parsed.vision.feature_slots == 0
    assert list(parsed.vision.patch_capacities) == []


def test_glm54_chat_template_annotation_patch(tmp_path):
    """GLM-5.4 chat template annotation validates exact digests and inserts six message marks."""
    import hashlib
    import json
    from pathlib import Path
    from hyperflare_recipes.recipes.glm54.frontend import ASSETS, chat_template_asset

    patch_path = ASSETS / "chat_template.patch.json"
    patch = json.loads(patch_path.read_text())
    assert patch["source"]["repository"] == "RadixArk/GLM-5.4-NVFP4"
    assert len(patch["insertions"]) == 6
    assert patch["insertions"] == sorted(patch["insertions"])

    # Mismatched bytes are rejected.
    (tmp_path / "chat_template.jinja").write_bytes(b"invalid template")
    with pytest.raises(ValueError, match="does not match"):
        chat_template_asset(tmp_path)

    # When the pinned snapshot is present in the local Hugging Face cache, verify round-trip.
    for hub_root in (
        Path("/data/cache/huggingface/hub"),
        Path.home() / ".cache/huggingface/hub",
    ):
        candidate = (
            hub_root
            / "models--RadixArk--GLM-5.4-NVFP4"
            / "snapshots"
            / patch["source"]["revision"]
            / "chat_template.jinja"
        )
        if candidate.is_file():
            raw = candidate.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == patch["source_sha256"]
            asset = chat_template_asset(candidate.parent)
            assert asset["sha256"] == patch["result_sha256"]
            assert asset["text"].count("{%- mark -%}") == 6
            assert asset["text"].replace("{%- mark -%}", "").encode("utf-8") == raw
            break
