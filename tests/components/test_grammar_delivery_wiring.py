# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for shared asynchronous grammar delivery wiring across recipe components."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import grammar_delivery as grammar_delivery_mod
from hyperflare_recipes.components.grammar_delivery import (
    attach_recipe_grammar_delivery,
    recipe_max_packed_rows,
    resolve_grammar_delivery,
)


def test_resolve_grammar_delivery_tristate():
    default_gd = SimpleNamespace(tag="requests")
    explicit_gd = SimpleNamespace(tag="explicit")
    requests = SimpleNamespace(grammar_delivery=default_gd)
    bare_requests = SimpleNamespace()

    assert resolve_grammar_delivery(requests, None) is default_gd
    assert resolve_grammar_delivery(bare_requests, None) is None
    assert resolve_grammar_delivery(requests, False) is None
    assert resolve_grammar_delivery(requests, explicit_gd) is explicit_gd
    assert resolve_grammar_delivery(requests, None, enabled=False) is None
    assert resolve_grammar_delivery(requests, explicit_gd, enabled=False) is None


def test_recipe_max_packed_rows_covers_all_shape_catalogs():
    # Packed round catalog (batch, width, packed_tokens) takes packed_tokens and does not
    # inflate from derived dense speculative_shapes.
    cfg_round = SimpleNamespace(
        speculative_round_shapes=((4, 6, 16), (8, 4, 24)),
        speculative_shapes=((4, 6), (8, 4)),
    )
    assert recipe_max_packed_rows(8, cfg_round) == 24

    # Dense speculative_shapes catalog (batch, width) multiplies batch * width.
    cfg_dense = SimpleNamespace(speculative_shapes=((2, 4), (4, 3)))
    assert recipe_max_packed_rows(4, cfg_dense) == 12

    # DeepSeek4.1 / MiniMax M3 packed_speculative_shapes (batch, packed_tokens) alongside
    # width-1 speculative_shapes must size from packed_tokens rather than collapsing to capacity.
    cfg_packed = SimpleNamespace(
        speculative_shapes=((1, 1), (4, 1), (8, 1)),
        packed_speculative_shapes=((4, 16), (8, 64)),
    )
    assert recipe_max_packed_rows(8, cfg_packed) == 64

    # SM103 packed_speculative_depth_shapes (batch, width, packed_tokens).
    cfg_depth = SimpleNamespace(
        speculative_shapes=((8, 1),),
        packed_speculative_shapes=((8, 32),),
        packed_speculative_depth_shapes=((8, 4, 96),),
    )
    assert recipe_max_packed_rows(8, cfg_depth) == 96

    # Parallax packed_speculative_round_shapes (batch, width, drafts, packed_tokens).
    cfg_parallax = SimpleNamespace(
        speculative_round_shapes=((8, 1, 8),),
        packed_speculative_round_shapes=((4, 4, 3, 20),),
    )
    assert recipe_max_packed_rows(8, cfg_parallax) == 20

    # Request capacity and min_packed_rows act as lower bounds.
    assert recipe_max_packed_rows(16, SimpleNamespace()) == 16
    assert recipe_max_packed_rows(8, cfg_round, min_packed_rows=33) == 33


def test_recipe_max_packed_rows_real_deepseek41_and_minimax_m3_configs():
    from hyperflare_recipes.recipes.deepseek41.bootstrap import (
        PreparationConfig as DeepSeek41Config,
    )
    from hyperflare_recipes.recipes.minimax_m3.bootstrap import (
        PreparationConfig as MiniMaxM3Config,
    )

    ds_cfg = DeepSeek41Config()
    assert ds_cfg.packed_speculative_shapes
    expected_ds = max(tokens for _, tokens in ds_cfg.packed_speculative_shapes)
    assert expected_ds > ds_cfg.request_capacity
    assert recipe_max_packed_rows(ds_cfg.request_capacity, ds_cfg) == expected_ds

    # SM120 DeepSeek4.1 configs have packed_speculative_depths=False and may use smaller graph budgets
    # (e.g. 16); recipe_max_packed_rows must not touch packed_speculative_depth_shapes when disabled.
    class _DisabledDepthConfig:
        packed_speculative_depths = False
        packed_speculative_shapes = ((4, 32),)

        @property
        def packed_speculative_depth_shapes(self):
            raise AssertionError("packed_speculative_depth_shapes must not be read when disabled")

    assert recipe_max_packed_rows(4, _DisabledDepthConfig()) == 32

    from ignition.components.capacity import request_capacity

    mm_cfg = MiniMaxM3Config()
    assert mm_cfg.packed_speculative_shapes
    mm_capacity = request_capacity(mm_cfg.max_active)
    expected_mm = max(tokens for _, tokens in mm_cfg.packed_speculative_shapes)
    assert expected_mm > mm_capacity
    assert recipe_max_packed_rows(mm_capacity, mm_cfg) == expected_mm


def test_attach_recipe_grammar_delivery_forwards_sizing_and_readiness_interval(monkeypatch):
    calls: list[tuple[object, dict[str, object]]] = []
    sentinel = object()

    def fake_attach(requests, **kwargs):
        calls.append((requests, kwargs))
        return sentinel

    monkeypatch.setattr(grammar_delivery_mod.GrammarDeliveryState, "attach", staticmethod(fake_attach))

    requests = SimpleNamespace(capacity=8)
    completion = SimpleNamespace(token_capacity=6)
    cfg = SimpleNamespace(
        speculative_shapes=((8, 1),),
        packed_speculative_shapes=((8, 64),),
    )
    timings = SimpleNamespace(frame=torch.zeros((1,), dtype=torch.int32), timestamps=torch.zeros((2, 9), dtype=torch.int64))

    result = attach_recipe_grammar_delivery(
        requests,
        cfg,
        completion,
        timings=timings,
        readiness_interval=2,
    )
    assert result is sentinel
    assert len(calls) == 1
    attached_requests, kwargs = calls[0]
    assert attached_requests is requests
    assert kwargs == {
        "max_packed_rows": 64,
        "commit_token_capacity": 6,
        "frame": None,
        "timings": timings,
        "readiness_interval": 2,
    }


def test_attach_recipe_grammar_delivery_multi_rank_topology(monkeypatch):
    calls: list[dict[str, object]] = []
    sentinel = object()

    def fake_attach(requests, **kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(grammar_delivery_mod.GrammarDeliveryState, "attach", staticmethod(fake_attach))
    requests = SimpleNamespace(capacity=4, vocab_size=129_280)
    completion = SimpleNamespace(token_capacity=6)
    cfg = SimpleNamespace(speculative_shapes=((4, 2),))

    # Multi-rank topologies within 1..=16 attach identically on rank 0 and peer ranks.
    assert (
        attach_recipe_grammar_delivery(
            requests, cfg, completion, shard=SimpleNamespace(rank=0, world_size=2)
        )
        is sentinel
    )
    assert (
        attach_recipe_grammar_delivery(
            requests, cfg, completion, shard=SimpleNamespace(rank=1, world_size=2)
        )
        is sentinel
    )
    assert (
        attach_recipe_grammar_delivery(
            requests, cfg, completion, shard=SimpleNamespace(rank=3, world_size=4)
        )
        is sentinel
    )
    assert (
        attach_recipe_grammar_delivery(
            requests, cfg, completion, shard=SimpleNamespace(rank=15, world_size=16)
        )
        is sentinel
    )
    assert len(calls) == 4
    assert all(call == calls[0] for call in calls)

    # Topologies exceeding Helios's 16-rank limit fall back to synchronous grammar delivery.
    assert (
        attach_recipe_grammar_delivery(
            requests, cfg, completion, shard=SimpleNamespace(rank=0, world_size=17)
        )
        is None
    )

    # Multi-rank worst-case GRAMMAR_MASKS payload exceeding Helios's 64 MiB wire limit
    # falls back cleanly, while single-rank (no wire replication) still attaches.
    huge_cfg = SimpleNamespace(speculative_shapes=((5000, 1),))
    assert (
        attach_recipe_grammar_delivery(
            requests, huge_cfg, completion, shard=SimpleNamespace(rank=0, world_size=2)
        )
        is None
    )
    assert (
        attach_recipe_grammar_delivery(
            requests, huge_cfg, completion, shard=SimpleNamespace(rank=0, world_size=1)
        )
        is sentinel
    )

    # Single-rank (shard=None or world_size=1) attaches normally.
    assert attach_recipe_grammar_delivery(requests, cfg, completion) is sentinel
    assert (
        attach_recipe_grammar_delivery(
            requests, cfg, completion, shard=SimpleNamespace(rank=0, world_size=1)
        )
        is sentinel
    )
    assert len(calls) == 7


def test_grammar_delivery_enabled_rules():
    from hyperflare_recipes.components.grammar_delivery import (
        MAX_GRAMMAR_MASKS_PACKET_BYTES,
        grammar_delivery_enabled,
        grammar_masks_packet_bytes,
    )

    tp0 = SimpleNamespace(rank=0, world_size=0)
    tp1 = SimpleNamespace(rank=0, world_size=1)
    tp2_r0 = SimpleNamespace(rank=0, world_size=2)
    tp2_r1 = SimpleNamespace(rank=1, world_size=2)
    tp4_r3 = SimpleNamespace(rank=3, world_size=4)
    tp16_r15 = SimpleNamespace(rank=15, world_size=16)
    tp17_r0 = SimpleNamespace(rank=0, world_size=17)

    assert grammar_delivery_enabled() is True
    assert grammar_delivery_enabled(shard=tp0) is False
    assert grammar_delivery_enabled(shard=tp1) is True
    assert grammar_delivery_enabled(shard=tp2_r0) is True
    assert grammar_delivery_enabled(shard=tp2_r1) is True
    assert grammar_delivery_enabled(shard=tp4_r3) is True
    assert grammar_delivery_enabled(shard=tp16_r15) is True
    assert grammar_delivery_enabled(shard=tp17_r0) is False

    # DeepSeek-V4.1 C=32, w=8 (256 packed rows, vocab=129,280) sits well under 64 MiB.
    assert grammar_masks_packet_bytes(256, 129_280) < MAX_GRAMMAR_MASKS_PACKET_BYTES
    assert grammar_delivery_enabled(shard=tp4_r3, max_packed_rows=256, vocab_size=129_280) is True
    # Oversized multi-rank packet (> 64 MiB) is rejected; single-rank has no wire packet cap.
    assert grammar_masks_packet_bytes(5000, 129_280) > MAX_GRAMMAR_MASKS_PACKET_BYTES
    assert grammar_delivery_enabled(shard=tp2_r0, max_packed_rows=5000, vocab_size=129_280) is False
    assert grammar_delivery_enabled(shard=tp1, max_packed_rows=5000, vocab_size=129_280) is True


def test_non_default_readiness_interval_wait_bounds():
    from ignition.components.grammar_delivery import PreparedGrammarWait

    # Qwen3.8 allocates 2 intervals (0 = PLE, 1 = grammar_ready); DeepSeek4.1 allocates
    # len(layer_ids) + 1 intervals (0..N-1 = Engram, N = grammar_ready).
    frame = torch.zeros((1,), dtype=torch.int32)
    timings = SimpleNamespace(frame=frame, timestamps=torch.zeros((2, 3 * 3), dtype=torch.int64))
    gd = SimpleNamespace(
        ready=SimpleNamespace(cuda_event=1234),
        row_mask_index=torch.full((8,), -1, dtype=torch.int32),
        timings=timings,
        readiness_interval=2,
    )
    wait = PreparedGrammarWait(gd)
    assert wait.wait is not None
    assert wait.wait.interval == 2

    gd_oob = SimpleNamespace(
        ready=SimpleNamespace(cuda_event=1234),
        row_mask_index=torch.full((8,), -1, dtype=torch.int32),
        timings=timings,
        readiness_interval=3,
    )
    with pytest.raises(ValueError, match="outside its timestamp buffer"):
        PreparedGrammarWait(gd_oob)


def test_qwen38_device_request_state_allocates_with_inherited_grammar_delivery():
    from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState as QwenDeviceRequestState

    state = QwenDeviceRequestState.allocate("cpu", capacity=2)
    assert state.grammar_delivery is None
    assert state.ple_history.shape == (2, 2)


def test_prepared_speculative_distributions_row_offsets_and_mask_words_contract():
    from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
    from ignition.components.sampling import DeviceRequestState

    vocab, batch, width = 64, 2, 3
    requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    logits = torch.zeros((batch, width, vocab), dtype=torch.float32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    generations = torch.tensor([1, 2], dtype=torch.int64)
    live_rows = torch.tensor([2], dtype=torch.int32)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    row_offsets = torch.tensor([0, 3], dtype=torch.int32)

    # Without grammar delivery attached, row_offsets are cleared and unexpected run-time offsets fail.
    no_gd = PreparedSpeculativeDistributions(
        logits, requests, slots, generations, live_rows, drafts, row_offsets=row_offsets, grammar_delivery=False
    )
    assert no_gd.grammar_delivery is None
    assert no_gd.row_offsets is None
    assert not no_gd._has_row_offsets
    scratch = {name: getattr(no_gd, name) for name in no_gd.layout}
    no_gd._prepare_scores(scratch, logits)
    with pytest.raises(ValueError, match="row_offsets must match the prepared contract"):
        no_gd._prepare_scores(scratch, logits, row_offsets=row_offsets)

    # Under-sized mask_words are rejected; padded mask_words >= ceil(vocab/32) are accepted.
    timings = SimpleNamespace(
        frame=torch.zeros((1,), dtype=torch.int32),
        timestamps=torch.zeros((2, 6), dtype=torch.int64),
    )
    bad_gd = SimpleNamespace(
        mask_words=1,
        max_packed_rows=6,
        ready=SimpleNamespace(cuda_event=7),
        row_mask_index=torch.full((6,), -1, dtype=torch.int32),
        masks=torch.full((6, 1), -1, dtype=torch.int32),
        timings=timings,
        readiness_interval=1,
    )
    with pytest.raises(ValueError, match="mask_words"):
        PreparedSpeculativeDistributions(
            logits, requests, slots, generations, live_rows, drafts, row_offsets=row_offsets, grammar_delivery=bad_gd
        )

    good_gd = SimpleNamespace(
        mask_words=4,
        max_packed_rows=6,
        ready=SimpleNamespace(cuda_event=7),
        row_mask_index=torch.full((6,), -1, dtype=torch.int32),
        masks=torch.full((6, 4), -1, dtype=torch.int32),
        timings=timings,
        readiness_interval=1,
    )
    with_gd = PreparedSpeculativeDistributions(
        logits, requests, slots, generations, live_rows, drafts, row_offsets=row_offsets, grammar_delivery=good_gd
    )
    assert with_gd.grammar_delivery is good_gd
    assert with_gd.row_offsets is row_offsets
    assert with_gd._has_row_offsets
    assert with_gd._grammar_wait is not None
    with_gd.prepare_scores()
    saved_scratch = {name: getattr(with_gd, name) for name in with_gd.layout}
    with_gd.functional()
    assert with_gd.row_offsets is None
    with pytest.raises(ValueError, match="row_offsets must match the prepared contract"):
        with_gd._prepare_scores(saved_scratch, logits, candidates=drafts, row_offsets=None)
    with_gd._prepare_scores(saved_scratch, logits, candidates=drafts, row_offsets=row_offsets)


def test_parallel_draft_private_round_predicate():
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    round_normal = PreparedParallelDraftRound.__new__(PreparedParallelDraftRound)
    round_normal.owner = SimpleNamespace(study_width=None, completion=object())
    assert not round_normal._is_private_round()

    round_study = PreparedParallelDraftRound.__new__(PreparedParallelDraftRound)
    round_study.owner = SimpleNamespace(study_width=4, completion=object())
    assert round_study._is_private_round()

    round_no_completion = PreparedParallelDraftRound.__new__(PreparedParallelDraftRound)
    round_no_completion.owner = SimpleNamespace(study_width=None, completion=None)
    assert round_no_completion._is_private_round()


def test_gemma4_mixed_round_prepare_keeps_five_operations_and_shared_variant(monkeypatch):
    from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        PreparedSpeculativeDistributions,
        PreparedStochasticVerification,
        SpeculativeRngState,
    )
    from hyperflare_recipes.recipes.gemma4 import speculative as gemma4_speculative
    from hyperflare_recipes.recipes.gemma4.speculative import PreparedMixedRound
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import DeviceRequestState

    # Stub only CUDA-only kernel warmup/functionalization and CUDA-only PreparedSampling.
    for cls in (
        PreparedSpeculativeDistributions,
        PreparedDraftDistribution,
        PreparedStochasticVerification,
        PreparedSpeculativeCommit,
    ):
        monkeypatch.setattr(cls, "prepare", lambda self: None)
        monkeypatch.setattr(cls, "functional", lambda self, **kw: self)

    class _StubPromptSampler:
        def __init__(self, logits, requests, *args, grammar_delivery=None, **kwargs):
            self.grammar_delivery = (
                None
                if grammar_delivery is False
                else (requests.grammar_delivery if grammar_delivery is None else grammar_delivery)
            )

        def prepare(self):
            return None

        def functional(self, **kw):
            return self

    monkeypatch.setattr(gemma4_speculative, "PreparedSampling", _StubPromptSampler)
    monkeypatch.setattr(gemma4_speculative, "prepare_sampling_broadcast", lambda *args, **kw: None)

    batch, width, vocab = 2, 3, 64
    requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    requests.grammar_delivery = object()
    completion = CompletionOutputs.allocate((2, 4, VECTOR_TOKENS_FIELD + width), device="cpu")
    mixed_round = PreparedMixedRound.__new__(PreparedMixedRound)
    mixed_round.batch = batch
    mixed_round.width = width
    mixed_round.name = "test.mixed"
    mixed_round.session = None
    mixed_round.collectives = {"runtime": None, "vocabulary_runtime": None, "coordinator": None}
    mixed_round.requests = requests
    mixed_round.decode_completion = completion.private()
    mixed_round.prompt_completion = completion.private()
    mixed_round.frame = torch.zeros((1,), dtype=torch.int32)
    mixed_round.sequence = torch.zeros((1,), dtype=torch.int64)
    mixed_round.rng = SpeculativeRngState.allocate("cpu", capacity=4)
    mixed_round.candidates = torch.zeros((batch, width), dtype=torch.int64)
    mixed_round.drafts = torch.zeros((batch, width - 1), dtype=torch.int64)
    mixed_round.probabilities = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    mixed_round.valid = torch.zeros((batch, width - 1), dtype=torch.bool)
    mixed_round.seed = torch.zeros((batch,), dtype=torch.int64)
    mixed_round.offset = torch.zeros((batch,), dtype=torch.int64)
    mixed_round.sampled = torch.zeros((batch,), dtype=torch.int64)
    mixed_round.decoder = SimpleNamespace(
        scratch=SimpleNamespace(logits=torch.zeros((batch * width + 1, vocab), dtype=torch.float32)),
        release_outputs=lambda: None,
    )
    mixed_round.draft = SimpleNamespace(
        logits=torch.zeros((batch, vocab), dtype=torch.float32),
        release_examples=lambda: None,
    )
    mixed_round.validation = SimpleNamespace(functional=lambda **kw: None)
    mixed_round.mixed_batch = SimpleNamespace(functional=lambda: None)
    mixed_round.metadata = object()
    mixed_round.operations = None

    mixed_round.prepare()

    assert mixed_round.compilation_variant == "shared"
    assert isinstance(mixed_round.operations, tuple)
    assert len(mixed_round.operations) == 5
    target, proposals, verify, commit, prompt_sampler = mixed_round.operations
    assert len(proposals) == width - 1
    assert target.grammar_delivery is None
    assert commit.grammar_delivery is None
    assert prompt_sampler.grammar_delivery is None
    assert verify is not None


def test_packed_speculative_round_propagates_target_compilation_variant(monkeypatch):
    from hyperflare_recipes.components import packed_speculation
    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

    monkeypatch.setattr(
        packed_speculation,
        "PreparedCausalPrefixAllocation",
        lambda *args, **kwargs: SimpleNamespace(functional=lambda: None),
    )

    capacity, batch, width = 4, 2, 4
    inputs = SimpleNamespace(query_lengths=torch.zeros((capacity,), dtype=torch.int32))
    requests = SimpleNamespace(capacity=capacity)
    pool = SimpleNamespace(backing=torch.zeros((1,), dtype=torch.uint8))
    weights = SimpleNamespace(draft=SimpleNamespace(), shard=SimpleNamespace(world_size=1))
    owner = SimpleNamespace(
        inputs=inputs,
        requests=requests,
        pool=pool,
        weights=weights,
        collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
        session=None,
    )
    source = SimpleNamespace(batch=batch, width=width, owner=owner, distribution_confidence=True)
    prefix_limits = torch.full((capacity,), width, dtype=torch.int32)
    confidence_output = torch.zeros((2, capacity, width - 1), dtype=torch.float32)

    for variant in ("grammar", "shared"):
        target = SimpleNamespace(
            batch=batch,
            width=width,
            owner=owner,
            target_token_capacity=batch * width,
            compilation_variant=variant,
        )
        packed = PreparedPackedSpeculativeRound(
            source, target, prefix_limits, confidence_output, name=f"test.packed.{variant}"
        )
        assert packed.compilation_variant == variant


def test_qwen_context_absorption_sets_compilation_variant():
    from hyperflare_recipes.recipes.qwen38.dflash import PreparedQwenContextAbsorption

    for gd, expected in ((object(), "grammar"), (None, "shared")):
        decoder = SimpleNamespace(
            grammar_delivery=gd,
            functional=lambda **kw: None,
            release_outputs=lambda: None,
        )
        context = SimpleNamespace(functional=lambda: "functional_ctx")
        op = PreparedQwenContextAbsorption(decoder, context, session=None)
        assert op.compilation_variant == expected


def test_benchmark_state_filters_non_tensor_request_fields():
    from hyperflare_recipes.components.paged_state import PagedStateStorage
    from hyperflare_recipes.recipes.kimi3.bootstrap import _benchmark_state as kimi_benchmark_state
    from hyperflare_recipes.recipes.nemotron_h.bootstrap import _benchmark_state as nemotron_benchmark_state
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state import StateLayout

    layout = StateLayout.from_specs((("consumed_tokens", (1,), torch.int64),))
    pool = PagedStateStorage.allocate(layout, (("k", (16,)),), 2, 2, "cpu")
    pool.memory_capacity.copy_(torch.tensor([2, 2]))
    requests = DeviceRequestState.allocate("cpu", vocab_size=64, capacity=2)
    requests.grammar_delivery = SimpleNamespace(marker="attached")
    buffers = {"state_pool": pool.backing}

    for fn in (kimi_benchmark_state, nemotron_benchmark_state):
        state = fn(buffers, pool, requests, None)
        assert "request.grammar_delivery" not in state
        assert all(isinstance(v, torch.Tensor) for v in state.values())


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 to run live CUDA grammar delivery component tests",
)
def test_cuda_vocabulary_topk_and_softmax_async_grammar_masks():
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        SpeculativeAcceptance,
    )
    from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularySoftmax
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.grammar_delivery import (
        publish_single_token_grammar_proposals,
        track_capture_grammar_delivery,
    )
    from ignition.components.sampling import DeviceRequestState, RequestAdmission

    device = torch.device("cuda", 0)
    capacity, vocab, batch, width = 4, 128, 2, 3
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    sequence = torch.tensor([17], dtype=torch.int64, device=device)
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=capacity)
    completion = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 8), device=device)
    fake_cfg = SimpleNamespace(speculative_round_shapes=((2, 3, 6), (4, 1, 4)))
    gd = attach_recipe_grammar_delivery(requests, fake_cfg, completion, frame=frame)
    try:
        assert requests.grammar_delivery is gd
        assert gd.max_packed_rows == 6
        assert gd.commit_token_capacity == 8
        assert gd.readiness_interval == 0
        assert gd.timings is not None

        # Admit two live slots: slot 0 uses async per-row masks, slot 1 stays unconstrained (row_mask_index = -1).
        for slot in (0, 1):
            requests.admit(
                slot,
                RequestAdmission(
                    generation=slot + 1,
                    seed=100 + slot,
                    temperature=1.0,
                    top_p=1.0,
                    min_p=0.0,
                    top_k=4,
                    repetition_penalty=1.0,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    max_new_tokens=16,
                    eos_token_ids=(),
                ),
                [1, 2],
                consumed_tokens=2,
            )

        slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
        generations = torch.tensor([1, 2], dtype=torch.int64, device=device)
        live_rows = torch.tensor([2], dtype=torch.int32, device=device)
        drafts = torch.tensor([[10, 20], [30, 40]], dtype=torch.int64, device=device)
        limits = torch.tensor([3, 3], dtype=torch.int32, device=device)
        row_offsets = torch.tensor([0, 3], dtype=torch.int32, device=device)

        # Configure compact async masks for lane 0 packed rows 0, 1, 2 -> only tokens 5, 67, 100 respectively.
        # Lane 1 packed rows 3, 4, 5 stay -1 (unconstrained fast path).
        gd.row_mask_index.fill_(-1)
        gd.row_mask_index[0] = 0
        gd.row_mask_index[1] = 1
        gd.row_mask_index[2] = 2
        gd.masks.zero_()
        for r, allowed_tok in enumerate((5, 67, 100)):
            gd.masks[r, allowed_tok // 32] = 1 << (allowed_tok % 32)

        # High decoy logits at token 0 everywhere, moderate logits at allowed tokens.
        logits = torch.full((batch, width, vocab), -4.0, dtype=torch.bfloat16, device=device)
        logits[:, :, 0] = 8.0
        logits[0, 0, 5] = 2.0
        logits[0, 1, 67] = 2.0
        logits[0, 2, 100] = 2.0
        logits[1, :, 42] = 10.0

        # 0. PreparedSpeculativeDistributions warms HAS_ROW_OFFSETS=True in prepare() and enforces async masks.
        from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions

        spec_dist = PreparedSpeculativeDistributions(
            logits,
            requests,
            slots,
            generations,
            live_rows,
            drafts,
            token_limits=limits,
            row_offsets=row_offsets,
        )
        assert spec_dist.grammar_delivery is gd
        assert spec_dist._has_row_offsets
        spec_dist.prepare()
        spec_dist.functional()
        assert spec_dist.row_offsets is None
        spec_scratch = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in spec_dist.layout.items()
        }
        with pytest.raises(ValueError, match="row_offsets must match the prepared contract"):
            spec_dist.run(spec_scratch, logits, candidates=drafts, token_limits=limits, row_offsets=None)
        with track_capture_grammar_delivery() as trace_spec:
            spec_probs = spec_dist.run(
                spec_scratch, logits, candidates=drafts, token_limits=limits, row_offsets=row_offsets
            )
        assert gd.ready.cuda_event in trace_spec.freeze().waited_events
        assert spec_scratch["valid"].all().item()
        assert spec_probs[0, 0].argmax().item() == 5 and spec_probs[0, 0, 0].item() == 0.0
        assert spec_probs[0, 1].argmax().item() == 67 and spec_probs[0, 1, 0].item() == 0.0
        assert spec_probs[0, 2].argmax().item() == 100 and spec_probs[0, 2, 0].item() == 0.0
        assert spec_probs[1, 0].argmax().item() == 42

        # 0b. PreparedSpeculativeDistributions compact 2D [tokens, vocab] logits with sample_indices + row_offsets.
        compact_logits = logits.reshape(batch * width, vocab).contiguous()
        sample_indices = torch.arange(batch * width, dtype=torch.int64, device=device)
        spec_compact = PreparedSpeculativeDistributions(
            compact_logits,
            requests,
            slots,
            generations,
            live_rows,
            drafts,
            token_limits=limits,
            sample_indices=sample_indices,
            batch=batch,
            width=width,
            row_offsets=row_offsets,
        )
        assert spec_compact.grammar_delivery is gd
        assert spec_compact._has_row_offsets
        assert spec_compact._has_sample_indices
        spec_compact.prepare()
        spec_compact.functional()
        compact_scratch = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in spec_compact.layout.items()
        }
        with track_capture_grammar_delivery() as trace_compact:
            compact_probs = spec_compact.run(
                compact_scratch,
                compact_logits,
                candidates=drafts,
                token_limits=limits,
                sample_indices=sample_indices,
                row_offsets=row_offsets,
            )
        assert gd.ready.cuda_event in trace_compact.freeze().waited_events
        assert compact_scratch["valid"].all().item()
        assert compact_probs[0, 0].argmax().item() == 5 and compact_probs[0, 0, 0].item() == 0.0
        assert compact_probs[0, 1].argmax().item() == 67 and compact_probs[0, 1, 0].item() == 0.0
        assert compact_probs[0, 2].argmax().item() == 100 and compact_probs[0, 2, 0].item() == 0.0
        assert compact_probs[1, 0].argmax().item() == 42

        # 1. PreparedVocabularyTopKDistributions auto-inherits requests.grammar_delivery and waits on grammar_ready.
        topk = PreparedVocabularyTopKDistributions(
            logits,
            requests,
            slots,
            generations,
            live_rows,
            drafts,
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name="test.topk",
            max_top_k=4,
            token_limits=limits,
            row_offsets=row_offsets,
        )
        assert topk.grammar_delivery is gd
        topk.prepare()
        topk.functional()
        with track_capture_grammar_delivery() as trace_topk:
            ids, probs, valid = topk.run(logits, drafts, token_limits=limits, row_offsets=row_offsets)
        assert gd.ready.cuda_event in trace_topk.freeze().waited_events
        assert valid.all().item()
        assert ids[0, 0, 0].item() == 5 and probs[0, 0, 0].item() == pytest.approx(1.0, abs=1e-4)
        assert ids[0, 1, 0].item() == 67 and probs[0, 1, 0].item() == pytest.approx(1.0, abs=1e-4)
        assert ids[0, 2, 0].item() == 100 and probs[0, 2, 0].item() == pytest.approx(1.0, abs=1e-4)
        # Unconstrained lane 1 uses BF16 fast path and picks token 42 across all 3 positions.
        assert ids[1, :, 0].tolist() == [42, 42, 42]

        # 2. PreparedVocabularySoftmax target verification auto-inherits requests.grammar_delivery and enforces masks.
        # Full-softmax requires top_k <= 0 (unfiltered vocabulary).
        requests.top_k[:2].fill_(-1)
        probs_buf = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
        valid_buf = torch.empty((batch, width), dtype=torch.bool, device=device)
        vp = PreparedVocabularySoftmax(
            logits,
            probs_buf,
            valid_buf,
            requests,
            slots,
            generations,
            live_rows,
            drafts,
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name="test.vp_target",
            token_limits=limits,
            row_offsets=row_offsets,
        )
        assert vp.grammar_delivery is gd
        vp.prepare()
        vp.functional(session=None)
        with track_capture_grammar_delivery() as trace_vp:
            vp_probs, vp_valid, _ = vp.run(logits, drafts, token_limits=limits, row_offsets=row_offsets)
        assert gd.ready.cuda_event in trace_vp.freeze().waited_events
        assert vp_valid.all().item()
        assert vp_probs[0, 0].argmax().item() == 5 and vp_probs[0, 0, 0].item() == 0.0
        assert vp_probs[0, 1].argmax().item() == 67 and vp_probs[0, 1, 0].item() == 0.0
        assert vp_probs[0, 2].argmax().item() == 100 and vp_probs[0, 2, 0].item() == 0.0
        assert vp_probs[1, 0].argmax().item() == 42

        # 3. PreparedVocabularySoftmax proposal mode (tokens != None) opts out of grammar delivery.
        vp_proposal = PreparedVocabularySoftmax(
            logits[:, : width - 1].contiguous(),
            torch.empty((batch, width - 1, vocab), dtype=torch.float32, device=device),
            torch.empty((batch, width - 1), dtype=torch.bool, device=device),
            requests,
            slots,
            generations,
            live_rows,
            drafts,
            start=0,
            runtime=None,
            session=None,
            coordinator=None,
            name="test.vp_proposal",
            seeds=torch.zeros((batch,), dtype=torch.int64, device=device),
            offsets=torch.zeros((batch,), dtype=torch.int64, device=device),
            tokens=drafts,
            token_limits=limits,
        )
        assert vp_proposal.grammar_delivery is None

        # 4. PreparedSpeculativeCommit auto-records depth-1 commit carryover into gd, and supports opt-out.
        acceptance = SpeculativeAcceptance(
            token_ids=torch.tensor([[5, 67, 100], [42, 43, 44]], dtype=torch.int64, device=device),
            proposed_count=torch.tensor([2, 1], dtype=torch.int32, device=device),
            accepted_drafts=torch.tensor([1, 0], dtype=torch.int32, device=device),
            offered_drafts=torch.tensor([2, 2], dtype=torch.int32, device=device),
            valid=torch.tensor([True, True], dtype=torch.bool, device=device),
            rng_increment=torch.zeros((batch,), dtype=torch.int64, device=device),
            survival=torch.ones((batch, width - 1), dtype=torch.float32, device=device),
        )
        candidates = torch.tensor([[1, 5, 67], [2, 42, 43]], dtype=torch.int64, device=device)
        requests.pending_token[0] = 1
        requests.pending_token[1] = 2
        commit_opt_out = PreparedSpeculativeCommit(
            requests,
            acceptance,
            candidates,
            slots,
            generations,
            live_rows,
            completion,
            frame,
            sequence,
            logits=logits,
            token_limits=limits,
            grammar_delivery=False,
        )
        assert commit_opt_out.grammar_delivery is None
        commit = PreparedSpeculativeCommit(
            requests,
            acceptance,
            candidates,
            slots,
            generations,
            live_rows,
            completion,
            frame,
            sequence,
            logits=logits,
            token_limits=limits,
        )
        assert commit.grammar_delivery is gd
        commit.prepare()
        commit.functional(session=None)
        commit(logits, acceptance=acceptance, inputs=candidates, token_limits=limits)
        torch.cuda.synchronize(device)
        assert gd.last_commit_seq[0].item() == 17
        assert gd.last_emitted_count[0].item() == 2
        assert gd.last_emitted_tokens[0, :3].tolist() == [5, 67, -1]
        assert gd.last_commit_seq[1].item() == 17
        assert gd.last_emitted_count[1].item() == 1
        assert gd.last_emitted_tokens[1, :2].tolist() == [42, -1]

        # 5. publish_single_token_grammar_proposals records publish trace cleanly.
        with track_capture_grammar_delivery() as trace_pub:
            publish_single_token_grammar_proposals(requests, slots, generations, live_rows, sequence)
        torch.cuda.synchronize(device)
        assert int(gd.mailbox.device_view.data_ptr()) in trace_pub.freeze().published_mailboxes
        assert gd.mailbox.host_view[-1].item() == 17
    finally:
        gd.close()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 to run live CUDA grammar delivery component tests",
)
def test_cuda_sharded_vocabulary_async_grammar_masks(monkeypatch):
    """Verify non-zero vocab_offset (TP rank > 0) indexes CompactMasks by global token ID."""
    import hyperflare_recipes.components.vocabulary_sampling as vs_mod
    import hyperflare_recipes.components.vocabulary_topk as vk_mod
    from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularySoftmax
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.grammar_delivery import track_capture_grammar_delivery
    from ignition.components.sampling import DeviceRequestState, RequestAdmission

    class _TwoRankLocalGather:
        """Runs a deterministic in-process 2-rank column AllGather on one GPU."""

        def __init__(self, source, output, *, runtime, session, coordinator, name, dependencies=(), has_gate=False):
            self.output = output
            self.rank = runtime.rank
            self.world = runtime.world_size
            self.peer_buffer = runtime.peer_buffer

        def prepare(self):
            pass

        def functional(self, *, session=None):
            return self

        def __call__(self, source, output=None, gate=None):
            dst = self.output if output is None else output
            cols = source.shape[-1]
            # Store this rank's local slice; if both ranks have written, populate both slices.
            self.peer_buffer[self.rank] = source.clone()
            if dst.ndim == source.ndim and dst.shape[-1] == cols * self.world:
                for r in range(self.world):
                    if r in self.peer_buffer:
                        dst[..., r * cols : (r + 1) * cols].copy_(self.peer_buffer[r])
            elif dst.shape[0] == self.world:
                for r in range(self.world):
                    if r in self.peer_buffer:
                        dst[r].copy_(self.peer_buffer[r])
            return dst

        def run(self, source=None, output=None, gate=None):
            return self(source, output=output, gate=gate)

    monkeypatch.setattr(vk_mod, "PreparedAllGather", _TwoRankLocalGather)
    monkeypatch.setattr(vs_mod, "PreparedAllGather", _TwoRankLocalGather)

    device = torch.device("cuda", 0)
    capacity, vocab, local_vocab = 4, 128, 64
    batch, width = 2, 3
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=capacity)
    completion = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 8), device=device)
    fake_cfg = SimpleNamespace(speculative_round_shapes=((2, 3, 6), (4, 1, 4)))
    shared_buf_topk: dict[int, torch.Tensor] = {}
    shared_buf_vp: dict[int, torch.Tensor] = {}
    shard0_topk = SimpleNamespace(rank=0, world_size=2, peer_buffer=shared_buf_topk)
    shard1_topk = SimpleNamespace(rank=1, world_size=2, peer_buffer=shared_buf_topk)
    shard0_vp = SimpleNamespace(rank=0, world_size=2, peer_buffer=shared_buf_vp)
    shard1_vp = SimpleNamespace(rank=1, world_size=2, peer_buffer=shared_buf_vp)
    gd = attach_recipe_grammar_delivery(requests, fake_cfg, completion, frame=frame, shard=shard1_topk)
    assert gd is not None
    try:
        for slot in (0, 1):
            requests.admit(
                slot,
                RequestAdmission(
                    generation=slot + 1,
                    seed=200 + slot,
                    temperature=1.0,
                    top_p=1.0,
                    min_p=0.0,
                    top_k=4,
                    repetition_penalty=1.0,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    max_new_tokens=16,
                    eos_token_ids=(),
                ),
                [1, 2],
                consumed_tokens=2,
            )

        slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
        generations = torch.tensor([1, 2], dtype=torch.int64, device=device)
        live_rows = torch.tensor([2], dtype=torch.int32, device=device)
        drafts = torch.tensor([[10, 20], [30, 40]], dtype=torch.int64, device=device)
        limits = torch.tensor([3, 3], dtype=torch.int32, device=device)
        row_offsets = torch.tensor([0, 3], dtype=torch.int32, device=device)

        # Lane 0 packed rows:
        #   row 0 -> global token 5   (rank 0 shard [0..64))
        #   row 1 -> global token 67  (rank 1 shard [64..128), local col 3)
        #   row 2 -> global token 100 (rank 1 shard [64..128), local col 36)
        # Lane 1 packed rows 3..5 stay -1 (unconstrained -> picks global token 106 on rank 1).
        gd.row_mask_index.fill_(-1)
        gd.row_mask_index[0] = 0
        gd.row_mask_index[1] = 1
        gd.row_mask_index[2] = 2
        gd.masks.zero_()
        for r, allowed_tok in enumerate((5, 67, 100)):
            gd.masks[r, allowed_tok // 32] = 1 << (allowed_tok % 32)

        full_logits = torch.full((batch, width, vocab), -4.0, dtype=torch.bfloat16, device=device)
        full_logits[:, :, 0] = 8.0        # decoy on rank 0
        full_logits[:, :, 64] = 8.0       # decoy on rank 1 (local col 0)
        full_logits[0, 0, 69] = 9.0       # decoy on rank 1 (local col 5): must NOT match global token 5!
        full_logits[0, 0, 5] = 2.0
        full_logits[0, 1, 67] = 2.0
        full_logits[0, 2, 100] = 2.0
        full_logits[1, :, 106] = 10.0     # unconstrained winner on rank 1 (local col 42)
        logits_r0 = full_logits[:, :, :local_vocab].contiguous()
        logits_r1 = full_logits[:, :, local_vocab:].contiguous()

        # 1. PreparedVocabularyTopKDistributions across 2 shards (start=0 and start=64).
        topk0 = PreparedVocabularyTopKDistributions(
            logits_r0, requests, slots, generations, live_rows, drafts,
            start=0, runtime=shard0_topk, session=None, coordinator=None,
            name="test.topk_r0", max_top_k=4, token_limits=limits, row_offsets=row_offsets,
        )
        topk1 = PreparedVocabularyTopKDistributions(
            logits_r1, requests, slots, generations, live_rows, drafts,
            start=local_vocab, runtime=shard1_topk, session=None, coordinator=None,
            name="test.topk_r1", max_top_k=4, token_limits=limits, row_offsets=row_offsets,
        )
        assert topk0.grammar_delivery is gd and topk1.grammar_delivery is gd
        topk0.prepare(); topk0.functional()
        topk1.prepare(); topk1.functional()
        # Pass 1 populates both ranks' local summaries; pass 2 runs full gathered finalize on both ranks.
        topk0.run(logits_r0, drafts, token_limits=limits, row_offsets=row_offsets)
        topk1.run(logits_r1, drafts, token_limits=limits, row_offsets=row_offsets)
        with track_capture_grammar_delivery() as trace_topk:
            ids0, probs0, valid0 = topk0.run(logits_r0, drafts, token_limits=limits, row_offsets=row_offsets)
            ids1, probs1, valid1 = topk1.run(logits_r1, drafts, token_limits=limits, row_offsets=row_offsets)
        assert gd.ready.cuda_event in trace_topk.freeze().waited_events
        assert valid0.all().item() and valid1.all().item()
        for ids, probs in ((ids0, probs0), (ids1, probs1)):
            assert ids[0, 0, 0].item() == 5 and probs[0, 0, 0].item() == pytest.approx(1.0, abs=1e-4)
            assert ids[0, 1, 0].item() == 67 and probs[0, 1, 0].item() == pytest.approx(1.0, abs=1e-4)
            assert ids[0, 2, 0].item() == 100 and probs[0, 2, 0].item() == pytest.approx(1.0, abs=1e-4)
            assert ids[1, :, 0].tolist() == [106, 106, 106]

        # 2. PreparedVocabularySoftmax across 2 shards (start=0 and start=64, fused_summary=True).
        requests.top_k[:2].fill_(-1)
        probs_r0 = torch.empty((batch, width, local_vocab), dtype=torch.float32, device=device)
        probs_r1 = torch.empty((batch, width, local_vocab), dtype=torch.float32, device=device)
        valid_r0 = torch.empty((batch, width), dtype=torch.bool, device=device)
        valid_r1 = torch.empty((batch, width), dtype=torch.bool, device=device)
        vp0 = PreparedVocabularySoftmax(
            logits_r0, probs_r0, valid_r0, requests, slots, generations, live_rows, drafts,
            start=0, runtime=shard0_vp, session=None, coordinator=None,
            name="test.vp_r0", token_limits=limits, row_offsets=row_offsets, fused_summary=True,
        )
        vp1 = PreparedVocabularySoftmax(
            logits_r1, probs_r1, valid_r1, requests, slots, generations, live_rows, drafts,
            start=local_vocab, runtime=shard1_vp, session=None, coordinator=None,
            name="test.vp_r1", token_limits=limits, row_offsets=row_offsets, fused_summary=True,
        )
        assert vp0.grammar_delivery is gd and vp1.grammar_delivery is gd
        vp0.prepare(); vp0.functional(session=None)
        vp1.prepare(); vp1.functional(session=None)
        vp0.run(logits_r0, drafts, token_limits=limits, row_offsets=row_offsets)
        vp1.run(logits_r1, drafts, token_limits=limits, row_offsets=row_offsets)
        with track_capture_grammar_delivery() as trace_vp:
            p0, v0, _ = vp0.run(logits_r0, drafts, token_limits=limits, row_offsets=row_offsets)
            p1, v1, _ = vp1.run(logits_r1, drafts, token_limits=limits, row_offsets=row_offsets)
        assert gd.ready.cuda_event in trace_vp.freeze().waited_events
        assert v0.all().item() and v1.all().item()
        full_p = torch.cat([p0, p1], dim=-1)
        assert full_p[0, 0].argmax().item() == 5 and full_p[0, 0, 5].item() == pytest.approx(1.0, abs=1e-4)
        assert full_p[0, 0, 69].item() == 0.0
        assert full_p[0, 1].argmax().item() == 67 and full_p[0, 1, 67].item() == pytest.approx(1.0, abs=1e-4)
        assert full_p[0, 2].argmax().item() == 100 and full_p[0, 2, 100].item() == pytest.approx(1.0, abs=1e-4)
        assert full_p[1, 0].argmax().item() == 106
    finally:
        gd.close()
