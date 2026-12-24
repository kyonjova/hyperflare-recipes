# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared recipe helper for allocating and binding asynchronous grammar delivery."""

from __future__ import annotations

from ignition.components.grammar_delivery import GrammarDeliveryState


def resolve_grammar_delivery(requests, grammar_delivery=None, *, enabled: bool = True):
    """Resolve tri-state grammar delivery binding (``False`` opts out, ``None`` inherits ``requests``)."""
    if not enabled or grammar_delivery is False:
        return None
    if grammar_delivery is None:
        return getattr(requests, "grammar_delivery", None)
    return grammar_delivery


def recipe_max_packed_rows(capacity: int, config, *, min_packed_rows: int = 0) -> int:
    """Derive the maximum packed verification row count across a recipe's shape catalogs."""
    max_rows = max(int(capacity), int(min_packed_rows))
    round_shapes = getattr(config, "speculative_round_shapes", None)
    if round_shapes is not None:
        for shape in round_shapes:
            rows = int(shape[2]) if len(shape) >= 3 else int(shape[0]) * int(shape[1])
            if rows > max_rows:
                max_rows = rows
    else:
        for shape in getattr(config, "speculative_shapes", None) or ():
            rows = int(shape[2]) if len(shape) >= 3 else int(shape[0]) * int(shape[1])
            if rows > max_rows:
                max_rows = rows
    for attr in (
        "packed_speculative_shapes",
        "packed_speculative_depth_shapes",
        "packed_speculative_round_shapes",
    ):
        if attr == "packed_speculative_depth_shapes" and not getattr(config, "packed_speculative_depths", True):
            continue
        for shape in getattr(config, attr, None) or ():
            rows = int(shape[-1])
            if rows > max_rows:
                max_rows = rows
    return max_rows


MAX_GRAMMAR_DELIVERY_WORLD_SIZE = 16
GRAMMAR_MASKS_PACKET_HEADER_BYTES = 24
MAX_GRAMMAR_MASKS_PACKET_BYTES = 64 * 1024 * 1024


def grammar_masks_packet_bytes(max_packed_rows: int, vocab_size: int) -> int:
    """Return the worst-case Helios multi-host ``GRAMMAR_MASKS`` wire packet size in bytes."""
    rows = int(max_packed_rows)
    mask_words = (int(vocab_size) + 31) // 32
    return GRAMMAR_MASKS_PACKET_HEADER_BYTES + rows * (1 + mask_words) * 4


def grammar_delivery_enabled(
    *,
    shard=None,
    max_packed_rows: int | None = None,
    vocab_size: int | None = None,
) -> bool:
    """Return whether this rank attaches asynchronous grammar delivery.

    Helios supports ``Execution.grammar_delivery`` across single-rank,
    single-host tensor-parallel, and multi-host tensor-parallel cores for
    ``1 <= world_size <= 16`` (bounded by Helios's ``u16`` rank-tracking masks
    and ``64 MiB`` ``GRAMMAR_MASKS`` wire packet capacity on multi-rank cores).
    """
    world_size = 1 if shard is None else int(shard.world_size)
    if not 1 <= world_size <= MAX_GRAMMAR_DELIVERY_WORLD_SIZE:
        return False
    if world_size > 1 and max_packed_rows is not None and vocab_size is not None:
        return (
            grammar_masks_packet_bytes(max_packed_rows, vocab_size)
            <= MAX_GRAMMAR_MASKS_PACKET_BYTES
        )
    return True


def attach_recipe_grammar_delivery(
    requests,
    config,
    completion,
    *,
    frame=None,
    timings=None,
    readiness_interval: int | None = None,
    min_packed_rows: int = 0,
    shard=None,
) -> GrammarDeliveryState | None:
    """Allocate and bind ``GrammarDeliveryState`` sized to a recipe's graph catalog.

    Derives ``max_packed_rows`` from the recipe's speculative round and packed shape
    catalogs plus request capacity, and ``commit_token_capacity`` from
    ``completion.token_capacity`` so exported manifests never under-size packed
    grammar buffers. Supports ``1 <= world_size <= 16`` matching Helios multi-rank
    and multi-host ``Execution.grammar_delivery``, falling back to ``None`` when
    the rank count exceeds 16 or the worst-case multi-rank ``GRAMMAR_MASKS``
    payload would exceed Helios's 64 MiB control packet limit.
    """
    max_rows = max(
        recipe_max_packed_rows(requests.capacity, config, min_packed_rows=min_packed_rows),
        int(requests.capacity),
    )
    vocab_size = getattr(requests, "vocab_size", None)
    if not grammar_delivery_enabled(
        shard=shard,
        max_packed_rows=max_rows,
        vocab_size=vocab_size,
    ):
        return None
    return GrammarDeliveryState.attach(
        requests,
        max_packed_rows=max_rows,
        commit_token_capacity=int(completion.token_capacity),
        frame=frame,
        timings=timings,
        readiness_interval=readiness_interval,
    )
