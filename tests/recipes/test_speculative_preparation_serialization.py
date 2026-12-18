# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests ensuring speculative preparation owners omit catalog registries on serialization."""

from copy import copy
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.forward_metadata import dumps, loads
from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.recipes.qwen38.dflash import (
    SpeculativePreparation as Qwen38DFlashPreparation,
)
from hyperflare_recipes.recipes.qwen38.speculative_model import (
    SpeculativePreparation as Qwen38SpeculativePreparation,
)
from hyperflare_recipes.recipes.qwen38.tether import TetherSpeculativePreparation


class _UnserializableSentinel:
    def __reduce__(self):
        raise AssertionError(
            "preparation registry entry must not be serialized into forward payloads"
        )


class _Recorder:
    def __init__(self):
        self.rebound = []

    def rebind_pages_for_preparation(self, state):
        self.rebound.append(state)


def test_qwen38_speculative_preparation_omits_registries_on_forward_metadata_dumps():
    prep = Qwen38SpeculativePreparation.__new__(Qwen38SpeculativePreparation)
    sentinel = _UnserializableSentinel()
    mtp_mod = _Recorder()
    prep.owners = [sentinel]
    prep.decoders = [sentinel]
    prep.mtp_modules = [mtp_mod]
    prep.mtp_layer_idx = 40
    prep.residual_width = 2560
    prep.draft_tables = torch.zeros((2, 4), dtype=torch.int32)

    # Shallow copy used by PreparedMixedRound preserves shared registries.
    cloned = copy(prep)
    assert cloned.mtp_modules is prep.mtp_modules
    assert cloned.owners is prep.owners
    assert cloned.decoders is prep.decoders

    # Forward metadata serialization omits preparation-only registries without mutating live owner.
    restored = loads(dumps(SimpleNamespace(owner=prep)))
    assert restored.owner.owners == []
    assert restored.owner.decoders == []
    assert restored.owner.mtp_modules == []
    assert restored.owner.residual_width == 2560
    assert tuple(restored.owner.draft_tables.shape) == (2, 4)

    # Parent still retains mtp_modules for rebind_pages_for_preparation().
    assert prep.owners == [sentinel]
    assert prep.decoders == [sentinel]
    assert prep.mtp_modules == [mtp_mod]
    cache_state = object()
    prep.rebind_pages_for_preparation({40: cache_state})
    assert mtp_mod.rebound == [cache_state]


@pytest.mark.parametrize("cls", [DFlash2Preparation, Qwen38DFlashPreparation])
def test_dflash2_preparation_omits_registries_and_forwards_on_dumps(cls):
    prep = cls.__new__(cls)
    sentinel = _UnserializableSentinel()
    prep.owners = [sentinel]
    prep.forwards = SimpleNamespace(decoder=sentinel)
    if cls is Qwen38DFlashPreparation:
        prep.decoders = [sentinel]
    prep.block_size = 8

    cloned = copy(prep)
    assert cloned.owners is prep.owners
    assert cloned.forwards is prep.forwards

    restored = loads(dumps(SimpleNamespace(owner=prep)))
    assert restored.owner.owners == []
    assert restored.owner.forwards is None
    if cls is Qwen38DFlashPreparation:
        assert restored.owner.decoders == []
    assert restored.owner.block_size == 8
    assert prep.owners == [sentinel]


def test_tether_preparation_omits_registries_and_preserves_rebind():
    prep = TetherSpeculativePreparation.__new__(TetherSpeculativePreparation)
    sentinel = _UnserializableSentinel()
    draft_mod = _Recorder()
    prep.owners = [sentinel]
    prep.decoders = [sentinel]
    prep.tether_drafts = [draft_mod]
    prep.forwards = SimpleNamespace(draft=sentinel)
    prep.page_tokens = 64

    cloned = copy(prep)
    assert cloned.tether_drafts is prep.tether_drafts
    assert cloned.owners is prep.owners

    restored = loads(dumps(SimpleNamespace(owner=prep)))
    assert restored.owner.owners == []
    assert restored.owner.decoders == []
    assert restored.owner.tether_drafts == []
    assert restored.owner.forwards is None
    assert restored.owner.page_tokens == 64

    cache = {"layer": object()}
    prep.rebind_pages_for_preparation(cache)
    assert draft_mod.rebound == [cache]
