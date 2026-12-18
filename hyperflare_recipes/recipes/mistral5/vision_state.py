# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 Pixtral patch uploads and generation-scoped image feature publication."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.vision_delivery import PreparedFeaturePublication

from .vision import (
    VISION_MAX_PATCHES,
    VISION_MAX_PATCHES_PER_SIDE,
    VISION_OUT_HIDDEN_SIZE,
    VISION_PATCHES_PER_FEATURE,
    VISION_PATCH_FEATURES,
    VisionMetadata,
)

# Per-request merged feature capacity; 16,384 features fits five 1540x1540 images (3,025 each).
FEATURES = 16384
HIDDEN = VISION_OUT_HIDDEN_SIZE
PATCH_FEATURES = VISION_PATCH_FEATURES
PATCHES_PER_FEATURE = VISION_PATCHES_PER_FEATURE
MAX_PATCHES_PER_SIDE = VISION_MAX_PATCHES_PER_SIDE
PATCH_CAPACITIES: tuple[int, ...] = (64, 256, 1024, 4096, VISION_MAX_PATCHES)


@dataclass(frozen=True)
class VisionInputs:
    """Fixed-capacity device input buffers matching the Helios Pixtral image upload ABI."""

    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        max_patches: int = PATCH_CAPACITIES[-1],
    ) -> VisionInputs:
        if max_patches <= 0 or max_patches % PATCHES_PER_FEATURE != 0:
            raise ValueError(
                f"Pixtral vision max_patches must be positive and divisible by {PATCHES_PER_FEATURE}"
            )
        return cls(
            torch.zeros((max_patches, PATCH_FEATURES), dtype=torch.float32, device=device),
            torch.zeros((max_patches, 2), dtype=torch.int64, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedVisionGeneration:
    """Validate Pixtral patch uploads, execute the prepared encoder, and publish merged features."""

    compilation_namespace_exclude = ("tiered_moe_offload", "tiered_moe_weights")

    def __init__(self, encoder, inputs: VisionInputs, state, completion, frame, sequence) -> None:
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self) -> None:
        self.forward()

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        m2 = PATCHES_PER_FEATURE
        max_side = e.config.max_patches_per_side if hasattr(e, "config") else MAX_PATCHES_PER_SIDE

        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // m2

        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % m2 == 0)
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < max_side))).all()

        errors = (~valid).to(torch.int32)
        usable = valid & live[:, None]
        metadata = VisionMetadata(
            position_ids=torch.where(usable, positions, 0),
            cu_seqlens=torch.where(valid, i.vision_cu_seqlens, 0),
            num_patches=torch.where(valid, count, 0),
        )
        source = torch.where(usable, pixels, 0).to(torch.bfloat16)
        output = e(source, metadata)

        valid_features = metadata.num_patches // m2
        feature_live = torch.arange(capacity // m2, device=count.device) < valid_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, valid_features, errors)
        return output, errors


__all__ = [
    "FEATURES",
    "HIDDEN",
    "MAX_PATCHES_PER_SIDE",
    "PATCHES_PER_FEATURE",
    "PATCH_CAPACITIES",
    "PATCH_FEATURES",
    "PreparedVisionGeneration",
    "VisionInputs",
]
