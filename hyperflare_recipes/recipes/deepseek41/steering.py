# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared directional and Schema-v2 Smart/subspace steering constants for DeepSeek V4.1 decoder layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import NamedTuple

from safetensors.torch import load as load_safetensors
import torch

from hyperflare_recipes.components.steering import (
    MAX_HEADER_BYTES,
    LayerSteeringV2,
    SteeringSidecarV2,
    load_sidecar_layers,
    load_sidecar_metadata,
    project_subspace_steering,
    validate_steering_branch,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(alpha|attn_row_gain|direction)$")
_V2_KEY_RE = re.compile(r"^layers\.([0-9]+)\.([a-z_]+)$")
_V2_FLAT_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(basis|read_basis|strength)$")
_V2_ATTN_FIELDS = (
    "basis", "strength", "read_basis", "attn_row_gain",
    "gate_dir", "gate_params", "gate_tau", "gate_temp",
    "clamp_negative", "mlp_strength",
)
_V2_SHARED_FIELDS = ("basis", "strength", "read_basis")
_V2_ONLY_KEY_SUFFIXES = (
    ".shared_basis",
    ".shared_read_basis",
    ".shared_strength",
    ".shared_gate_dir",
    ".shared_gate_params",
    ".shared_gate_tau",
    ".shared_gate_temp",
    ".shared_clamp_negative",
    ".gate_dir",
    ".gate_params",
    ".gate_tau",
    ".gate_temp",
    ".clamp_negative",
    ".mlp_strength",
)
_SMART_V2_KEY_SUFFIXES = (*_V2_ONLY_KEY_SUFFIXES, ".attn_row_gain")


def _read_bounded_safetensors_header(path: str | Path) -> tuple[dict, dict]:
    """Read and validate the bounded JSON header and __metadata__ of a safetensors sidecar."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"steering sidecar is not a file: {resolved}")
    file_size = resolved.stat().st_size
    if file_size < 8:
        raise ValueError(f"invalid or truncated steering sidecar file: {resolved}")
    with resolved.open("rb") as handle:
        header_len = int.from_bytes(handle.read(8), "little")
        if not 0 < header_len <= min(MAX_HEADER_BYTES, file_size - 8):
            raise ValueError(f"invalid or truncated steering sidecar header size: {resolved}")
        raw_header = handle.read(header_len)
    if len(raw_header) != header_len:
        raise ValueError(f"truncated steering sidecar header: {resolved}")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"steering sidecar header must be UTF-8 JSON: {resolved}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"steering sidecar header must be a JSON object: {resolved}")
    raw_metadata = header.get("__metadata__")
    if raw_metadata is not None and not isinstance(raw_metadata, dict):
        raise ValueError(f"steering sidecar __metadata__ must be a JSON object: {resolved}")
    return header, (raw_metadata or {})


def _uses_schema_v2(path: str | Path) -> bool:
    """Detect schema-v2 subspace or Smart Steering sidecars from bounded header metadata or keys."""
    header, metadata = _read_bounded_safetensors_header(path)
    if metadata.get("schema_version") == "2" or metadata.get("format") == "flare-runtime-steering-v2":
        return True
    return any(
        key != "__metadata__"
        and (
            _V2_FLAT_KEY_RE.match(key) is not None
            or key.endswith(_V2_ONLY_KEY_SUFFIXES)
        )
        for key in header
    )


def _uses_smart_steering_v2(path: str | Path) -> bool:
    """Return True when a schema-v2 sidecar uses SmartLayerSteering branches/gating/clamping."""
    header, metadata = _read_bounded_safetensors_header(path)
    if "read_site" in metadata or "target_writers" in metadata:
        return True
    return any(
        key != "__metadata__" and key.endswith(_SMART_V2_KEY_SUFFIXES)
        for key in header
    )


def _normalize_v2_scalar_strengths(
    sidecar: SteeringSidecarV2, device: torch.device
) -> SteeringSidecarV2:
    """Persist scalar strengths as FP32[1] tensors to share compiled layer templates and rebuild views."""
    normalized: dict[int, LayerSteeringV2] = {}
    changed = False
    for idx, branch in sidecar.layers.items():
        if isinstance(branch.strength, torch.Tensor):
            normalized[idx] = branch
        else:
            strength_dev = persistent_copy(torch.full((1,), float(branch.strength), dtype=torch.float32, device=device))
            record_numeric_tensor(strength_dev)
            normalized[idx] = LayerSteeringV2(
                basis=branch.basis,
                strength=strength_dev,
                read_basis=branch.read_basis,
            )
            changed = True
    if not changed:
        return sidecar
    return SteeringSidecarV2(
        layers=MappingProxyType(normalized),
        sha256=sidecar.sha256,
        read_site=sidecar.read_site,
    )


@weight_container(("alpha_tensor", "direction", "attention_gain_delta"))
@dataclass(frozen=True)
class LayerSteering:
    alpha_tensor: torch.Tensor
    direction: torch.Tensor
    attention_gain_delta: torch.Tensor


@weight_container(("attention", "shared"))
@dataclass(frozen=True)
class SmartLayerSteering:
    """Schema-v2 multi-rank / oblique / context-gated steering for one DeepSeek V4.1 layer.

    ``attention`` runs after ``attention_reduce`` (full reduced activation on every rank)
    and supports rank 1..3, oblique ``read_basis``, optional ``attn_row_gain``, one-sided
    projection clamping, and sigmoid context gating.
    ``shared`` runs on per-rank TP partials before ``mlp_reduce`` and is restricted to
    strictly linear subspace projection so TP summation remains exact.
    """

    attention: LayerSteeringV2 | None
    shared: LayerSteeringV2 | None


def _branch_structural_signature(branch: LayerSteeringV2 | None) -> tuple | None:
    if branch is None:
        return None
    strength_numel = branch.strength.numel() if isinstance(branch.strength, torch.Tensor) else 0
    return (
        int(branch.basis.shape[0]),
        str(branch.basis.dtype),
        branch.read_basis is not None,
        branch.attention_gain_delta is not None,
        branch.gate_dir is not None,
        branch.gate_tau is not None,
        bool(branch.clamp_negative),
        strength_numel,
    )


def steering_structural_signature(steering: LayerSteering | LayerSteeringV2 | SmartLayerSteering | None):
    """Hashable structural key for staged compilation template sharing across layers."""
    if steering is None:
        return None
    if isinstance(steering, SmartLayerSteering):
        return (
            "v2",
            _branch_structural_signature(steering.attention),
            _branch_structural_signature(steering.shared),
        )
    if isinstance(steering, LayerSteeringV2):
        return ("v2_linear", _branch_structural_signature(steering))
    return "v1"


def has_nonlinear_attention_steering(steering: LayerSteering | SmartLayerSteering | None) -> bool:
    """True when attention steering is nonlinear (gated or one-sided clamped) and must run post-all-reduce."""
    if not isinstance(steering, SmartLayerSteering):
        return False
    attn = steering.attention
    return attn is not None and (
        attn.gate_tau is not None
        or attn.gate_dir is not None
        or bool(attn.clamp_negative)
    )


def _persist_branch_with_tensor_strength(branch: LayerSteeringV2 | None, device: torch.device) -> LayerSteeringV2 | None:
    if branch is None:
        return None
    strength_val = (
        branch.strength
        if isinstance(branch.strength, torch.Tensor)
        else torch.full((1,), float(branch.strength), dtype=torch.float32)
    )
    return LayerSteeringV2(
        basis=branch.basis,
        strength=strength_val,
        read_basis=branch.read_basis,
        gate_dir=branch.gate_dir,
        gate_params=branch.gate_params,
        gate_tau=branch.gate_tau,
        gate_temp=branch.gate_temp,
        clamp_negative=branch.clamp_negative,
        attention_gain_delta=branch.attention_gain_delta,
    ).persist(device)


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering | SmartLayerSteering]
    sha256: bytes
    schema_version: str = "1"

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar | SteeringSidecarV2:
        resolved = Path(path).expanduser().resolve()
        if _uses_schema_v2(resolved):
            if _uses_smart_steering_v2(resolved):
                return cls._load_v2(resolved, device, hidden_size=hidden_size, layer_count=layer_count)
            sidecar = SteeringSidecarV2.load(
                resolved,
                device,
                hidden_size=hidden_size,
                layer_count=layer_count,
                label="DeepSeek V4.1",
            )
            return _normalize_v2_scalar_strengths(sidecar, device)

        def _validate_layer(layer: int, tensors: dict[str, torch.Tensor]) -> LayerSteering:
            prefix = f"layers.{layer}"
            alpha_tensor = tensors[f"{prefix}.alpha"]
            direction = tensors[f"{prefix}.direction"]
            gain = tensors[f"{prefix}.attn_row_gain"]
            if alpha_tensor.dtype != torch.float32 or alpha_tensor.shape != torch.Size([]):
                raise ValueError(f"{prefix}.alpha must be a scalar FP32 tensor")
            if direction.dtype != torch.bfloat16 or direction.shape != (hidden_size,):
                raise ValueError(f"{prefix}.direction must be BF16[{hidden_size}]")
            if gain.dtype != torch.bfloat16 or gain.shape != (hidden_size,):
                raise ValueError(f"{prefix}.attn_row_gain must be BF16[{hidden_size}]")
            alpha = float(alpha_tensor.item())
            direction_fp32 = direction.float()
            gain_fp32 = gain.float()
            norm = float(direction_fp32.norm().item())
            if (
                not math.isfinite(alpha)
                or alpha <= 0.0
                or not bool(torch.isfinite(direction_fp32).all())
                or not bool(torch.isfinite(gain_fp32).all())
                or abs(norm - 1.0) >= 1e-3
            ):
                raise ValueError(
                    f"{prefix} contains non-finite, non-positive-alpha, or non-unit-norm steering values"
                )
            # A tensor binding lets a compiled layer accept different strengths without a value guard.
            alpha_dev = persistent_copy(torch.full((1,), alpha, dtype=torch.float32, device=device))
            dir_dev = persistent_copy(direction_fp32.to(device=device, non_blocking=False).contiguous())
            gain_dev = persistent_copy((gain_fp32 - 1.0).to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(alpha_dev)
            record_numeric_tensor(dir_dev)
            record_numeric_tensor(gain_dev)
            return LayerSteering(
                alpha_tensor=alpha_dev,
                direction=dir_dev,
                attention_gain_delta=gain_dev,
            )

        layers, digest = load_sidecar_layers(
            resolved,
            _KEY_RE,
            ("alpha", "attn_row_gain", "direction"),
            _validate_layer,
            label="DeepSeek V4.1",
            layer_count=layer_count,
        )
        return cls(layers, digest, schema_version="1")

    @classmethod
    def _load_v2(
        cls,
        path: Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        metadata: dict[str, str] = {}
        effective = False

        def check_metadata(header: dict[str, str]) -> None:
            if header.get("read_site") == "pre_o_proj":
                raise ValueError("DeepSeek V4.1 pre_o_proj steering is not implemented")

        def parse(layer: int, tensors: dict[str, torch.Tensor]) -> SmartLayerSteering:
            nonlocal effective
            prefix = f"layers.{layer}."
            attn_branch = None
            if any(prefix + f in tensors for f in _V2_ATTN_FIELDS):
                attn_branch, active = validate_steering_branch(
                    tensors,
                    prefix,
                    hidden_size=hidden_size,
                    read_width=hidden_size,
                    metadata=metadata,
                    allow_gating=True,
                    allow_gain=True,
                )
                effective |= active
            shared_prefix = prefix + "shared_"
            shared_branch = None
            for forbidden in ("gate_dir", "gate_params", "gate_tau", "gate_temp", "clamp_negative", "attn_row_gain"):
                if shared_prefix + forbidden in tensors:
                    raise ValueError(
                        f"{shared_prefix}{forbidden} is invalid: shared-expert steering runs before "
                        "TP all-reduce and must be strictly linear"
                    )
            if any(shared_prefix + f in tensors for f in _V2_SHARED_FIELDS):
                shared_branch, active = validate_steering_branch(
                    tensors,
                    shared_prefix,
                    hidden_size=hidden_size,
                    read_width=hidden_size,
                    metadata=metadata,
                    allow_gating=False,
                    allow_gain=False,
                )
                effective |= active
            elif prefix + "mlp_strength" in tensors and attn_branch is not None:
                mlp_strength = tensors[prefix + "mlp_strength"]
                rank = int(attn_branch.basis.shape[0])
                if (
                    mlp_strength.dtype != torch.float32
                    or mlp_strength.shape not in ((), (rank,))
                    or not bool(torch.isfinite(mlp_strength).all())
                    or bool((mlp_strength < 0.0).any())
                    or bool((mlp_strength > 2.0).any())
                ):
                    raise ValueError(f"{prefix}mlp_strength must be finite FP32 scalar or [{rank}] in [0, 2]")
                mlp_vec = (
                    mlp_strength.float().reshape(1).expand(rank).clone()
                    if mlp_strength.ndim == 0
                    else mlp_strength.float().clone()
                )
                # Shared-expert steering executes on TP partials before mlp_reduce and must remain
                # strictly linear: mask out directions with active per-direction gating (tau > -50)
                # so gated directions run only on post-reduce attention while ungated directions
                # (e.g. tau == -100) apply linearly across both attention and shared expert.
                if attn_branch.gate_tau is not None:
                    gated_mask = attn_branch.gate_tau > -50.0
                    mlp_vec = torch.where(gated_mask, torch.zeros_like(mlp_vec), mlp_vec)
                if bool((mlp_vec > 0.0).any()):
                    shared_branch = LayerSteeringV2(
                        basis=attn_branch.basis,
                        strength=mlp_vec.contiguous(),
                        read_basis=attn_branch.read_basis,
                    )
                    effective = True
            return SmartLayerSteering(attention=attn_branch, shared=shared_branch)

        layers, digest = load_sidecar_layers(
            path,
            _V2_KEY_RE,
            (),
            parse,
            label="DeepSeek V4.1",
            layer_count=layer_count,
            optional_names=(
                *_V2_ATTN_FIELDS,
                *("shared_" + f for f in _V2_SHARED_FIELDS),
            ),
            metadata=metadata,
            validate_metadata=check_metadata,
        )
        if not effective:
            raise ValueError(
                "DeepSeek V4.1 schema-v2 steering sidecar requires at least one effective positive-strength component"
            )
        persisted = MappingProxyType({
            idx: SmartLayerSteering(
                attention=_persist_branch_with_tensor_strength(entry.attention, device),
                shared=_persist_branch_with_tensor_strength(entry.shared, device),
            )
            for idx, entry in layers.items()
        })
        return cls(persisted, digest, schema_version="2")


def steer_attention(
    output: torch.Tensor,
    steering: LayerSteering | LayerSteeringV2 | SmartLayerSteering,
    token_scale: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply scaled directional removal, optional gating/clamping, and row-gain rescaling to attention output."""
    if isinstance(steering, SmartLayerSteering):
        branch = steering.attention
        if branch is None:
            return output
        return project_subspace_steering(
            output,
            branch.basis,
            branch.strength,
            token_scale,
            gain_delta=branch.attention_gain_delta,
            read_input=output if branch.read_basis is not None else None,
            read_basis=branch.read_basis,
            gate_dir=branch.gate_dir,
            gate_params=branch.gate_params,
            gate_tau=branch.gate_tau,
            gate_temp=branch.gate_temp,
            clamp_negative=branch.clamp_negative,
            inplace=inplace,
        )
    if isinstance(steering, LayerSteeringV2):
        return project_subspace_steering(
            output,
            steering.basis,
            steering.strength,
            token_scale,
            read_input=output if steering.read_basis is not None else None,
            read_basis=steering.read_basis,
            inplace=inplace,
        )
    return project_subspace_steering(
        output,
        steering.direction,
        steering.alpha_tensor,
        token_scale,
        gain_delta=steering.attention_gain_delta,
        inplace=inplace,
    )


def steer_shared_expert(
    output: torch.Tensor,
    steering: LayerSteering | LayerSteeringV2 | SmartLayerSteering,
    token_scale: torch.Tensor,
    *,
    addend: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply linear scaled directional removal to one rank's shared-expert partial before all-reduce."""
    if isinstance(steering, SmartLayerSteering):
        branch = steering.shared
        if branch is None:
            if addend is None:
                return output
            return output.add_(addend) if inplace else output + addend
        return project_subspace_steering(
            output,
            branch.basis,
            branch.strength,
            token_scale,
            read_input=output if branch.read_basis is not None else None,
            read_basis=branch.read_basis,
            addend=addend,
            inplace=inplace,
        )
    if isinstance(steering, LayerSteeringV2):
        return project_subspace_steering(
            output,
            steering.basis,
            steering.strength,
            token_scale,
            read_input=output if steering.read_basis is not None else None,
            read_basis=steering.read_basis,
            addend=addend,
            inplace=inplace,
        )
    return project_subspace_steering(
        output,
        steering.direction,
        steering.alpha_tensor,
        token_scale,
        addend=addend,
        inplace=inplace,
    )


def steer_ffn(
    output: torch.Tensor,
    steering: LayerSteering | LayerSteeringV2 | SmartLayerSteering,
    token_scale: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply scaled directional or subspace removal to a combined routed-and-shared FFN output."""
    return steer_shared_expert(output, steering, token_scale, inplace=inplace)


def steer_shared_expert_(
    output: torch.Tensor,
    steering: LayerSteering | LayerSteeringV2 | SmartLayerSteering,
    token_scale: torch.Tensor,
    *,
    addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Steer a private shared-expert partial, optionally fusing the routed addend in place."""
    return steer_shared_expert(output, steering, token_scale, addend=addend, inplace=True)


class SteeringScaleViews(NamedTuple):
    """Attention shard gathers and gathered-FFN half views for one decoder pass.

    Metadata refills the token scales in place, so the gathers cannot outlive the pass.
    DMA uses two shard gathers and two half views. RoCE uses a single shard gather
    and passes the full token scales to the gathered FFN.
    """

    token_scale: torch.Tensor
    half: int
    half_a: torch.Tensor | None
    half_b: torch.Tensor | None
    rows_a: torch.Tensor | None
    scale_a: torch.Tensor | None
    rows_b: torch.Tensor | None
    scale_b: torch.Tensor | None
    rows: torch.Tensor | None
    scale: torch.Tensor | None


def steering_scale_views(
    token_scale: torch.Tensor | None,
    *,
    dma_rows: tuple[torch.Tensor | None, torch.Tensor | None] | None,
    roce_rows: torch.Tensor | None,
) -> SteeringScaleViews | None:
    """Gather each requested shard once, without copying the two DMA token halves."""
    if token_scale is None:
        return None
    half = token_scale.shape[0] // 2
    rows_a, rows_b = dma_rows if dma_rows is not None else (None, None)
    half_a, half_b = (token_scale[:half], token_scale[half:]) if dma_rows is not None else (None, None)
    return SteeringScaleViews(
        token_scale,
        half,
        half_a,
        half_b,
        rows_a,
        None if rows_a is None else torch.index_select(token_scale, 0, rows_a),
        rows_b,
        None if rows_b is None else torch.index_select(token_scale, 0, rows_b),
        roce_rows,
        None if roce_rows is None else torch.index_select(token_scale, 0, roce_rows),
    )


def _matches_rows(candidate: torch.Tensor | None, token_scale: torch.Tensor, rows: int) -> bool:
    return (
        candidate is not None
        and candidate.dtype == token_scale.dtype
        and candidate.device == token_scale.device
        and candidate.shape == (rows, *token_scale.shape[1:])
    )


def shard_steering_scale(
    views: SteeringScaleViews | None,
    token_scale: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Reuse a gather only for the same source and row tensor, without reading device values."""
    if views is not None and views.token_scale is token_scale:
        if rows is views.rows_a:
            scale = views.scale_a
        elif rows is views.rows_b:
            scale = views.scale_b
        elif rows is views.rows:
            scale = views.scale
        else:
            scale = None
        if _matches_rows(scale, token_scale, rows.shape[0]):
            return scale
    return torch.index_select(token_scale, 0, rows)


def half_steering_scales(
    views: SteeringScaleViews | None,
    token_scale: torch.Tensor,
    half: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse the DMA half views when the source and split point match the gathered FFN."""
    if (
        views is not None
        and views.token_scale is token_scale
        and views.half == half
        and _matches_rows(views.half_a, token_scale, half)
        and _matches_rows(views.half_b, token_scale, token_scale.shape[0] - half)
    ):
        return views.half_a, views.half_b
    return token_scale[:half], token_scale[half:]
