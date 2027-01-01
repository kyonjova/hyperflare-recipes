# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""On-demand pre-LM-head precision guardrails (atlas_stir_scale + atlas_stir_tool).

Strictly post-KV: intervenes only on collapsed, RMS-normalized hidden states
immediately before the LM head projection. When idle (scale <= 0.0 or tool == 0),
exits on the first scalar load with zero memory writes (0-ULP bit-identical).
When active, preserves L2 norm so vocabulary logit temperature does not drift.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors.torch import load as load_safetensors
import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.steering import (
    TEXT_FORWARD_GRAPH_KINDS,
    check_projection_storage,
)

ATLAS_STIR_SCALE_PARAM = "atlas_stir_scale"
ATLAS_STIR_TOOL_PARAM = "atlas_stir_tool"
ATLAS_STIR_SCALE_BUF = "atlas_stir_scales"
ATLAS_STIR_TOOL_BUF = "atlas_stir_tools"
MAX_GUARDRAIL_TOOLS = 16

_SUPPORTED_FORMATS = ("flare-runtime-guardrails-v1",)
_REQUIRED_KEYS = frozenset(("tools.direction", "tools.alpha"))
_OPTIONAL_KEYS = frozenset((
    "tools.suppress_dir",
    "tools.suppress_alpha",
    "tools.gate_dir",
    "tools.gate_tau",
))


def _core_parameter_supports_cache_invariant() -> bool:
    return "cache_invariant" in inspect.signature(c.core_parameter).parameters


def bind_guardrail_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    enabled: bool,
    max_tool: int = 3,
    max_scale: float = 2.0,
    cache_invariant: bool = True,
) -> tuple[dict, ...]:
    """Attach atlas_stir_scale and atlas_stir_tool core parameters to text-forward graphs."""
    if not enabled:
        return ()
    if type(max_tool) is not int or not 1 <= max_tool <= MAX_GUARDRAIL_TOOLS:
        raise ValueError(f"guardrail max_tool must be an int in [1, {MAX_GUARDRAIL_TOOLS}]")
    if not math.isfinite(max_scale) or max_scale <= 0.0:
        raise ValueError("guardrail max_scale must be a positive finite float")

    scale_binding = c.binding(
        ATLAS_STIR_SCALE_BUF,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=ATLAS_STIR_SCALE_PARAM,
    )
    tool_binding = c.binding(
        ATLAS_STIR_TOOL_BUF,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=ATLAS_STIR_TOOL_PARAM,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[ATLAS_STIR_SCALE_BUF] = scale_binding
            kind_inputs[ATLAS_STIR_TOOL_BUF] = tool_binding

    if cache_invariant and not _core_parameter_supports_cache_invariant():
        raise RuntimeError(
            "guardrail contract requested cache_invariant=True, but ignition.preparation.contract.core_parameter "
            "does not support cache_invariant (refusing silent 0% KV prefix-cache regression)"
        )
    extra = {"cache_invariant": bool(cache_invariant)} if _core_parameter_supports_cache_invariant() else {}
    return (
        c.core_parameter(ATLAS_STIR_SCALE_PARAM, 0.0, minimum=0.0, maximum=float(max_scale), **extra),
        c.core_parameter(ATLAS_STIR_TOOL_PARAM, 0.0, minimum=0.0, maximum=float(max_tool), **extra),
    )


def _validate_unit_rows(tensor: torch.Tensor, expected_shape: tuple[int, int], name: str) -> torch.Tensor:
    if tensor.shape != expected_shape or tensor.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"{name} must be FP32 or BF16 with shape {expected_shape}")
    fp32 = tensor.float()
    if not bool(torch.isfinite(fp32).all()):
        raise ValueError(f"{name} must be finite")
    norms = fp32.norm(dim=1)
    nonzero = (fp32 != 0).any(dim=1)
    if bool((nonzero & ((norms - 1.0).abs() >= 2e-3)).any()):
        raise ValueError(f"{name} rows must be zero or unit-norm")
    return fp32.contiguous()


def _validate_nonneg_vector(tensor: torch.Tensor, length: int, name: str) -> torch.Tensor:
    if tensor.shape != (length,) or tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be FP32[{length}]")
    if not bool(torch.isfinite(tensor).all()) or bool((tensor < 0.0).any()):
        raise ValueError(f"{name} must be finite and nonnegative")
    return tensor.contiguous()


@weight_container(("directions", "alphas", "suppress_dirs", "suppress_alphas", "gate_dirs", "gate_taus"))
@dataclass(frozen=True)
class GuardrailSidecar:
    """Replicated pre-LM-head guardrail table for tools 1..num_tools."""

    directions: torch.Tensor
    alphas: torch.Tensor
    suppress_dirs: torch.Tensor | None
    suppress_alphas: torch.Tensor | None
    gate_dirs: torch.Tensor | None
    gate_taus: torch.Tensor | None
    sha256: bytes
    num_tools: int
    norm_preserve: bool = True

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
    ) -> GuardrailSidecar:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"guardrail sidecar is not a file: {resolved}")
        raw_bytes = resolved.read_bytes()
        digest = hashlib.sha256(raw_bytes).digest()
        header_size = int.from_bytes(raw_bytes[:8], "little")
        raw_meta = json.loads(raw_bytes[8 : 8 + header_size]).get("__metadata__") or {}
        fmt = raw_meta.get("format")
        if fmt is not None and fmt not in _SUPPORTED_FORMATS:
            raise ValueError(f"unsupported guardrail sidecar format: {fmt!r}")
        version = raw_meta.get("schema_version")
        if version is not None and version != "1":
            raise ValueError(f"unsupported guardrail sidecar schema_version: {version!r}")
        hook_site = raw_meta.get("hook_site")
        if hook_site is not None and hook_site != "pre_lm_head":
            raise ValueError(f"unsupported guardrail sidecar hook_site: {hook_site!r}")
        norm_preserve = raw_meta.get("norm_preserve", "true").lower() not in ("false", "0", "no")

        tensors = load_safetensors(raw_bytes)
        keys = set(tensors.keys())
        missing = sorted(_REQUIRED_KEYS - keys)
        if missing:
            raise ValueError(f"guardrail sidecar is missing required tensors: {missing}")
        unexpected = sorted(keys - (_REQUIRED_KEYS | _OPTIONAL_KEYS))
        if unexpected:
            raise ValueError(f"unexpected guardrail sidecar tensor keys: {unexpected}")

        raw_dirs = tensors["tools.direction"]
        if raw_dirs.ndim != 2 or not 1 <= raw_dirs.shape[0] <= MAX_GUARDRAIL_TOOLS:
            raise ValueError(
                f"tools.direction must have shape [T, {hidden_size}] with 1 <= T <= {MAX_GUARDRAIL_TOOLS}"
            )
        num_tools = int(raw_dirs.shape[0])
        dirs_cpu = _validate_unit_rows(raw_dirs, (num_tools, hidden_size), "tools.direction")
        alphas_cpu = _validate_nonneg_vector(tensors["tools.alpha"], num_tools, "tools.alpha")

        has_sup_dir = "tools.suppress_dir" in tensors
        has_sup_alpha = "tools.suppress_alpha" in tensors
        if has_sup_dir != has_sup_alpha:
            raise ValueError("tools.suppress_dir and tools.suppress_alpha must be supplied together")
        sup_dirs_cpu = (
            _validate_unit_rows(tensors["tools.suppress_dir"], (num_tools, hidden_size), "tools.suppress_dir")
            if has_sup_dir
            else None
        )
        sup_alphas_cpu = (
            _validate_nonneg_vector(tensors["tools.suppress_alpha"], num_tools, "tools.suppress_alpha")
            if has_sup_alpha
            else None
        )

        has_gate_dir = "tools.gate_dir" in tensors
        has_gate_tau = "tools.gate_tau" in tensors
        if has_gate_dir != has_gate_tau:
            raise ValueError("tools.gate_dir and tools.gate_tau must be supplied together")
        gate_dirs_cpu = (
            _validate_unit_rows(tensors["tools.gate_dir"], (num_tools, hidden_size), "tools.gate_dir")
            if has_gate_dir
            else None
        )
        gate_taus_cpu = None
        if has_gate_tau:
            tau = tensors["tools.gate_tau"]
            if tau.shape != (num_tools,) or tau.dtype != torch.float32:
                raise ValueError(f"tools.gate_tau must be FP32[{num_tools}]")
            if bool(torch.isnan(tau).any()) or bool(torch.isposinf(tau).any()):
                raise ValueError("tools.gate_tau must not contain NaN or +inf")
            gate_taus_cpu = tau.contiguous()

        active_add = bool(((dirs_cpu != 0).any(dim=1) & (alphas_cpu > 0)).any())
        active_sup = (
            bool(((sup_dirs_cpu != 0).any(dim=1) & (sup_alphas_cpu > 0)).any())
            if sup_dirs_cpu is not None and sup_alphas_cpu is not None
            else False
        )
        if not (active_add or active_sup):
            raise ValueError("guardrail sidecar requires at least one effective tool direction")

        def persist(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            dev_t = persistent_copy(t.to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(dev_t)
            return dev_t

        return cls(
            directions=persist(dirs_cpu),
            alphas=persist(alphas_cpu),
            suppress_dirs=persist(sup_dirs_cpu),
            suppress_alphas=persist(sup_alphas_cpu),
            gate_dirs=persist(gate_dirs_cpu),
            gate_taus=persist(gate_taus_cpu),
            sha256=digest,
            num_tools=num_tools,
            norm_preserve=norm_preserve,
        )

    def structural_signature(self) -> tuple:
        return (
            self.num_tools,
            self.suppress_dirs is not None,
            self.gate_dirs is not None,
            self.norm_preserve,
        )


@triton.jit
def _apply_guardrail_early_exit_kernel(
    HiddenPtr,
    OutPtr,
    DirPtr,
    AlphaPtr,
    SuppressPtr,
    SuppressAlphaPtr,
    GateDirPtr,
    GateTauPtr,
    ScalePtr,
    ToolPtr,
    hidden_row_stride,
    out_row_stride,
    dir_row_stride,
    suppress_row_stride,
    gate_row_stride,
    scale_stride,
    tool_stride,
    HIDDEN: tl.constexpr,
    NUM_TOOLS: tl.constexpr,
    HAS_SUPPRESS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    NORM_PRESERVE: tl.constexpr,
    INPLACE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    scale = tl.load(ScalePtr + row * scale_stride).to(tl.float32)
    tool_f = tl.load(ToolPtr + row * tool_stride).to(tl.float32)
    tool_idx = tl.cast(tl.floor(tool_f + 0.5), tl.int32)

    h_base = HiddenPtr + row * hidden_row_stride
    o_base = h_base if INPLACE else (OutPtr + row * out_row_stride)

    # FAST EARLY EXIT: zero writes in-place (or bit-exact copy out-of-place) -> 0-ULP!
    # Use `not (scale > 0.0)` so NaN scales also early-exit cleanly (matching torch path).
    if not (scale > 0.0) or tool_idx <= 0 or tool_idx > NUM_TOOLS:
        if not INPLACE:
            bits: tl.constexpr = tl.uint32 if OutPtr.dtype.element_ty == tl.float32 else tl.uint16
            src = h_base.to(tl.pointer_type(bits))
            dst = o_base.to(tl.pointer_type(bits))
            for start in range(0, HIDDEN, BLOCK_D):
                cols = start + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                tl.store(dst + cols, tl.load(src + cols, mask, other=0), mask)
        return

    t = (tool_idx - 1).to(tl.int64)
    alpha = scale * tl.load(AlphaPtr + t).to(tl.float32)
    sup_alpha = scale * tl.load(SuppressAlphaPtr + t).to(tl.float32) if HAS_SUPPRESS else 0.0
    if alpha == 0.0 and sup_alpha == 0.0:
        if not INPLACE:
            bits0: tl.constexpr = tl.uint32 if OutPtr.dtype.element_ty == tl.float32 else tl.uint16
            src0 = h_base.to(tl.pointer_type(bits0))
            dst0 = o_base.to(tl.pointer_type(bits0))
            for start in range(0, HIDDEN, BLOCK_D):
                cols = start + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                tl.store(dst0 + cols, tl.load(src0 + cols, mask, other=0), mask)
        return

    d_base = DirPtr + t * dir_row_stride
    s_base = SuppressPtr + t * suppress_row_stride
    g_base = GateDirPtr + t * gate_row_stride

    # Pass 1: original L2 norm, optional one-sided suppression dot, optional gate dot.
    norm_sq_orig = tl.full((), 0.0, tl.float32)
    sup_dot = tl.full((), 0.0, tl.float32)
    gate_dot = tl.full((), 0.0, tl.float32)
    for start in range(0, HIDDEN, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        x = tl.load(h_base + cols, mask, other=0.0).to(tl.float32)
        if NORM_PRESERVE:
            norm_sq_orig += tl.sum(x * x, 0)
        if HAS_SUPPRESS:
            u = tl.load(s_base + cols, mask, other=0.0).to(tl.float32)
            sup_dot += tl.sum(x * u, 0)
        if HAS_GATE:
            g = tl.load(g_base + cols, mask, other=0.0).to(tl.float32)
            gate_dot += tl.sum(x * g, 0)

    if HAS_GATE:
        tau = tl.load(GateTauPtr + t).to(tl.float32)
        if gate_dot < tau:
            if not INPLACE:
                bits_g: tl.constexpr = tl.uint32 if OutPtr.dtype.element_ty == tl.float32 else tl.uint16
                src_g = h_base.to(tl.pointer_type(bits_g))
                dst_g = o_base.to(tl.pointer_type(bits_g))
                for start in range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    tl.store(dst_g + cols, tl.load(src_g + cols, mask, other=0), mask)
            return

    sup_coeff = sup_alpha * tl.maximum(sup_dot, 0.0) if HAS_SUPPRESS else 0.0

    # Pass 2: compute post-edit norm to preserve RMSNorm scale.
    inv_renorm = tl.full((), 1.0, tl.float32)
    if NORM_PRESERVE:
        norm_sq_new = tl.full((), 0.0, tl.float32)
        for start in range(0, HIDDEN, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            x = tl.load(h_base + cols, mask, other=0.0).to(tl.float32)
            v = tl.load(d_base + cols, mask, other=0.0).to(tl.float32)
            y = x + alpha * v
            if HAS_SUPPRESS:
                u = tl.load(s_base + cols, mask, other=0.0).to(tl.float32)
                y -= sup_coeff * u
            norm_sq_new += tl.sum(y * y, 0)
        inv_renorm = tl.sqrt(norm_sq_orig / tl.maximum(norm_sq_new, 1e-12))

    # Pass 3: write back in original dtype.
    for start in range(0, HIDDEN, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        x = tl.load(h_base + cols, mask, other=0.0).to(tl.float32)
        v = tl.load(d_base + cols, mask, other=0.0).to(tl.float32)
        y = x + alpha * v
        if HAS_SUPPRESS:
            u = tl.load(s_base + cols, mask, other=0.0).to(tl.float32)
            y -= sup_coeff * u
        y *= inv_renorm
        tl.store(o_base + cols, y.to(OutPtr.dtype.element_ty), mask)


def _apply_guardrail_torch(
    hidden: torch.Tensor,
    sidecar: GuardrailSidecar,
    row_scale: torch.Tensor,
    row_tool: torch.Tensor,
    *,
    inplace: bool,
) -> torch.Tensor:
    scale_1d = row_scale.reshape(-1).float()
    tool_idx = torch.floor(row_tool.reshape(-1).float() + 0.5).to(torch.int64)
    active = (scale_1d > 0.0) & (tool_idx >= 1) & (tool_idx <= sidecar.num_tools)
    safe_t = (tool_idx - 1).clamp(0, sidecar.num_tools - 1)

    alpha = scale_1d * sidecar.alphas.index_select(0, safe_t)
    sup_alpha = (
        scale_1d * sidecar.suppress_alphas.index_select(0, safe_t)
        if sidecar.suppress_alphas is not None
        else torch.zeros_like(alpha)
    )
    active = active & ((alpha != 0.0) | (sup_alpha != 0.0))

    x = hidden.float()
    if sidecar.gate_dirs is not None and sidecar.gate_taus is not None:
        g_dirs = sidecar.gate_dirs.index_select(0, safe_t)
        g_taus = sidecar.gate_taus.index_select(0, safe_t)
        g_dot = (x * g_dirs).sum(dim=1)
        active = active & (g_dot >= g_taus)

    v = sidecar.directions.index_select(0, safe_t)
    y = x + alpha.unsqueeze(1) * v
    if sidecar.suppress_dirs is not None and sidecar.suppress_alphas is not None:
        u = sidecar.suppress_dirs.index_select(0, safe_t)
        sup_dot = (x * u).sum(dim=1).clamp_min(0.0)
        y = y - (sup_alpha * sup_dot).unsqueeze(1) * u

    if sidecar.norm_preserve:
        norm_sq_orig = (x * x).sum(dim=1, keepdim=True)
        norm_sq_new = (y * y).sum(dim=1, keepdim=True).clamp_min(1e-12)
        y = y * torch.sqrt(norm_sq_orig / norm_sq_new)

    steered = y.to(hidden.dtype)
    return torch.where(active.unsqueeze(1), steered, hidden, out=hidden if inplace else None)


def apply_guardrail_early_exit(
    hidden: torch.Tensor,
    sidecar: GuardrailSidecar,
    row_scale: torch.Tensor,
    row_tool: torch.Tensor,
    *,
    inplace: bool = True,
) -> torch.Tensor:
    """Apply on-demand pre-LM-head guardrail steering with 0-ULP early exit when idle."""
    if hidden.ndim != 2 or hidden.shape[1] != sidecar.directions.shape[1]:
        raise ValueError(f"expected hidden [M, {sidecar.directions.shape[1]}], got {tuple(hidden.shape)}")
    rows, width = hidden.shape
    if row_scale.numel() != rows or row_scale.dtype != torch.float32:
        raise ValueError(f"row_scale must have {rows} FP32 elements")
    if row_tool.numel() != rows or row_tool.dtype != torch.float32:
        raise ValueError(f"row_tool must have {rows} FP32 elements")
    if (
        sidecar.directions.device != hidden.device
        or row_scale.device != hidden.device
        or row_tool.device != hidden.device
    ):
        raise ValueError("guardrail operands must reside on the same device as hidden")
    if rows == 0 or width == 0:
        return hidden if inplace else hidden.clone()

    scale_1d = row_scale.reshape(rows)
    tool_1d = row_tool.reshape(rows)
    if inplace:
        protected = [sidecar.directions, sidecar.alphas, scale_1d, tool_1d]
        if sidecar.suppress_dirs is not None:
            protected.extend((sidecar.suppress_dirs, sidecar.suppress_alphas))
        if sidecar.gate_dirs is not None:
            protected.extend((sidecar.gate_dirs, sidecar.gate_taus))
        check_projection_storage(
            hidden, tuple(protected), "in-place guardrail hidden must not overlap guardrail operands"
        )

    if (
        hidden.device.type == "cuda"
        and hidden.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and hidden.stride(1) == 1
        and sidecar.directions.dtype == torch.float32
        and sidecar.directions.stride(1) == 1
    ):
        out = hidden if inplace else torch.empty_like(hidden, memory_format=torch.contiguous_format)
        block_d = min(1024, triton.next_power_of_2(width))
        num_warps = 8 if block_d >= 1024 else 4
        has_sup = sidecar.suppress_dirs is not None and sidecar.suppress_alphas is not None
        has_gate = sidecar.gate_dirs is not None and sidecar.gate_taus is not None
        sup_ptr = sidecar.suppress_dirs if has_sup else sidecar.directions
        sup_a_ptr = sidecar.suppress_alphas if has_sup else sidecar.alphas
        gate_ptr = sidecar.gate_dirs if has_gate else sidecar.directions
        gate_t_ptr = sidecar.gate_taus if has_gate else sidecar.alphas
        torch.library.wrap_triton(_apply_guardrail_early_exit_kernel)[(rows,)](
            hidden,
            out,
            sidecar.directions,
            sidecar.alphas,
            sup_ptr,
            sup_a_ptr,
            gate_ptr,
            gate_t_ptr,
            scale_1d,
            tool_1d,
            hidden.stride(0),
            out.stride(0),
            sidecar.directions.stride(0),
            sup_ptr.stride(0),
            gate_ptr.stride(0),
            scale_1d.stride(0),
            tool_1d.stride(0),
            HIDDEN=width,
            NUM_TOOLS=sidecar.num_tools,
            HAS_SUPPRESS=has_sup,
            HAS_GATE=has_gate,
            NORM_PRESERVE=sidecar.norm_preserve,
            INPLACE=inplace,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return out
    return _apply_guardrail_torch(hidden, sidecar, scale_1d, tool_1d, inplace=inplace)


def apply_guardrails_to_hidden(
    hidden: torch.Tensor,
    guardrails: GuardrailSidecar | None,
    metadata,
    *,
    samples: torch.Tensor | None = None,
    compact_head: bool = False,
    has_scoring: bool = False,
    inplace: bool = True,
) -> torch.Tensor:
    """Slice metadata's per-token guardrail controls to match ``hidden`` rows and apply in place."""
    if guardrails is None:
        return hidden
    token_scale = getattr(metadata, "atlas_stir_scale", None)
    token_tool = getattr(metadata, "atlas_stir_tool", None)
    if token_scale is None or token_tool is None:
        raise ValueError("guardrail sidecar requires per-token atlas_stir_scale and atlas_stir_tool metadata")
    if (not compact_head or has_scoring) and samples is not None:
        row_scale = token_scale.index_select(0, samples)
        row_tool = token_tool.index_select(0, samples)
    else:
        row_scale = token_scale
        row_tool = token_tool
    return apply_guardrail_early_exit(hidden, guardrails, row_scale, row_tool, inplace=inplace)
