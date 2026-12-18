# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared ungated clamped squared-ReLU MLPs for Mistral 5 dense FFNs and shared experts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.triton import launch_triton, prepare_triton

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    clamp_scale,
    inv_clamp_scale,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2(
    x: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``relu(scale * tanh(x.float() / scale)).square().to(x.dtype)``.

    Matches Mistral's Triton ``ClampedReLU2FeedForward`` kernel rounding point
    (FP32 tanh, ReLU, and square with a single downcast to ``x.dtype``).
    """
    if not x.is_contiguous():
        raise ValueError("clamped_relu2 requires a contiguous input tensor")
    if clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be positive, got {clamp_scale!r}")
    if out is None:
        out = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
            raise ValueError("clamped_relu2 output must match input shape, dtype, device, and contiguity")
    num_elements = x.numel()
    if num_elements == 0:
        return out
    if not x.is_cuda:
        clamped = float(clamp_scale) * torch.tanh(x.float() * (1.0 / float(clamp_scale)))
        out.copy_(torch.relu(clamped).square().to(x.dtype))
        return out
    block_size = 1024
    grid = (triton.cdiv(num_elements, block_size), 1, 1)
    args = (x, out, num_elements, float(clamp_scale), 1.0 / float(clamp_scale))
    options = dict(BLOCK_SIZE=block_size, num_warps=4)
    if torch.compiler.is_compiling():
        launch_triton(_clamped_relu2_kernel, None, args, grid, **options)
    else:
        _clamped_relu2_kernel[grid](*args, **options)
    return out


@weight_container(("w1", "w2"))
@dataclass(frozen=True)
class UngatedMLPWeights:
    """Rank-local weights for one Mistral 5 dense FFN or shared expert."""

    w1: Weight | torch.Tensor
    w2: Weight | torch.Tensor


@dataclass(frozen=True)
class UngatedMLPScratch:
    """Caller-owned BF16 scratch buffers for one ``PreparedUngatedMLP`` call."""

    projected: torch.Tensor
    intermediate: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        intermediate: int,
        device: torch.device | str,
        *,
        buffers=None,
    ) -> UngatedMLPScratch:
        if any(type(value) is not int or value <= 0 for value in (tokens, hidden, intermediate)):
            raise ValueError("UngatedMLPScratch dimensions must be positive integers")

        def make(width: int) -> torch.Tensor:
            if buffers is None:
                return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
            return buffers.zeros((tokens, width), torch.bfloat16)

        return cls(make(intermediate), make(intermediate), make(hidden))

    def rows(self, tokens: int) -> UngatedMLPScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("UngatedMLPScratch rows exceed allocated capacity")
        return UngatedMLPScratch(self.projected[:tokens], self.intermediate[:tokens], self.output[:tokens])


class PreparedUngatedMLP:
    """Prepared non-gated clamped squared-ReLU MLP for dense FFNs and shared experts.

    Supports MXFP8 (``MXFP8LinearWeight``) and BF16 weights, optional pre-encoded
    MXFP8 activations on ``w1`` (which require ``workspace`` to be a
    ``ScratchArena``, matching ``QuantizedProjection``), and rank-local
    intermediate partitioning for TP1/TP2/TP4 (returning rank-local partial sums
    before the caller's collective all-reduce).
    """

    def __init__(
        self,
        source: torch.Tensor,
        w1_weight: Weight | torch.Tensor,
        w2_weight: Weight | torch.Tensor,
        projected: torch.Tensor,
        intermediate: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        clamp_scale: float = 16.0,
        activation_mode: str = "auto",
        encoded=None,
    ) -> None:
        if clamp_scale <= 0.0:
            raise ValueError(f"clamp_scale must be positive, got {clamp_scale!r}")
        if (
            source.ndim != 2
            or projected.ndim != 2
            or projected.shape != intermediate.shape
            or projected.shape[0] != source.shape[0]
            or output.shape != source.shape
            or any(
                t.dtype != torch.bfloat16 or t.device != source.device or not t.is_contiguous()
                for t in (source, projected, intermediate, output)
            )
        ):
            raise ValueError("PreparedUngatedMLP buffers require matching contiguous BF16 rows")

        self.clamp_scale = float(clamp_scale)
        self.inv_clamp_scale = 1.0 / self.clamp_scale
        self.projected = projected
        self.intermediate = intermediate
        self.output = output
        self._functional_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        def make_projection(x, weight, y, suffix, *, preencoded=None):
            if isinstance(weight, torch.Tensor):
                if preencoded is not None:
                    raise ValueError(f"{name}{suffix}: unquantized projection does not accept pre-encoded MXFP8 input")
                return UnquantizedProjection(x, weight, y, session=session, name=name + suffix)
            return QuantizedProjection(
                x,
                weight,
                y,
                session=session,
                name=name + suffix,
                workspace=workspace,
                activation_mode=activation_mode,
                encoded=preencoded,
            )

        self.w1 = make_projection(source, w1_weight, projected, ".w1", preencoded=encoded)
        self.w2 = make_projection(intermediate, w2_weight, output, ".w2")

        num_elements = projected.numel()
        self._act_block = 1024
        self._act_grid = (triton.cdiv(num_elements, self._act_block), 1, 1) if num_elements > 0 else (0, 1, 1)
        self._act_options = dict(BLOCK_SIZE=self._act_block, num_warps=4)
        self._act_compiled = (
            prepare_triton(
                _clamped_relu2_kernel,
                (projected, intermediate, num_elements, self.clamp_scale, self.inv_clamp_scale),
                self._act_grid,
                **self._act_options,
            ).compiled
            if num_elements > 0 and source.is_cuda
            else None
        )

    def functional(self, *, session: PreparationSession) -> PreparedUngatedMLP:
        """Move intermediate and projection storage to invocation-local allocations."""
        if self._functional_layout is None:
            self._functional_layout = (
                tuple(self.intermediate.shape),
                self.intermediate.stride(),
                self.intermediate.dtype,
            )
            self.w1.functional(session=session)
            self.w2.functional(session=session)
            self.projected = self.intermediate = self.output = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        encoded_bases=None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w1_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases, "prequantized": True}
        proj = self.w1(source, **w1_kwargs)
        if self._functional_layout is not None:
            shape, stride, dtype = self._functional_layout
            inter = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        else:
            inter = self.intermediate
        num_elements = proj.numel()
        if num_elements > 0:
            if source.is_cuda and self._act_compiled is not None:
                args = (proj, inter, num_elements, self.clamp_scale, self.inv_clamp_scale)
                launch_triton(_clamped_relu2_kernel, self._act_compiled, args, self._act_grid, **self._act_options)
            else:
                clamped_relu2(proj, self.clamp_scale, out=inter)
        return self.w2(inter) if output is None else self.w2(inter, output=output)
