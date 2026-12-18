# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-only Tekken oracle and speculative verification coordinator for Mistral 5 tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import regex as re
import torch
import triton
import triton.language as tl
from b12x.preparation import Plan, PreparationSession, PreparedCall
from b12x.sequence import gdp_decode

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.gdp import _gdp_benchmark_call
from hyperflare_recipes.recipes.mistral5.speculative_state import (
    ConvSpeculativeState,
    GDP_KEY_HEAD_DIM,
    GDP_NUM_HOUSEHOLDER,
    GDP_VALUE_HEAD_DIM,
    MAX_VERIFY_WIDTH,
    MTP_DEPTH,
)
from hyperflare_recipes.recipes.mistral5.tokenizer import (
    _load_tekken_payload,
    _parse_tekken_tables,
)
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare, register_finalizer


class TekkenOracle:
    """Direct Python Tekken BPE encoder/decoder built from ``tekken.json``."""

    def __init__(self, snapshot: str | Path) -> None:
        data = _load_tekken_payload(snapshot)
        pattern, vocab_size, num_special, special_tokens, bpe_ranks = _parse_tekken_tables(data)
        self.vocab_size = vocab_size
        self.num_special = num_special
        self.pattern = re.compile(pattern)
        self.bpe_ranks = bpe_ranks
        self.special_to_id: dict[str, int] = {entry["token_str"]: int(entry["rank"]) for entry in special_tokens}
        self.id_to_special: dict[int, str] = {int(entry["rank"]): entry["token_str"] for entry in special_tokens}
        self.id_is_control: dict[int, bool] = {
            int(entry["rank"]): bool(entry.get("is_control", True)) for entry in special_tokens
        }
        self.id_to_bytes: dict[int, bytes] = {rank + num_special: raw for raw, rank in bpe_ranks.items()}
        # Longest-first alternation matches Tekken's special-token splitting semantics.
        ordered_specials = sorted(self.special_to_id.keys(), key=len, reverse=True)
        self._special_regex = re.compile("|".join(re.escape(tok) for tok in ordered_specials))

    def _bpe_encode_bytes(self, piece: bytes) -> list[int]:
        if piece in self.bpe_ranks:
            return [self.bpe_ranks[piece] + self.num_special]
        parts = [bytes([b]) for b in piece]
        while len(parts) >= 2:
            best_rank: int | None = None
            best_idx = -1
            for i in range(len(parts) - 1):
                merged = parts[i] + parts[i + 1]
                rank = self.bpe_ranks.get(merged)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_rank is None:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        return [self.bpe_ranks[p] + self.num_special for p in parts]

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        pos = 0
        if allow_special:
            for match in self._special_regex.finditer(text):
                if match.start() > pos:
                    for piece in self.pattern.findall(text[pos : match.start()]):
                        ids.extend(self._bpe_encode_bytes(piece.encode("utf-8")))
                ids.append(self.special_to_id[match.group(0)])
                pos = match.end()
        if pos < len(text):
            for piece in self.pattern.findall(text[pos:]):
                ids.extend(self._bpe_encode_bytes(piece.encode("utf-8")))
        return ids

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        byte_buf = bytearray()

        def flush() -> None:
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for token_id in token_ids:
            if token_id < self.num_special:
                flush()
                if not skip_special_tokens or not self.id_is_control[token_id]:
                    out.append(self.id_to_special[token_id])
            else:
                byte_buf.extend(self.id_to_bytes[token_id])
        flush()
        return "".join(out)


@triton.jit
def _commit_last_hidden_kernel(
    target_hidden_ptr,
    query_start_loc_ptr,
    final_slots_ptr,
    accepted_lens_ptr,
    num_seqs_ptr,
    last_hidden_ptr,
    previous_accepted_ptr,
    target_stride,
    last_stride,
    MAX_SEQS: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    DIM: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Copy each request's accepted-last target post-norm hidden into last_hidden[slot]."""
    row = tl.program_id(0).to(tl.int64)
    if row >= MAX_SEQS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    slot = tl.load(final_slots_ptr + row).to(tl.int64)
    if (slot < 0) | (HAS_NULL_SLOT & (slot == NULL_SLOT)):
        return
    accepted = tl.load(accepted_lens_ptr + row).to(tl.int32)
    tl.store(previous_accepted_ptr + slot, accepted)
    if accepted <= 0:
        return
    offset = tl.load(query_start_loc_ptr + row).to(tl.int64) + accepted - 1
    if (offset < 0) | (offset >= MAX_TOKENS):
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM
    h = tl.load(target_hidden_ptr + offset * target_stride + cols, mask=mask, other=0.0)
    tl.store(last_hidden_ptr + slot * last_stride + cols, h, mask=mask)


@dataclass(frozen=True)
class GDPSpeculativeRecords:
    """Stacked FP32 GDP recovery caches across all 32 Gated DeltaProduct layers."""

    delta_cache: torch.Tensor
    k_cache: torch.Tensor
    decay_cache: torch.Tensor

    @classmethod
    def allocate(
        cls,
        num_layers: int,
        max_seqs: int,
        local_heads: int,
        device: torch.device | str,
        *,
        max_width: int = MAX_VERIFY_WIDTH,
        num_householder: int = GDP_NUM_HOUSEHOLDER,
    ) -> GDPSpeculativeRecords:
        if any(
            type(v) is not int or v <= 0
            for v in (num_layers, max_seqs, local_heads, max_width, num_householder)
        ):
            raise ValueError("GDPSpeculativeRecords dimensions must be positive integers")
        dev = torch.device(device)
        delta_cache = torch.zeros(
            (num_layers, max_seqs, local_heads, max_width, num_householder, GDP_VALUE_HEAD_DIM),
            dtype=torch.float32,
            device=dev,
        )
        k_cache = torch.zeros(
            (num_layers, max_seqs, local_heads, max_width, num_householder, GDP_KEY_HEAD_DIM),
            dtype=torch.float32,
            device=dev,
        )
        decay_cache = torch.zeros(
            (num_layers, max_seqs, local_heads, max_width),
            dtype=torch.float32,
            device=dev,
        )
        return cls(delta_cache=delta_cache, k_cache=k_cache, decay_cache=decay_cache)

    @property
    def num_layers(self) -> int:
        return int(self.delta_cache.shape[0])

    @property
    def max_seqs(self) -> int:
        return int(self.delta_cache.shape[1])

    @property
    def local_heads(self) -> int:
        return int(self.delta_cache.shape[2])

    @property
    def max_width(self) -> int:
        return int(self.delta_cache.shape[3])

    @property
    def nbytes(self) -> int:
        return self.delta_cache.nbytes + self.k_cache.nbytes + self.decay_cache.nbytes

    def layer(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(delta_cache[i], k_cache[i], decay_cache[i])`` for one GDP layer."""
        return (self.delta_cache[layer_idx], self.k_cache[layer_idx], self.decay_cache[layer_idx])

    def zero_(self) -> None:
        """Clear all recorded GDP speculative corrections."""
        self.delta_cache.zero_()
        self.k_cache.zero_()
        self.decay_cache.zero_()


class Mistral5SpeculativeState:
    """Test harness coordinator for 32-layer GDP verification and short-conv rollback."""

    def __init__(
        self,
        config: Mistral5Config,
        *,
        max_seqs: int,
        max_state_slots: int,
        device: torch.device | str,
        max_width: int = MAX_VERIFY_WIDTH,
        shard: TensorParallelShard | None = None,
        null_state_index: int | None = None,
        state_indices_dtype: torch.dtype = torch.int32,
        allocate_conv_verify_inputs: bool = True,
        session: PreparationSession | None = None,
        workspace: ScratchArena | None = None,
        name: str = "mistral5.speculative",
    ) -> None:
        if state_indices_dtype not in (torch.int32, torch.int64):
            raise ValueError(f"state_indices_dtype must be int32 or int64, got {state_indices_dtype}")
        if max_seqs <= 0 or max_state_slots <= 0 or max_width <= 0:
            raise ValueError("Mistral5SpeculativeState capacities must be positive integers")

        self.config = config
        self.device = torch.device(device)
        self.max_seqs = int(max_seqs)
        self.max_state_slots = int(max_state_slots)
        self.max_width = int(max_width)
        self.max_tokens = self.max_seqs * self.max_width
        self.shard = TensorParallelShard(0, 1) if shard is None else shard
        self.null_state_index = null_state_index
        self.state_indices_dtype = state_indices_dtype

        gdp_blocks = tuple(spec for spec in config.blocks if spec.is_gdp)
        sparse_blocks = tuple(spec for spec in config.blocks if spec.is_sparse_mqa)
        self.num_gdp_layers = len(gdp_blocks)
        self.num_sparse_mqa_layers = len(sparse_blocks)
        if self.num_gdp_layers <= 0:
            raise ValueError("Mistral5Config contains no GDP layers")

        head_first, head_last = self.shard.partition(config.gdp.n_v_heads)
        self.local_heads = head_last - head_first
        self.num_householder = config.gdp.num_householder
        conv_first, conv_last = self.shard.partition(config.gdp.conv_dim, alignment=config.gdp.v_head_dim)
        self.local_conv_dim = conv_last - conv_first
        self.mtp_depth = config.mtp.depth if config.mtp is not None else MTP_DEPTH

        self.gdp_records = GDPSpeculativeRecords.allocate(
            self.num_gdp_layers,
            self.max_seqs,
            self.local_heads,
            self.device,
            max_width=self.max_width,
            num_householder=self.num_householder,
        )
        self.conv_state = ConvSpeculativeState(
            num_layers=self.num_gdp_layers,
            max_seqs=self.max_seqs,
            conv_dim=self.local_conv_dim,
            device=self.device,
            max_width=self.max_width,
            state_len=config.gdp.conv_kernel_size - 1,
            null_state_index=null_state_index,
            allocate_verify_inputs=allocate_conv_verify_inputs,
        )

        self.draft_tokens = torch.zeros((self.max_seqs, self.mtp_depth), dtype=torch.int64, device=self.device)
        self.verify_tokens = torch.zeros((self.max_seqs, self.max_width), dtype=torch.int64, device=self.device)
        self.accepted_lens = torch.zeros((self.max_seqs,), dtype=torch.int32, device=self.device)
        self.previous_accepted = torch.ones((self.max_state_slots,), dtype=torch.int32, device=self.device)
        self.last_hidden = torch.zeros((self.max_state_slots, config.dim), dtype=torch.bfloat16, device=self.device)
        self.mtp_positions = torch.zeros((self.max_state_slots,), dtype=torch.int64, device=self.device)

        self.gdp_state_base_addrs = torch.zeros((self.num_gdp_layers,), dtype=torch.int64, device=self.device)
        self.gdp_state_slot_strides = torch.zeros((self.num_gdp_layers,), dtype=torch.int64, device=self.device)
        self.source_state_indices = torch.zeros((self.max_seqs,), dtype=state_indices_dtype, device=self.device)
        self.final_state_indices = torch.zeros((self.max_seqs,), dtype=state_indices_dtype, device=self.device)
        self.num_seqs = torch.zeros((1,), dtype=torch.int32, device=self.device)

        self.gdp_caps = gdp_decode.Caps(
            device=self.device,
            max_tokens=self.max_tokens,
            max_seqs=self.max_seqs,
            max_state_slots=self.max_state_slots,
            heads=self.local_heads,
            num_householder=self.num_householder,
            key_head_dim=config.gdp.qk_head_dim,
            value_head_dim=config.gdp.v_head_dim,
            max_width=self.max_width,
            model_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            qk_l2norm=True,
            fused_gate=True,
            null_state_index=null_state_index,
            recover_speculative_state=True,
        )

        prime_q = torch.zeros((self.max_tokens, self.local_heads, config.gdp.qk_head_dim), dtype=torch.bfloat16, device=self.device)
        prime_k = torch.zeros(
            (self.max_tokens, self.local_heads, self.num_householder, config.gdp.qk_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        prime_v = torch.zeros(
            (self.max_tokens, self.local_heads, self.num_householder, config.gdp.v_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        prime_a = torch.zeros((self.max_tokens, self.local_heads), dtype=torch.bfloat16, device=self.device)
        prime_b = torch.zeros((self.max_tokens, self.local_heads, self.num_householder), dtype=torch.bfloat16, device=self.device)
        prime_a_log = torch.zeros((self.local_heads,), dtype=torch.float32, device=self.device)
        prime_dt_bias = torch.zeros((self.local_heads,), dtype=torch.float32, device=self.device)
        prime_state = torch.zeros(
            (self.max_state_slots, self.local_heads, config.gdp.v_head_dim, config.gdp.qk_head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        prime_qsl = torch.zeros((self.max_seqs + 1,), dtype=torch.int32, device=self.device)
        prime_slots = torch.zeros((self.max_seqs,), dtype=state_indices_dtype, device=self.device)
        prime_nseqs = torch.zeros((1,), dtype=torch.int32, device=self.device)
        prime_ntoks = torch.zeros((1,), dtype=torch.int32, device=self.device)
        prime_out = torch.zeros((self.max_tokens, self.local_heads, config.gdp.v_head_dim), dtype=torch.bfloat16, device=self.device)
        d0, k0, g0 = self.gdp_records.layer(0)

        inv = gdp_decode.invocation_from_tensors(
            a=prime_a,
            b=prime_b,
            state_indices=prime_slots,
            A_log=prime_a_log,
            dt_bias=prime_dt_bias,
        )
        self.gdp_plan: Plan = gdp_decode.plan(self.gdp_caps, invocation=inv)

        self._owned_session: PreparationSession | None = None
        if session is None:
            self._owned_session = PreparationSession(device=self.device, autotune=False, compile_workers=0)
            active_session = self._owned_session
        else:
            active_session = session

        self.workspace = ScratchArena(self.device) if workspace is None else workspace

        prime_args: dict[str, torch.Tensor | None] = {
            "q": prime_q,
            "k": prime_k,
            "v": prime_v,
            "a": prime_a,
            "b": prime_b,
            "A_log": prime_a_log,
            "dt_bias": prime_dt_bias,
            "recurrent_state": prime_state,
            "query_start_loc": prime_qsl,
            "state_indices": prime_slots,
            "num_seqs": prime_nseqs,
            "num_tokens": prime_ntoks,
            "output": prime_out,
            "delta_cache": d0,
            "k_cache": k0,
            "decay_cache": g0,
        }

        def _prepare_gdp(state):
            sc = planned_scratch(state.layout.scratch_specs(), self.workspace)
            bd = state.bind(_plan=self.gdp_plan, scratch=sc, **prime_args)
            return PreparedCall(
                run=lambda: state.run(bd, decay_lower_bound=config.gdp.decay_lower_bound),
                owners=prime_owners(self.workspace, sc, bd),
            )

        def _benchmark_gdp(state):
            return _gdp_benchmark_call(
                state,
                args=prime_args,
                session=active_session,
                name=f"{name}.gdp_verify",
                mode="verify",
                max_width=self.max_width,
                workspace=self.workspace,
                run_options={"decay_lower_bound": config.gdp.decay_lower_bound},
            )

        declare(
            active_session,
            (
                self.gdp_plan.request(
                    name=f"{name}.gdp_verify",
                    prepare_call=_prepare_gdp,
                    benchmark_call=_benchmark_gdp,
                ),
            ),
        )
        self.gdp_scratch: tuple[torch.Tensor, ...] | torch.Tensor = ()
        self._multi_commit_binding: gdp_decode.MultiLayerCommitBinding | None = None
        self._bound_recurrent_states: tuple[torch.Tensor, ...] = ()

        def _finalize_gdp_scratch():
            self.gdp_scratch = planned_scratch(self.gdp_plan.scratch_specs(), self.workspace)
            if self._bound_recurrent_states:
                self._rebuild_multi_commit_binding()

        register_finalizer(active_session, _finalize_gdp_scratch, workspace=self.workspace)

        self._hidden_opts = dict(
            MAX_SEQS=self.max_seqs,
            MAX_TOKENS=self.max_tokens,
            DIM=config.dim,
            HAS_NULL_SLOT=(null_state_index is not None),
            NULL_SLOT=(-1 if null_state_index is None else int(null_state_index)),
            BLOCK_D=triton.next_power_of_2(config.dim),
            num_warps=8,
        )
        dummy_target_hid = torch.zeros((self.max_tokens, config.dim), dtype=torch.bfloat16, device=self.device)
        self._hidden_prog = prepare_triton(
            _commit_last_hidden_kernel,
            (
                dummy_target_hid,
                prime_qsl,
                self.final_state_indices,
                self.accepted_lens,
                self.num_seqs,
                self.last_hidden,
                self.previous_accepted,
                dummy_target_hid.stride(0),
                self.last_hidden.stride(0),
            ),
            (self.max_seqs, 1, 1),
            **self._hidden_opts,
        ).compiled

    def close(self) -> None:
        """Release an internally owned PreparationSession."""
        if self._owned_session is not None:
            self._owned_session.close()
            self._owned_session = None

    def __enter__(self) -> Mistral5SpeculativeState:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def nbytes(self) -> int:
        return (
            self.gdp_records.nbytes
            + self.conv_state.nbytes
            + self.draft_tokens.nbytes
            + self.verify_tokens.nbytes
            + self.accepted_lens.nbytes
            + self.previous_accepted.nbytes
            + self.last_hidden.nbytes
            + self.mtp_positions.nbytes
            + self.gdp_state_base_addrs.nbytes
            + self.gdp_state_slot_strides.nbytes
        )

    def _rebuild_multi_commit_binding(self) -> None:
        self._multi_commit_binding = gdp_decode.bind_multi_layer_commit(
            self.gdp_plan,
            scratch=self.gdp_scratch,
            state_base_addrs=self.gdp_state_base_addrs,
            state_slot_strides=self.gdp_state_slot_strides,
            delta_cache=self.gdp_records.delta_cache,
            k_cache=self.gdp_records.k_cache,
            decay_cache=self.gdp_records.decay_cache,
            source_state_indices=self.source_state_indices,
            final_state_indices=self.final_state_indices,
            accepted_lens=self.accepted_lens,
            num_seqs=self.num_seqs,
        )

    def bind_recurrent_states(self, recurrent_states: Sequence[torch.Tensor] | torch.Tensor) -> None:
        """Bind persistent FP32 recurrent states across all 32 GDP layers for single-launch commit."""
        if isinstance(recurrent_states, torch.Tensor):
            if recurrent_states.ndim != 5 or int(recurrent_states.shape[0]) != self.num_gdp_layers:
                raise ValueError(f"Stacked recurrent_states must have leading dim {self.num_gdp_layers}")
            layers = tuple(recurrent_states[i] for i in range(self.num_gdp_layers))
        else:
            layers = tuple(recurrent_states)
            if len(layers) != self.num_gdp_layers:
                raise ValueError(f"Expected {self.num_gdp_layers} recurrent_state tensors, got {len(layers)}")

        expected_tail = (self.local_heads, self.config.gdp.v_head_dim, self.config.gdp.qk_head_dim)
        addrs: list[int] = []
        strides: list[int] = []
        for idx, state in enumerate(layers):
            if (
                state.ndim != 4
                or state.dtype != torch.float32
                or state.device != self.device
                or int(state.shape[0]) != self.max_state_slots
                or tuple(state.shape[1:]) != expected_tail
            ):
                raise ValueError(
                    f"GDP layer {idx} recurrent_state must be FP32 {(self.max_state_slots, *expected_tail)}, "
                    f"got {state.dtype} {tuple(state.shape)}"
                )
            addrs.append(int(state.data_ptr()))
            strides.append(int(state.stride(0)))

        self._bound_recurrent_states = layers
        self.gdp_state_base_addrs.copy_(torch.tensor(addrs, dtype=torch.int64, device=self.device))
        self.gdp_state_slot_strides.copy_(torch.tensor(strides, dtype=torch.int64, device=self.device))
        if isinstance(self.gdp_scratch, torch.Tensor) or len(self.gdp_scratch) > 0:
            self._rebuild_multi_commit_binding()

    def bind_conv_states(self, conv_states: Sequence[torch.Tensor] | torch.Tensor) -> None:
        """Bind persistent BF16 short-conv states across all 32 GDP layers."""
        self.conv_state.bind_conv_states(conv_states, index_dtype=self.state_indices_dtype)

    def bind_gdp_layer_verify(
        self,
        layer_idx: int,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        num_seqs: torch.Tensor,
        num_tokens: torch.Tensor,
        output: torch.Tensor,
        recurrent_state: torch.Tensor | None = None,
    ) -> gdp_decode.Binding:
        """Bind one GDP layer for speculative verification writing into stacked recovery records."""
        if recurrent_state is None:
            if not self._bound_recurrent_states:
                raise RuntimeError("Call bind_recurrent_states() or pass recurrent_state explicitly")
            recurrent_state = self._bound_recurrent_states[layer_idx]
        delta_c, k_c, decay_c = self.gdp_records.layer(layer_idx)
        return gdp_decode.bind(
            self.gdp_plan,
            scratch=self.gdp_scratch,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=output,
            delta_cache=delta_c,
            k_cache=k_c,
            decay_cache=decay_c,
        )

    @torch.no_grad()
    def run_gdp_layer_verify(self, binding: gdp_decode.Binding) -> torch.Tensor:
        """Execute one bound GDP layer verification with Mistral 5's decay lower bound."""
        return gdp_decode.run(
            binding,
            decay_lower_bound=self.config.gdp.decay_lower_bound,
        )

    @torch.no_grad()
    def prepare_verify_round(
        self,
        *,
        source_state_indices: torch.Tensor | None = None,
        num_seqs: torch.Tensor | None = None,
    ) -> None:
        """Snapshot all 32 layers' pre-verify short-conv history before target verification."""
        if source_state_indices is not None and source_state_indices is not self.source_state_indices:
            self.source_state_indices.copy_(source_state_indices)
        if num_seqs is not None and num_seqs is not self.num_seqs:
            self.num_seqs.copy_(num_seqs)
        self.conv_state.snapshot_history(self.source_state_indices, self.num_seqs)

    @torch.no_grad()
    def commit_round(
        self,
        *,
        source_state_indices: torch.Tensor | None = None,
        final_state_indices: torch.Tensor | None = None,
        accepted_lens: torch.Tensor | None = None,
        num_seqs: torch.Tensor | None = None,
        use_conv_tail: bool = False,
        target_hidden: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        """Commit accepted GDP recurrent states and roll back/commit 32-layer short-conv history."""
        if self._multi_commit_binding is None:
            raise RuntimeError("Mistral5SpeculativeState requires bind_recurrent_states() before commit_round()")

        if source_state_indices is not None and source_state_indices is not self.source_state_indices:
            self.source_state_indices.copy_(source_state_indices)
        if final_state_indices is None:
            self.final_state_indices.copy_(self.source_state_indices)
        elif final_state_indices is not self.final_state_indices:
            self.final_state_indices.copy_(final_state_indices)
        if accepted_lens is not None and accepted_lens is not self.accepted_lens:
            self.accepted_lens.copy_(accepted_lens)
        if num_seqs is not None and num_seqs is not self.num_seqs:
            self.num_seqs.copy_(num_seqs)

        gdp_decode.run_multi_layer_commit(self._multi_commit_binding)

        if use_conv_tail:
            self.conv_state.rollback_speculative_tail(
                self.source_state_indices,
                self.accepted_lens,
                self.num_seqs,
                final_state_indices=self.final_state_indices,
            )
        else:
            self.conv_state.commit_history(
                self.source_state_indices,
                self.accepted_lens,
                self.num_seqs,
                final_state_indices=self.final_state_indices,
            )

        if target_hidden is not None:
            if query_start_loc is None:
                raise ValueError("Updating last_hidden in commit_round requires query_start_loc")
            launch_triton(
                _commit_last_hidden_kernel,
                self._hidden_prog,
                (
                    target_hidden,
                    query_start_loc,
                    self.final_state_indices,
                    self.accepted_lens,
                    self.num_seqs,
                    self.last_hidden,
                    self.previous_accepted,
                    target_hidden.stride(0),
                    self.last_hidden.stride(0),
                ),
                (self.max_seqs, 1, 1),
                **self._hidden_opts,
            )

    def helios_buffers(self) -> dict[str, torch.Tensor]:
        """Return named device buffers for Helios speculative contract binding."""
        buffers: dict[str, torch.Tensor] = {
            "draft_tokens": self.draft_tokens,
            "verify_tokens": self.verify_tokens,
            "accepted_lens": self.accepted_lens,
            "previous_accepted": self.previous_accepted,
            "last_hidden": self.last_hidden,
            "mtp_positions": self.mtp_positions,
            "source_state_indices": self.source_state_indices,
            "final_state_indices": self.final_state_indices,
            "num_seqs": self.num_seqs,
            "gdp_delta_cache": self.gdp_records.delta_cache,
            "gdp_k_cache": self.gdp_records.k_cache,
            "gdp_decay_cache": self.gdp_records.decay_cache,
            "gdp_state_base_addrs": self.gdp_state_base_addrs,
            "gdp_state_slot_strides": self.gdp_state_slot_strides,
            "conv_snapshot": self.conv_state.snapshot,
            "conv_state_base_addrs": self.conv_state.conv_base_addrs,
            "conv_state_slot_strides": self.conv_state.conv_slot_strides,
        }
        if self.conv_state.verify_inputs is not None:
            buffers["conv_verify_inputs"] = self.conv_state.verify_inputs
        return buffers
