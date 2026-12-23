# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and lowered-storage DAG tests for DeepSeek V4.1 Layer 1 decode Engram stage split."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import collectives, side_streams
from hyperflare_recipes.recipes.deepseek41.decoder import (
    PreparedDecoder,
    PreparedLayer,
    _can_defer_engram_collective,
    configure_engram_side,
)
from hyperflare_recipes.recipes.deepseek41.engram import PreparedEngram
from hyperflare_recipes.recipes.deepseek41.staged import (
    _CarryLayout,
    _engram_side_maps,
    _layer_structural_signature,
    _run_decoder_prologue_and_l0,
)
from ignition.preparation.compilation import _lower_storage


@torch.library.custom_op("flare::test_l1_engram_publish", mutates_args=("anchor",))
def _op_publish(tokens: torch.Tensor, anchor: torch.Tensor) -> None:
    pass


@_op_publish.register_fake
def _fake_publish(tokens, anchor):
    pass


@torch.library.custom_op("flare::test_l1_engram_l0_attn", mutates_args=("attended",))
def _op_l0_attn(norm: torch.Tensor, attended: torch.Tensor) -> None:
    pass


@_op_l0_attn.register_fake
def _fake_l0_attn(norm, attended):
    pass


@torch.library.custom_op("flare::test_l1_engram_l0_attn_ar", mutates_args=("out_res", "out_norm"))
def _op_l0_attn_ar(attended: torch.Tensor, residual: torch.Tensor, out_res: torch.Tensor, out_norm: torch.Tensor) -> None:
    pass


@_op_l0_attn_ar.register_fake
def _fake_l0_attn_ar(attended, residual, out_res, out_norm):
    pass


@torch.library.custom_op("flare::test_l1_engram_l0_moe", mutates_args=("routed", "shared"))
def _op_l0_moe(norm: torch.Tensor, routed: torch.Tensor, shared: torch.Tensor) -> None:
    pass


@_op_l0_moe.register_fake
def _fake_l0_moe(norm, routed, shared):
    pass


@torch.library.custom_op("flare::test_l1_engram_l0_mlp_ar", mutates_args=("mlp_out",))
def _op_l0_mlp_ar(routed: torch.Tensor, shared: torch.Tensor, mlp_out: torch.Tensor) -> None:
    pass


@_op_l0_mlp_ar.register_fake
def _fake_l0_mlp_ar(routed, shared, mlp_out):
    pass


@torch.library.custom_op("flare::test_l1_engram_l0_post", mutates_args=("post_out",))
def _op_l0_post(mlp_out: torch.Tensor, residual: torch.Tensor, post_out: torch.Tensor) -> None:
    pass


@_op_l0_post.register_fake
def _fake_l0_post(mlp_out, residual, post_out):
    pass


@torch.library.custom_op("flare::test_l1_engram_l1_mix", mutates_args=("mixed_out",))
def _op_l1_mix(residual: torch.Tensor, projected: torch.Tensor, mixed_out: torch.Tensor) -> None:
    pass


@_op_l1_mix.register_fake
def _fake_l1_mix(residual, projected, mixed_out):
    pass


def _storage_root(node):
    seen = set()
    cur = node
    while isinstance(cur, torch.fx.Node) and cur not in seen:
        seen.add(cur)
        if cur.op == "call_function" and isinstance(cur.target, torch._ops.OpOverload):
            schema = cur.target._schema
            if len(schema.returns) == 1 and schema.returns[0].alias_info is not None:
                aliases = schema.returns[0].alias_info.before_set
                next_node = None
                for idx, arg_spec in enumerate(schema.arguments):
                    if arg_spec.alias_info is not None and aliases & arg_spec.alias_info.before_set:
                        val = cur.args[idx] if idx < len(cur.args) else cur.kwargs.get(arg_spec.name)
                        if isinstance(val, torch.fx.Node):
                            next_node = val
                            break
                if next_node is not None:
                    cur = next_node
                    continue
        break
    return cur


def _trace_storage_dag(fn):
    module = make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True)()
    calls = _lower_storage(module)
    call_names = [
        inv.target._schema.name
        if isinstance(inv.target, torch._ops.OpOverload)
        else getattr(inv.target, "__name__", str(inv.target))
        for inv in calls
    ]
    storage_nodes = []
    transitive_roots = {}
    for node in module.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.flare.storage_call.default:
            reads = set()
            for x in node.args[0]:
                if isinstance(x, torch.fx.Node):
                    reads.add(_storage_root(x))
                    reads.update(transitive_roots.get(x, ()))
            writes = {_storage_root(x) for x in node.args[1] if isinstance(x, torch.fx.Node)}
            handle = int(node.args[2])
            storage_nodes.append((handle, reads, writes))
        else:
            root = _storage_root(node)
            acc = {root} if root is not node else set()
            for inp in node.all_input_nodes:
                acc.add(_storage_root(inp))
                acc.update(transitive_roots.get(inp, ()))
            if acc:
                transitive_roots[node] = acc

    n = len(storage_nodes)
    adj = {h: set() for h, _, _ in storage_nodes}
    for i in range(n):
        hi, ri, wi = storage_nodes[i]
        for j in range(i + 1, n):
            hj, rj, wj = storage_nodes[j]
            if (wi & rj) or (wi & wj) or (ri & wj):
                adj[hi].add(hj)
    return call_names, adj


def _has_dep_path(adj, src_handle: int, dst_handle: int) -> bool:
    visited = {src_handle}
    queue = deque([src_handle])
    while queue:
        u = queue.popleft()
        if u == dst_handle:
            return True
        for v in adj.get(u, ()):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return False


def _make_stub_layer(*, engram=None, **overrides):
    defaults = dict(
        boundary=None,
        engram=engram,
        engram_side=None,
        engram_side_consumer=None,
        engram_side_defer_collective=False,
        engram_side_stage1=None,
        engram_side_stage1_consumer=None,
        engram_side_stage2=None,
        engram_side_stage2_consumer=None,
        attention=None,
        tokens=16,
        defer_mlp_reduce=False,
        defer_ffn_sinkhorn=False,
        pipelined_ffn=False,
        pipelined_attn=None,
        row_shard_dma=False,
        row_shard_roce=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class _StubEngram:
    def __init__(self, *, use_all_gather=False, chunked=False, has_reduce=True, runtime=None, wait_handle=0):
        self.use_all_gather = use_all_gather
        self.chunked = chunked
        self.reduce = SimpleNamespace(runtime=runtime) if has_reduce else None
        self.lookup = SimpleNamespace(wait=SimpleNamespace(handle=wait_handle))
        self.enable_calls: list[tuple[bool, bool]] = []

    def enable_side(self, *, split=False, stage1_only=False):
        if self.use_all_gather or self.reduce is None:
            raise ValueError("the Engram side stream requires a sharded partial-projection reduction path")
        self.enable_calls.append((split, stage1_only))
        return self


@pytest.mark.parametrize("mode", ["decode", "verify"])
@pytest.mark.parametrize("runtime_kind", ["oneshot", "dma"])
def test_configure_engram_side_l1_stage_split_matrix(mode, runtime_kind):
    from b12x.comm import pcie

    runtime = object.__new__(pcie.DmaAllReduce) if runtime_kind == "dma" else SimpleNamespace(algorithm="oneshot")
    eng1 = _StubEngram(runtime=runtime)
    eng14 = _StubEngram(runtime=runtime)
    layers = [_make_stub_layer() for _ in range(16)]
    layers[1].engram = eng1
    layers[14].engram = eng14

    configure_engram_side(
        layers,
        frozenset({1, 14}),
        mode,
        split=True,
        dsa_overlap=True,
        tokens=16,
        stage1_layer=10,
        stage2_layer=13,
        runtime=runtime,
    )

    assert layers[0].engram_side is eng1
    assert layers[0].engram_side_consumer == 1
    assert layers[0].engram_side_defer_collective is True
    assert eng1.enable_calls == [(False, True)]

    assert layers[10].engram_side_stage1 is eng14
    assert layers[10].engram_side_stage1_consumer == 14
    assert layers[13].engram_side_stage2 is eng14
    assert layers[13].engram_side_stage2_consumer == 14
    assert eng14.enable_calls == [(True, False)]

    s1_map, s2_map, proj_map, cons_map = _engram_side_maps(SimpleNamespace(layers=layers))
    assert s1_map == {10: 14}
    assert s2_map == {13: 14}
    assert proj_map == {0: 1, 13: 14}
    assert cons_map[1] is eng1 and cons_map[14] is eng14


def test_configure_engram_side_l1_fail_closed_fallbacks():
    from ignition.components import roce

    # 1. split=False preserves unsplit side-stream path on Layer 0.
    eng1 = _StubEngram()
    layers = [_make_stub_layer(), _make_stub_layer(engram=eng1)]
    configure_engram_side(layers, frozenset({1}), "decode", split=False)
    assert layers[0].engram_side is eng1
    assert layers[0].engram_side_defer_collective is False
    assert eng1.enable_calls == [(False, False)]

    # 2. Missing reduce (single-GPU / unsharded) fails closed on deferred collective and rejects enable_side.
    eng_no_reduce = _StubEngram(has_reduce=False)
    layers_nr = [_make_stub_layer(), _make_stub_layer(engram=eng_no_reduce)]
    assert _can_defer_engram_collective(layers_nr[0], eng_no_reduce) is False
    with pytest.raises(ValueError, match="partial-projection reduction path"):
        configure_engram_side(layers_nr, frozenset({1}), "decode", split=True)
    assert layers_nr[0].engram_side is None
    assert layers_nr[0].engram_side_defer_collective is False
    assert eng_no_reduce.enable_calls == []

    # 2b. Active readiness barrier (wait.handle != 0) runs a collective in Stage 1 and must fail closed.
    eng_wait = _StubEngram(wait_handle=7)
    layers_wait = [_make_stub_layer(), _make_stub_layer(engram=eng_wait)]
    assert _can_defer_engram_collective(layers_wait[0], eng_wait) is False
    configure_engram_side(layers_wait, frozenset({1}), "decode", split=True)
    assert layers_wait[0].engram_side is eng_wait
    assert layers_wait[0].engram_side_defer_collective is False
    assert eng_wait.enable_calls == [(False, False)]

    # 3. use_all_gather=True or chunked=True skips side-stream attachment completely.
    for bad_kw in ({"use_all_gather": True, "has_reduce": False}, {"chunked": True, "has_reduce": True}):
        bad_eng = _StubEngram(**bad_kw)
        bad_layers = [_make_stub_layer(), _make_stub_layer(engram=bad_eng)]
        configure_engram_side(bad_layers, frozenset({1}), "decode", split=True)
        assert bad_layers[0].engram_side is None
        assert bad_layers[0].engram_side_defer_collective is False
        assert bad_eng.enable_calls == []

    # 4. RoCE skips side-stream attachment completely.
    roce_rt = object.__new__(roce.AllReduce)
    roce_eng = _StubEngram(runtime=roce_rt)
    roce_layers = [_make_stub_layer(), _make_stub_layer(engram=roce_eng)]
    configure_engram_side(roce_layers, frozenset({1}), "decode", split=True, runtime=roce_rt)
    assert roce_layers[0].engram_side is None
    assert roce_layers[0].engram_side_defer_collective is False
    assert roce_eng.enable_calls == []

    # 5. Incompatible Layer 0 flags fail closed to unsplit side stream.
    for flag_kw in (
        {"defer_mlp_reduce": True},
        {"defer_ffn_sinkhorn": True},
        {"pipelined_ffn": True},
        {"pipelined_attn": "full"},
        {"row_shard_dma": True},
        {"row_shard_roce": True},
    ):
        eng_flag = _StubEngram()
        flag_layers = [_make_stub_layer(**flag_kw), _make_stub_layer(engram=eng_flag)]
        configure_engram_side(flag_layers, frozenset({1}), "decode", split=True)
        assert flag_layers[0].engram_side is eng_flag
        assert flag_layers[0].engram_side_defer_collective is False
        assert eng_flag.enable_calls == [(False, False)]

    # 6. Prefill mode or empty engram_side_layers leaves Layer 0 untouched.
    eng_prefill = _StubEngram()
    prefill_layers = [_make_stub_layer(), _make_stub_layer(engram=eng_prefill)]
    configure_engram_side(prefill_layers, frozenset({1}), "prefill", split=True)
    configure_engram_side(prefill_layers, frozenset(), "decode", split=True)
    assert prefill_layers[0].engram_side is None
    assert eng_prefill.enable_calls == []


def test_prepared_engram_enable_side_and_reduce_partial_contracts(monkeypatch):
    registered = []

    def _fake_register(run, purpose, device, *, low_priority=False, high_priority=False):
        token = SimpleNamespace(run=run, purpose=purpose, device=device, low_priority=low_priority)
        registered.append(token)
        return token

    monkeypatch.setattr(side_streams, "register", _fake_register)

    def _make_engram(**overrides):
        eng = object.__new__(PreparedEngram)
        eng.chunked = False
        eng.bounds = ((0, 4),)
        eng.sharded = True
        eng.use_all_gather = False
        eng.projection = object()
        eng.columns = torch.zeros((4,), dtype=torch.int64)
        eng.side_task = None
        eng.side_stage1_task = None
        eng.side_stage2_task = None
        eng.reduce = object()
        for k, v in overrides.items():
            setattr(eng, k, v)
        return eng

    # stage1_only registers _run_side_stage1 and keeps side_task/side_stage2_task unset.
    eng = _make_engram()
    assert eng.enable_side(stage1_only=True) is eng
    assert eng.side_stage1_task is registered[-1]
    assert eng.side_stage1_task.run == eng._run_side_stage1
    assert eng.side_stage2_task is None
    assert eng.side_task is None

    # Invalid configurations reject fail-closed.
    for bad_kw in (
        {"chunked": True},
        {"bounds": ((0, 2), (2, 4))},
        {"sharded": False},
        {"use_all_gather": True},
        {"reduce": None},
        {"projection": None},
    ):
        with pytest.raises(ValueError):
            _make_engram(**bad_kw).enable_side(stage1_only=True)

    # reduce_partial forwards flattened view and optional dependencies.
    reduce_calls = []

    def _fake_reduce(src, *, dependencies=()):
        reduce_calls.append((tuple(src.shape), tuple(dependencies)))
        return src * 2

    eng.reduce = _fake_reduce
    partial = torch.ones((2, 25600), dtype=torch.bfloat16)
    dep = torch.zeros((2, 4, 5120), dtype=torch.bfloat16)
    out_plain = eng.reduce_partial(partial)
    out_dep = eng.reduce_partial(partial, dependencies=(dep,))
    assert out_plain.shape == (2, 25600)
    assert out_dep.shape == (2, 25600)
    assert torch.equal(out_dep, torch.full_like(partial, 2))
    assert reduce_calls == [((10, 5120), ()), ((10, 5120), (dep,))]

    eng_no_red = _make_engram(reduce=None)
    with pytest.raises(RuntimeError, match="reduce_partial"):
        eng_no_red.reduce_partial(partial)


def _build_callable_l0_layer(
    call_order: list[str],
    *,
    split_mhc: bool,
    defer_collective: bool,
    low_prio_mode: str,
):
    recorded_reduce_deps: list[tuple[object, ...]] = []
    recorded_finish_deps: list[object] = []

    class _RunAttn:
        concurrent_query = None

        def _run(self, normalized, metadata, selection, *, after_q_b=None, **kw):
            call_order.append("attn.q_b")
            q = torch.ones_like(normalized)
            if after_q_b is not None:
                after_q_b(q)
            call_order.append("attn.core")
            return torch.full_like(normalized, 3.0), None, selection, {}

    class _RunHC:
        def __init__(self, label: str):
            self._label = label

        def __call__(self, *inputs, pre_mix=None, pre_out=None):
            call_order.append(f"{self._label}.call")
            res = inputs[0] if len(inputs) == 1 else inputs[1]
            norm = res[:, 0, :]
            return res, torch.zeros((res.shape[0], 4)), torch.zeros((res.shape[0], 4, 4)), norm

        def post_y_norm(self, src, *, pre_mix, **kw):
            call_order.append(f"{self._label}.post_y_norm")
            return src, src[:, 0, :], None, None

        def start_sinkhorn(self, residual, *args, **kw):
            call_order.append(f"{self._label}.start_sinkhorn")
            return SimpleNamespace(
                post_out=torch.zeros((residual.shape[0], 4)),
                comb_out=torch.zeros((residual.shape[0], 4, 4)),
                pre_out=torch.zeros((residual.shape[0], 4)),
            )

        def finish_sinkhorn(self, pending, dep, anchors=()):
            call_order.append(f"{self._label}.finish_sinkhorn")
            return pending.post_out, pending.comb_out, pending.pre_out

    class _RunFusedMhc:
        wait_sinkhorn_flag = False

        def __call__(self, x, residual, post, comb, *, pre_mix, dependencies=()):
            call_order.append("l0.ffn_fused_mhc")
            return residual, x, None, None

    class _RunEngramSide:
        def start_side(self, anchor, metadata, *, tokens=None):
            call_order.append("engram.start_side")
            return ("side", anchor)

        def finish_side(self, pending, dep):
            call_order.append("engram.finish_side")
            recorded_finish_deps.append(dep)
            return torch.full((dep.shape[0], 16), 5.0, dtype=torch.bfloat16)

        def start_stage1(self, anchor, metadata, *, tokens=None):
            call_order.append("engram.start_stage1")
            return ("stage1", anchor)

        def finish_stage1(self, pending, dep):
            call_order.append("engram.finish_stage1")
            recorded_finish_deps.append(dep)
            return torch.full((dep.shape[0], 16), 7.0, dtype=torch.bfloat16)

        def reduce_partial(self, partial, *, dependencies=()):
            call_order.append("engram.reduce_partial")
            recorded_reduce_deps.append(tuple(dependencies))
            return partial + 1

    layer = PreparedLayer.__new__(PreparedLayer)
    layer.engram = None
    layer.engram_side = _RunEngramSide()
    layer.engram_side_consumer = 1
    layer.engram_side_defer_collective = defer_collective
    layer.engram_side_stage1 = None
    layer.engram_side_stage2 = None
    layer.engram_low_prio_mode = low_prio_mode
    layer.has_image_mask = False
    layer.has_valid_tokens = False
    layer.steering = None
    layer.split_mhc = split_mhc
    layer.defer_mlp_reduce = False
    layer.defer_ffn_sinkhorn = False
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.row_shard_dma = False
    layer.row_shard_roce = False
    layer.attn_fused_mhc = None
    layer.ffn_fused_mhc = _RunFusedMhc() if split_mhc else None
    layer.attention = _RunAttn()
    layer.attention_hc = _RunHC("attn_hc")
    layer.ffn_hc = _RunHC("ffn_hc")

    def _attn_reduce(x, **kw):
        call_order.append("l0.attention_reduce")
        return x

    layer.attention_reduce = _attn_reduce
    layer.router_projection = lambda norm: (
        call_order.append("l0.router_proj"),
        torch.zeros((norm.shape[0], 4)),
    )[1]
    layer.router = lambda logits, **kw: (
        call_order.append("l0.router"),
        SimpleNamespace(
            ids=torch.zeros((logits.shape[0], 1), dtype=torch.int64),
            weights=torch.ones((logits.shape[0], 1)),
            selected_logits=None,
        ),
    )[1]
    layer.experts = lambda norm, ids, w, **kw: (
        call_order.append("l0.experts"),
        torch.ones_like(norm),
    )[1]
    layer.shared = lambda norm: (
        call_order.append("l0.shared"),
        torch.ones_like(norm),
    )[1]
    layer.concurrent_shared = None

    def _mlp_reduce(x, **kw):
        call_order.append("l0.mlp_reduce")
        return x * 2

    layer.mlp_reduce = _mlp_reduce

    def _post(out, res, post, comb):
        call_order.append("l0.post")
        return res + 1

    layer.post = _post
    return layer, recorded_finish_deps, recorded_reduce_deps


@pytest.mark.parametrize("split_mhc", [True, False])
@pytest.mark.parametrize(
    "hoisted,low_prio_mode",
    [(True, "after_q_b"), (False, "after_q_b"), (False, "off")],
)
def test_prepared_layer_l1_stage_split_execution_order(split_mhc, hoisted, low_prio_mode):
    call_order: list[str] = []
    layer, finish_deps, reduce_deps = _build_callable_l0_layer(
        call_order,
        split_mhc=split_mhc,
        defer_collective=True,
        low_prio_mode=low_prio_mode,
    )
    residual = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
    pre_mix = torch.zeros((4, 4), dtype=torch.float32)
    meta = SimpleNamespace(token_ids=torch.zeros((4,), dtype=torch.int64), live_counts=torch.tensor([4]))
    idxs = SimpleNamespace(angles=None, position=None)

    prelaunched = layer.engram_side.start_stage1(meta.token_ids, meta) if hoisted else None
    handoff: list[torch.Tensor] = []
    incoming, _, _, _, _ = layer._run(
        (residual,),
        pre_mix,
        meta,
        idxs,
        (None, None, None),
        engram_handoff=handoff,
        prelaunched_engram_side=prelaunched,
    )

    assert "engram.start_side" not in call_order
    assert "engram.finish_side" not in call_order
    assert len(handoff) == 1
    assert torch.equal(handoff[0], torch.full((4, 16), 8.0, dtype=torch.bfloat16))

    attn_ar_label = "l0.ffn_fused_mhc" if split_mhc else "l0.attention_reduce"
    idx_s1_start = call_order.index("engram.start_stage1")
    idx_qb = call_order.index("attn.q_b")
    idx_attn_core = call_order.index("attn.core")
    idx_attn_ar = call_order.index(attn_ar_label)
    idx_experts = call_order.index("l0.experts")
    idx_mlp_ar = call_order.index("l0.mlp_reduce")
    idx_post = call_order.index("l0.post")
    idx_s1_finish = call_order.index("engram.finish_stage1")
    idx_reduce = call_order.index("engram.reduce_partial")

    if hoisted or low_prio_mode == "off":
        assert idx_s1_start < idx_qb
    else:
        assert idx_qb < idx_s1_start < idx_attn_core

    # Stage 1 overlaps Attention AR, MoE, MoE AR, and post; Stage 2 runs strictly after post.
    assert idx_attn_core < idx_attn_ar < idx_experts < idx_mlp_ar < idx_post < idx_s1_finish < idx_reduce
    assert finish_deps == [incoming[0]]
    assert reduce_deps == [(incoming[0],)]


def test_prepared_layer_unsplit_baseline_and_incompatible_rejection():
    # Unsplit path still joins before Attention AR and MoE.
    call_order: list[str] = []
    layer, _, _ = _build_callable_l0_layer(
        call_order,
        split_mhc=True,
        defer_collective=False,
        low_prio_mode="after_q_b",
    )
    residual = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
    pre_mix = torch.zeros((4, 4), dtype=torch.float32)
    meta = SimpleNamespace(token_ids=torch.zeros((4,), dtype=torch.int64), live_counts=torch.tensor([4]))
    idxs = SimpleNamespace(angles=None, position=None)
    handoff: list[torch.Tensor] = []
    layer._run((residual,), pre_mix, meta, idxs, (None, None, None), engram_handoff=handoff)

    assert len(handoff) == 1
    assert call_order.index("engram.finish_side") < call_order.index("l0.ffn_fused_mhc")
    assert call_order.index("engram.finish_side") < call_order.index("l0.experts")

    # Incompatible flags or active readiness barrier with engram_side_defer_collective=True fail closed in _run.
    for attr, val in (
        ("row_shard_dma", True),
        ("row_shard_roce", True),
        ("defer_mlp_reduce", True),
        ("defer_ffn_sinkhorn", True),
        ("pipelined_ffn", True),
        ("pipelined_attn", "full"),
    ):
        bad_order: list[str] = []
        bad_layer, _, _ = _build_callable_l0_layer(
            bad_order,
            split_mhc=True,
            defer_collective=True,
            low_prio_mode="off",
        )
        setattr(bad_layer, attr, val)
        with pytest.raises(ValueError, match="engram_side_defer_collective"):
            bad_layer._run((residual,), pre_mix, meta, idxs, (None, None, None), engram_handoff=[])

    barrier_order: list[str] = []
    barrier_layer, _, _ = _build_callable_l0_layer(
        barrier_order,
        split_mhc=True,
        defer_collective=True,
        low_prio_mode="off",
    )
    barrier_layer.engram_side.lookup = SimpleNamespace(wait=SimpleNamespace(handle=11))
    with pytest.raises(ValueError, match="engram_side_defer_collective"):
        barrier_layer._run((residual,), pre_mix, meta, idxs, (None, None, None), engram_handoff=[])


def _make_fake_side_task(handle: int, purpose: str = "ds41-engram") -> side_streams.Task:
    task = object.__new__(side_streams.Task)
    task.run = lambda ins, outs: None
    task.purpose = purpose
    task.low_priority = True
    task.high_priority = False
    task.stream_handle = 777
    task.handle = handle
    task._closed = False
    return task


def _make_fake_chunked_all_reduce(
    tokens: int, handle: int, *, num_chunks: int = 1
) -> collectives.PreparedChunkedAllReduce:
    total_rows = tokens * 5
    assert total_rows % num_chunks == 0
    step = total_rows // num_chunks
    bounds = [(i * step, (i + 1) * step) for i in range(num_chunks)]
    parts = []
    for idx in range(num_chunks):
        part = object.__new__(collectives.PreparedAllReduce)
        part.single = False
        part.dynamic_live_rows = False
        part.fused_addend = False
        part.handle = handle + idx
        part.output = None
        part.output_layout = ((step, 5120), (5120, 1), torch.bfloat16)
        parts.append(part)

    chunked = object.__new__(collectives.PreparedChunkedAllReduce)
    chunked.bounds = bounds
    chunked.parts = parts
    chunked.output = None
    chunked.output_layout = ((total_rows, 5120), (5120, 1), torch.bfloat16)
    return chunked


def _make_trace_engram(
    tokens: int,
    side_task: side_streams.Task,
    *,
    stage1_only: bool,
    reduce_handle: int,
    num_chunks: int = 1,
) -> PreparedEngram:
    eng = object.__new__(PreparedEngram)
    eng.direct_local = True
    eng.side_stage1_task = side_task if stage1_only else None
    eng.side_stage2_task = None
    eng.side_task = None if stage1_only else side_task
    eng.lookup = SimpleNamespace(
        output_layout=((tokens, 3072), torch.bfloat16),
        wait=SimpleNamespace(
            handle=0,
            operands=lambda anchor: (
                torch.empty((1,), dtype=torch.int32, device=anchor.device),
                torch.empty((1,), dtype=torch.int32, device=anchor.device),
            ),
        ),
    )
    eng.projection = SimpleNamespace(
        allocate=lambda device: (
            torch.empty((tokens, 25600), dtype=torch.bfloat16, device=device),
            torch.empty((64,), dtype=torch.uint8, device=device),
            None,
        )
    )
    eng.reduce = _make_fake_chunked_all_reduce(tokens, handle=reduce_handle, num_chunks=num_chunks)
    return eng


@pytest.mark.parametrize("hoisted", [True, False])
def test_lowered_storage_dag_l1_stage_split_overlaps_l0_and_serializes_stage2(hoisted):
    """Prove via _lower_storage DAG that Stage 1 overlaps L0 Attn AR + L0 MoE and Stage 2 follows L0 MoE AR."""
    tokens = 2
    task_handle = 999_801
    side_task = _make_fake_side_task(task_handle)
    side_streams._TASKS[task_handle] = side_task
    try:
        eng_split = _make_trace_engram(tokens, side_task, stage1_only=True, reduce_handle=999_802)
        eng_unsplit = _make_trace_engram(tokens, side_task, stage1_only=False, reduce_handle=999_802)

        def _build_l0_for_trace(eng_obj: PreparedEngram, defer_collective: bool):
            class _TraceAttn:
                concurrent_query = None

                def _run(self, normalized, metadata, selection, *, after_q_b=None, **kw):
                    if after_q_b is not None:
                        q_anchor = torch.empty((tokens, 16), dtype=torch.bfloat16, device=normalized.device)
                        _op_l0_attn(normalized, q_anchor)
                        after_q_b(q_anchor)
                    attended = torch.empty((tokens, 5120), dtype=torch.bfloat16, device=normalized.device)
                    _op_l0_attn(normalized, attended)
                    return attended, None, selection, {}

            class _TraceHC:
                def post_y_norm(self, src, *, pre_mix, **kw):
                    return src, src[:, 0, :], None, None

                def start_sinkhorn(self, residual, *args, **kw):
                    return SimpleNamespace(
                        post_out=torch.empty((tokens, 4), dtype=torch.float32, device=residual.device),
                        comb_out=torch.empty((tokens, 4, 4), dtype=torch.float32, device=residual.device),
                        pre_out=torch.empty((tokens, 4), dtype=torch.float32, device=residual.device),
                    )

                def finish_sinkhorn(self, pending, dep, anchors=()):
                    return pending.post_out, pending.comb_out, pending.pre_out

            class _TraceFusedMhc:
                wait_sinkhorn_flag = False

                def __call__(self, x, residual, post, comb, *, pre_mix, dependencies=()):
                    out_res = torch.empty_like(residual)
                    out_norm = torch.empty_like(x)
                    _op_l0_attn_ar(x, residual, out_res, out_norm)
                    return out_res, out_norm, None, None

            layer = PreparedLayer.__new__(PreparedLayer)
            layer.engram = None
            layer.engram_side = eng_obj
            layer.engram_side_consumer = 1
            layer.engram_side_defer_collective = defer_collective
            layer.engram_side_stage1 = None
            layer.engram_side_stage2 = None
            layer.engram_low_prio_mode = "after_q_b"
            layer.has_image_mask = False
            layer.has_valid_tokens = False
            layer.steering = None
            layer.split_mhc = True
            layer.defer_mlp_reduce = False
            layer.defer_ffn_sinkhorn = False
            layer.pipelined_ffn = False
            layer.pipelined_attn = None
            layer.row_shard_dma = False
            layer.row_shard_roce = False
            layer.attn_fused_mhc = None
            layer.ffn_fused_mhc = _TraceFusedMhc()
            layer.attention = _TraceAttn()
            layer.attention_hc = _TraceHC()
            layer.ffn_hc = _TraceHC()
            layer.router_projection = lambda norm: norm[:, :4]
            layer.router = lambda logits, **kw: SimpleNamespace(
                ids=torch.zeros((tokens, 1), dtype=torch.int64, device=logits.device),
                weights=torch.ones((tokens, 1), dtype=torch.float32, device=logits.device),
                selected_logits=None,
            )

            moe_shared_box: list[torch.Tensor] = []

            def _experts(norm, ids, w, **kw):
                routed = torch.empty_like(norm)
                shared = torch.empty_like(norm)
                _op_l0_moe(norm, routed, shared)
                moe_shared_box.clear()
                moe_shared_box.append(shared)
                return routed

            layer.experts = _experts
            layer.shared = lambda norm: moe_shared_box[0]
            layer.concurrent_shared = None

            class _TraceMlpReduce:
                fused_addend = True

                def __call__(self, routed, *, addend=None, dependencies=()):
                    out = torch.empty_like(routed)
                    _op_l0_mlp_ar(routed, addend, out)
                    return out

            layer.mlp_reduce = _TraceMlpReduce()

            def _post(out, res, post, comb):
                post_out = torch.empty_like(res)
                _op_l0_post(out, res, post_out)
                return post_out

            layer.post = _post
            return layer

        token_ids = torch.zeros((tokens,), dtype=torch.int64)
        live_counts = torch.tensor([tokens], dtype=torch.int32)
        residual_in = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
        pre_mix_in = torch.zeros((tokens, 4), dtype=torch.float32)

        # 1. Stage-split schedule (engram_side_defer_collective=True, side_task=None).
        l0_split = _build_l0_for_trace(eng_split, defer_collective=True)

        def _trace_split():
            meta = SimpleNamespace(token_ids=token_ids, live_counts=live_counts)
            anchor = torch.empty((tokens,), dtype=torch.int32)
            _op_publish(token_ids, anchor)
            prelaunched = eng_split.start_stage1(anchor, meta, tokens=tokens) if hoisted else None
            handoff: list[torch.Tensor] = []
            incoming, _, _, _, _ = l0_split._run(
                (residual_in,),
                pre_mix_in,
                meta,
                SimpleNamespace(angles=None, position=None),
                (None, None, None),
                engram_handoff=handoff,
                prelaunched_engram_side=prelaunched,
            )
            mixed = torch.empty_like(incoming[0])
            _op_l1_mix(incoming[0], handoff[0], mixed)
            return mixed

        names, adj = _trace_storage_dag(_trace_split)
        idx_launch = names.index("flare::side_stream_launch")
        idx_join = names.index("flare::side_stream_join")
        idx_attn_ar = names.index("flare::test_l1_engram_l0_attn_ar")
        idx_moe = names.index("flare::test_l1_engram_l0_moe")
        idx_mlp_ar = names.index("flare::test_l1_engram_l0_mlp_ar")
        idx_post = names.index("flare::test_l1_engram_l0_post")
        idx_stage2_ar = names.index("flare::pcie_all_reduce_dep")
        idx_l1_mix = names.index("flare::test_l1_engram_l1_mix")

        # Stage 1 runs concurrently with L0 Attention AR, L0 MoE, L0 MoE AR, and L0 post.
        assert not _has_dep_path(adj, idx_launch, idx_attn_ar)
        assert not _has_dep_path(adj, idx_launch, idx_moe)
        assert not _has_dep_path(adj, idx_launch, idx_mlp_ar)
        assert not _has_dep_path(adj, idx_join, idx_attn_ar)
        assert not _has_dep_path(adj, idx_join, idx_moe)
        assert not _has_dep_path(adj, idx_join, idx_mlp_ar)

        # Stage 1 join is strictly pinned after L0 Attention AR, L0 MoE, L0 MoE AR, and L0 post.
        assert _has_dep_path(adj, idx_launch, idx_join)
        assert _has_dep_path(adj, idx_attn_ar, idx_join)
        assert _has_dep_path(adj, idx_moe, idx_join)
        assert _has_dep_path(adj, idx_mlp_ar, idx_join)
        assert _has_dep_path(adj, idx_post, idx_join)

        # Stage 2 collective is strictly serialized after Stage 1 join and L0 MoE AR, and before L1 EngramMix.
        assert _has_dep_path(adj, idx_join, idx_stage2_ar)
        assert _has_dep_path(adj, idx_attn_ar, idx_stage2_ar)
        assert _has_dep_path(adj, idx_mlp_ar, idx_stage2_ar)
        assert _has_dep_path(adj, idx_post, idx_stage2_ar)
        assert _has_dep_path(adj, idx_stage2_ar, idx_l1_mix)
        assert _has_dep_path(adj, idx_post, idx_l1_mix)

        # 2. Contrast check: unsplit schedule (engram_side_defer_collective=False) blocks L0 Attn AR behind join.
        l0_unsplit = _build_l0_for_trace(eng_unsplit, defer_collective=False)

        def _trace_unsplit():
            meta = SimpleNamespace(token_ids=token_ids, live_counts=live_counts)
            anchor = torch.empty((tokens,), dtype=torch.int32)
            _op_publish(token_ids, anchor)
            prelaunched = eng_unsplit.start_side(anchor, meta, tokens=tokens) if hoisted else None
            handoff: list[torch.Tensor] = []
            incoming, _, _, _, _ = l0_unsplit._run(
                (residual_in,),
                pre_mix_in,
                meta,
                SimpleNamespace(angles=None, position=None),
                (None, None, None),
                engram_handoff=handoff,
                prelaunched_engram_side=prelaunched,
            )
            mixed = torch.empty_like(incoming[0])
            _op_l1_mix(incoming[0], handoff[0], mixed)
            return mixed

        u_names, u_adj = _trace_storage_dag(_trace_unsplit)
        u_join = u_names.index("flare::side_stream_join")
        u_attn_ar = u_names.index("flare::test_l1_engram_l0_attn_ar")
        assert "flare::pcie_all_reduce_dep" not in u_names
        assert _has_dep_path(u_adj, u_join, u_attn_ar)
    finally:
        side_streams._TASKS.pop(task_handle, None)


def test_lowered_storage_dag_multi_chunk_verify_reduce_partial():
    """Verify multi-chunk PreparedChunkedAllReduce (512-token verify regime) chains strictly after L0 post."""
    tokens = 512
    task_handle = 999_811
    side_task = _make_fake_side_task(task_handle)
    side_streams._TASKS[task_handle] = side_task
    try:
        eng_mc = _make_trace_engram(tokens, side_task, stage1_only=True, reduce_handle=999_812, num_chunks=4)
        token_ids = torch.zeros((tokens,), dtype=torch.int64)
        live_counts = torch.tensor([tokens], dtype=torch.int32)
        residual_in = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)

        def _trace_multi_chunk():
            meta = SimpleNamespace(token_ids=token_ids, live_counts=live_counts)
            anchor = torch.empty((tokens,), dtype=torch.int32)
            _op_publish(token_ids, anchor)
            pending = eng_mc.start_stage1(anchor, meta, tokens=tokens)
            # Simulated Layer 0 MLP AR + post producing incoming[0].
            mlp_out = torch.empty((tokens, 5120), dtype=torch.bfloat16)
            _op_l0_mlp_ar(residual_in[:, 0, :], residual_in[:, 1, :], mlp_out)
            post_out = torch.empty_like(residual_in)
            _op_l0_post(mlp_out, residual_in, post_out)
            partial = eng_mc.finish_stage1(pending, post_out)
            projected = eng_mc.reduce_partial(partial, dependencies=(post_out,))
            assert projected.shape == (tokens, 25600)
            mixed = torch.empty_like(post_out)
            _op_l1_mix(post_out, projected, mixed)
            return mixed

        names, adj = _trace_storage_dag(_trace_multi_chunk)
        idx_launch = names.index("flare::side_stream_launch")
        idx_join = names.index("flare::side_stream_join")
        idx_mlp_ar = names.index("flare::test_l1_engram_l0_mlp_ar")
        idx_post = names.index("flare::test_l1_engram_l0_post")
        idx_l1_mix = names.index("flare::test_l1_engram_l1_mix")
        ar_indices = [i for i, n in enumerate(names) if n == "flare::pcie_all_reduce_dep"]
        assert len(ar_indices) == 4

        # Stage 1 overlaps Layer 0 MLP AR and post.
        assert not _has_dep_path(adj, idx_launch, idx_mlp_ar)
        assert not _has_dep_path(adj, idx_join, idx_mlp_ar)
        assert _has_dep_path(adj, idx_mlp_ar, idx_join)
        assert _has_dep_path(adj, idx_post, idx_join)

        # All 4 Stage 2 reduction chunks execute in strict order after join and post, before L1 EngramMix.
        assert _has_dep_path(adj, idx_join, ar_indices[0])
        assert _has_dep_path(adj, idx_mlp_ar, ar_indices[0])
        for prev_ar, next_ar in zip(ar_indices, ar_indices[1:], strict=False):
            assert _has_dep_path(adj, prev_ar, next_ar)
        assert _has_dep_path(adj, ar_indices[-1], idx_l1_mix)
    finally:
        side_streams._TASKS.pop(task_handle, None)


@pytest.mark.parametrize("defer_collective", [True, False])
def test_staged_prologue_and_signature_respect_engram_side_defer_collective(defer_collective):
    calls: list[str] = []

    class _FakeEngram:
        use_all_gather = False
        use_all_to_all = False
        direct_local = True
        ag_is_dcp = False
        use_projection_gather = False
        projection_half = None
        has_stream_dual_block_projection = False
        has_packed_stream_block_projection = False
        has_packed_stream_k6144_prequant = False
        has_stream_dual_k6144 = False
        has_stream_dual_k6144_seg = False
        use_engram_quad_quant = False
        supports_fused_post_mix_half = False
        proj_stream_k = 1

        def start_stage1(self, anchor, metadata, *, tokens=None):
            calls.append(f"start_stage1:{tokens}")
            return ("stage1", anchor)

        def start_side(self, anchor, metadata, *, tokens=None):
            calls.append(f"start_side:{tokens}")
            return ("side", anchor)

    eng = _FakeEngram()
    seen_prelaunched = []

    def _l0_call(incoming, pre_mix, metadata, indices, selection, **kw):
        seen_prelaunched.append(kw.get("prelaunched_engram_side"))
        kw["engram_handoff"].append(torch.zeros((2, 25600), dtype=torch.bfloat16))
        return incoming, pre_mix, None, selection

    layer0 = SimpleNamespace(
        boundary=None,
        row_shard_dma=False,
        row_shard_roce=False,
        pipelined_attn=None,
        engram=None,
        engram_side=eng,
        engram_side_consumer=1,
        engram_side_defer_collective=defer_collective,
        engram_side_stage1=None,
        engram_side_stage2=None,
        has_image_mask=False,
        __call__=_l0_call,
    )
    # Make layer0 callable via a tiny wrapper class so layer0(...) invokes _l0_call.
    class _CallableL0:
        def __init__(self, ns):
            self.__dict__.update(ns.__dict__)

        def __call__(self, *args, **kwargs):
            return _l0_call(*args, **kwargs)

    l0 = _CallableL0(layer0)
    l0_other = _CallableL0(SimpleNamespace(**{**layer0.__dict__, "engram_side_defer_collective": not defer_collective}))
    sig_a = _layer_structural_signature(l0, in_mode="single", out_mode="single")
    sig_b = _layer_structural_signature(l0_other, in_mode="single", out_mode="single")
    assert sig_a != sig_b

    class _FakeTableRequests:
        def __call__(self, meta):
            return torch.zeros((2, 4), dtype=torch.int64)

        def release_anchor(self):
            return anchor

    anchor = torch.zeros((2,), dtype=torch.int32)
    decoder = SimpleNamespace(
        mode="decode",
        hoist_decode_l1_engram=True,
        defer_l15_engram_publish=False,
        layers=[l0],
        weights=SimpleNamespace(steering=None),
        table_requests=_FakeTableRequests(),
        _host_rows_task=None,
        host_rows=None,
        row_shard_dma=False,
        row_shard_roce=False,
        _offload_runtime=None,
        embedding=lambda ids: torch.zeros((2, 4, 8), dtype=torch.bfloat16),
        _embed_incoming=lambda meta, **kw: (
            (torch.zeros((2, 4, 8), dtype=torch.bfloat16),),
            torch.zeros((2, 4), dtype=torch.float32),
            None,
        ),
        window_metadata=lambda meta, **kw: SimpleNamespace(image_mask=None, pre_mix=None, window_lengths=None),
        allocate_staging=lambda dev: None,
        _mma_pads=None,
        mma_pad_layouts=(),
        aux_layers=(),
        concatenated_feedback=False,
        fused_feedback=False,
    )
    meta = SimpleNamespace(
        token_ids=torch.zeros((2,), dtype=torch.int64),
        positions=torch.zeros((2,), dtype=torch.int32),
        live_counts=torch.tensor([2], dtype=torch.int32),
        steering_scale=None,
    )
    carry_layout = _CarryLayout(
        tokens=2,
        hidden=8,
        has_mhc4=False,
        has_deferred5=False,
        qkv_dense_layout=None,
        device=torch.device("cpu"),
    )
    out = _run_decoder_prologue_and_l0(
        decoder,
        meta,
        carry_layout=carry_layout,
        l0_out_mode="single",
        s1_prod_to_cons={},
        proj_prod_to_cons={0: 1},
        consumer_engram={1: eng},
        verify_r2_comp_layers=(),
        has_selection=False,
        has_candidates=False,
        candidate_width=0,
        has_aux=False,
    )
    expected_call = "start_stage1:2" if defer_collective else "start_side:2"
    assert calls == [expected_call]
    assert seen_prelaunched == [("stage1" if defer_collective else "side", anchor)]
    eng_proj_by_cons = out[-1]
    assert 1 in eng_proj_by_cons and eng_proj_by_cons[1].shape == (2, 25600)


@pytest.mark.parametrize("defer_collective", [True, False])
def test_prepared_decoder_hoist_dispatches_stage1_when_deferred(defer_collective):
    calls: list[str] = []
    seen_prelaunched = []

    class _FakeEngram:
        def start_stage1(self, anchor, metadata, *, tokens=None):
            calls.append(f"start_stage1:{tokens}")
            return ("stage1", anchor)

        def start_side(self, anchor, metadata, *, tokens=None):
            calls.append(f"start_side:{tokens}")
            return ("side", anchor)

    class _StopAfterL0(RuntimeError):
        pass

    class _ProbeL0:
        boundary = None
        row_shard_dma = False
        row_shard_roce = False
        pipelined_attn = None
        engram = None
        engram_side = _FakeEngram()
        engram_side_consumer = 1
        engram_side_defer_collective = defer_collective
        engram_side_stage1 = None
        engram_side_stage2 = None
        has_image_mask = False

        def __call__(self, *args, **kw):
            seen_prelaunched.append(kw.get("prelaunched_engram_side"))
            raise _StopAfterL0()

    class _FakeTableRequests:
        def __call__(self, meta):
            return torch.zeros((2, 4), dtype=torch.int64)

        def release_anchor(self):
            return anchor

    anchor = torch.zeros((2,), dtype=torch.int32)
    dec = object.__new__(PreparedDecoder)
    dec.mode = "decode"
    dec.hoist_decode_l1_engram = True
    dec.defer_l15_engram_publish = False
    dec.layers = [_ProbeL0()]
    dec.weights = SimpleNamespace(steering=None, config=SimpleNamespace(decoder_start=None))
    dec.table_requests = _FakeTableRequests()
    dec._host_rows_task = None
    dec.host_rows = None
    dec.row_shard_dma = False
    dec.row_shard_roce = False
    dec._offload_runtime = None
    dec.weight_gather = None
    dec.packing = None
    dec.encoder_only = False
    dec.dfly2_indices = False
    dec.concatenated_feedback = False
    dec.aux_layers = ()
    dec.auxiliary_shape = (2, 0)
    dec.auxiliary_dtype = torch.bfloat16
    dec.engram_consumers = {}
    dec.engram_overlaps = {}
    dec.ffn_engram_overlaps = {}
    dec.engram_projects = {}
    dec._mma_pads = None
    dec.mma_pad_layouts = ()
    dec.allocate_staging = lambda dev: None
    dec.window_metadata = lambda meta, **kw: SimpleNamespace(image_mask=None, pre_mix=None, window_lengths=None)
    dec._embed_incoming = lambda meta, **kw: (
        (torch.zeros((2, 4, 8), dtype=torch.bfloat16),),
        torch.zeros((2, 4), dtype=torch.float32),
        None,
    )
    meta = SimpleNamespace(
        token_ids=torch.zeros((2,), dtype=torch.int64),
        positions=torch.zeros((2,), dtype=torch.int32),
        live_counts=torch.tensor([2], dtype=torch.int32),
        steering_scale=None,
    )
    with pytest.raises(_StopAfterL0):
        dec(meta)

    expected_call = "start_stage1:2" if defer_collective else "start_side:2"
    assert calls == [expected_call]
    assert seen_prelaunched == [("stage1" if defer_collective else "side", anchor)]
