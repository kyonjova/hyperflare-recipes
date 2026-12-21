# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for shared capture streams and the owners released after their graphs."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import capture
from ignition.preparation.runtime_core import RecordedExportGraph
from hyperflare_recipes.recipes.glm53 import bootstrap as glm_bootstrap
from hyperflare_recipes.recipes.kimi3 import row_reductions
from hyperflare_recipes.recipes.kimi31 import selection_tuning, slot_tuning
from hyperflare_recipes.recipes.kimi31.local_slots import SlotGeometry
from hyperflare_recipes.recipes.qwen38 import bootstrap as qwen_bootstrap


@pytest.fixture
def stream_log(monkeypatch):
    stream, events = object(), []

    def synchronize(device):
        # A holdout barrier must not count as the drain inside the reset reservation.
        key = capture._capture_stream_key(device, stream)
        events.append(("drain" if key in capture._resetting_streams else "sync", device))

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return stream, events


def _siblings(names, device, stream, events):
    recorder = SimpleNamespace(release_template=events.append)
    graphs = {name: RecordedExportGraph(recorder, i, None, ()) for i, name in enumerate(names, 1)}
    for name, graph in graphs.items():
        capture._register_captured_graph(graph, name=name, device=device, stream=stream)
    with pytest.raises(capture._SiblingResetRejected, match="live sibling"):
        next(iter(graphs.values())).reset()
    return graphs


@pytest.mark.parametrize("export", [False, True])
def test_memory_trials_release_the_stream_before_returning_cache_blocks(monkeypatch, stream_log, export):
    stream, events = stream_log
    device = torch.device("cuda:2")
    held = {}

    def capture_trials(forwards, signatures, *, device, stream, **kwargs):
        held.update(_siblings(forwards, device, stream, events))
        return held.copy(), {}

    monkeypatch.setattr(glm_bootstrap, "capture_forwards", capture_trials)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("cache"))
    trials = glm_bootstrap._capture_trial_graphs(
        {"decode": None, "prefill": None}, {}, session=None, device=device, stream=stream,
        graph_pool=None, collective=None, coordinator=None, progress=None, core_storage=object() if export else None,
    )
    glm_bootstrap._release_trial_graphs(trials, device=device)
    assert not trials
    assert events == (["cache"] if export else [("drain", device), 1, 2, "cache"])
    assert all(graph.recorded == 0 for graph in held.values())


@pytest.mark.parametrize("captured", [False, True])
def test_failed_preparation_drains_before_closing_owners(stream_log, captured):
    stream, events = stream_log
    device = torch.device("cuda:3")
    graphs = _siblings(("decode", "prefill"), device, stream, events) if captured else {}

    def owner(name):
        return SimpleNamespace(close=lambda: events.append(name))

    qwen_bootstrap._close_failed_preparation(
        graphs, device=device, tiered=owner("tiered"), session=owner("session"),
        grammar_delivery=owner("grammar") if captured else None, export_table=owner("table"),
    )
    if captured:
        assert events == [("drain", device), 1, 2, "tiered", "session", "grammar", "table"]
    else:
        assert events == [("sync", device), "tiered", "session", "table"]


def test_unconfirmed_drain_keeps_graphs_and_owners_live(monkeypatch, stream_log):
    stream, events = stream_log
    device = torch.device("cuda:1")
    graphs = _siblings(("decode", "prefill"), device, stream, events)
    owner = SimpleNamespace(close=lambda: events.append("closed"))

    def fail_drain(device):
        raise RuntimeError("drain failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "synchronize", fail_drain)
        with pytest.raises(RuntimeError, match="drain failed"):
            qwen_bootstrap._close_failed_preparation(
                graphs, device=device, tiered=owner, session=owner, grammar_delivery=owner, export_table=owner,
            )
    assert not events
    capture.reset_captured_graphs(graphs, drain_device=device)
    assert events == [("drain", device), 1, 2]


def _tune(module, monkeypatch):
    session = SimpleNamespace(autotune=True, autotune_effort="default", _tuning_clocks=nullcontext,
                              tune=lambda **kwargs: None)
    coordinator = SimpleNamespace(ranks=(0, 1), barrier=lambda *args: None)
    device = torch.device("cpu")
    if module is row_reductions:
        geometry = module.RowGeometry(3584, rows=1)
        owner = SimpleNamespace(device=device, rank=0, world_size=2)
        choice = SimpleNamespace(spec=geometry, layout=SimpleNamespace(owner=owner), control_plan=None)
        registry = module.RowReductionTuning(coordinator, device, 1e-5, None)
        monkeypatch.setattr(registry, "groups", lambda: [((geometry, ()), [choice])])
        return registry.tune(session)

    shards = SimpleNamespace(index=torch.zeros(1, dtype=torch.int64), world=2, rank=0)
    context = SimpleNamespace(coordinator=coordinator, shards=shards, candidates=None, candidate_owners=None)
    registry = selection_tuning.CandidateSelectionTuning(context, None)
    merge = SimpleNamespace(rows=1, alternatives=("replicated", "owner"), implementation="replicated",
                            plans=lambda kind: (), bind=lambda kind: None, functional=lambda **kwargs: None)

    def prepare_merge(indices, scores, positions, rank, output, **kwargs):
        merge.output = output
        return merge

    monkeypatch.setattr(module, "PreparedCandidateSelection", prepare_merge)
    monkeypatch.setattr(module, "trial_session", lambda *args, **kwargs: nullcontext(session))
    if module is selection_tuning:
        registry.register(merge)
        return registry._tune_selections(session)
    local = SimpleNamespace(geometry=SlotGeometry(130, 64, 64, rows=1), plan=object())
    monkeypatch.setattr(module, "PreparedLocalSlots", lambda *args, **kwargs: local)
    monkeypatch.setattr(module, "plan_identity", lambda plan: plan)
    registry.register_slots(local, merge)
    return module._run_local_slots(registry, session, device, coordinator)


@pytest.mark.parametrize("module", [row_reductions, selection_tuning, slot_tuning], ids=["rows", "selection", "slots"])
@pytest.mark.parametrize("failure", [None, "capture", "race"])
def test_tuning_releases_siblings_before_retiring_forwards(monkeypatch, stream_log, module, failure):
    _, events = stream_log
    held = {}
    error = RuntimeError(f"failed {failure}")

    class Compiled:
        def __init__(self, forward):
            if module is row_reductions:
                self.outputs = (forward.out,)
            elif module is selection_tuning:
                self.outputs = (forward.selection.output,)
            else:
                self.outputs = forward.output

        def __call__(self):
            for tensor in self.outputs:
                tensor.zero_()

        def retire_after_capture(self):
            assert all(graph.recorded == 0 for graph in held.values())
            events.append("retire")

    def capture_trials(forwards, signatures, *, device, stream, **kwargs):
        if failure == "capture":
            raise error
        held.update(_siblings(forwards, device, stream, events))
        return held.copy(), {name: Compiled(forward) for name, forward in forwards.items()}

    def race(candidates, *, default, **kwargs):
        if failure == "race":
            raise error
        return {"implementation": default}

    monkeypatch.setattr(module, "capture_forwards", capture_trials)
    monkeypatch.setattr(module, "composition_race_session", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(module, "race_compositions", race)
    if failure:
        with pytest.raises(RuntimeError) as raised:
            _tune(module, monkeypatch)
        assert raised.value is error
    else:
        expected = {row_reductions: "separate", selection_tuning: "replicated", slot_tuning: "global"}
        assert _tune(module, monkeypatch)[0]["implementation"] == expected[module]
    if failure == "capture":
        assert events == []
    else:
        teardown = [event for event in events if event != ("sync", torch.device("cpu"))]
        assert teardown == [("drain", torch.device("cpu")), 1, 2, "retire", "retire"]


def _loop_reset_lines(tree):
    aliases = {node.asname or node.name for node in ast.walk(tree)
               if isinstance(node, ast.alias) and node.name == "capture_forwards"}
    aliases.add("capture_forwards")
    if not any(isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Name) and node.func.id in aliases
        or isinstance(node.func, ast.Attribute) and node.func.attr == "capture_forwards"
    ) for node in ast.walk(tree)):
        return
    for loop in ast.walk(tree):
        match loop:
            case ast.For(target=ast.Name(id=target)):
                pass
            case ast.For(target=ast.Tuple(elts=[_, ast.Name(id=target)]), iter=ast.Call()):
                pass
            case _:
                continue
        for node in ast.walk(loop):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "reset":
                continue
            receiver = node.func.value
            if isinstance(receiver, ast.Subscript):
                receiver = receiver.slice
            if isinstance(receiver, ast.Name) and receiver.id == target:
                yield node.lineno


def test_reset_guard_distinguishes_loop_members_from_per_tactic_graphs():
    tree = ast.parse("""\
trials, compiled = capture_forwards(forwards, signatures)
for graph in trials.values():
    graph.reset()
for _, sibling in trials.items():
    sibling.reset()
for name in trials:
    trials[name].reset()
for tactic in tactics:
    graph = torch.cuda.CUDAGraph()
    graph.reset()
""")
    assert list(_loop_reset_lines(tree)) == [3, 5, 7]


def test_capture_modules_do_not_reset_graphs_in_a_loop():
    root = Path(__file__).resolve().parents[2] / "hyperflare_recipes"
    violations = []
    for path in root.rglob("*.py"):
        source = path.read_bytes()
        if b"capture_forwards" not in source or b"reset" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        violations.extend(f"{path.relative_to(root)}:{line}" for line in _loop_reset_lines(tree))
    assert violations == []
