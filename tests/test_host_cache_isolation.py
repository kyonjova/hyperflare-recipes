# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for qualify/host_cache_isolation.py repeat isolation, eviction fallback, and pass checks."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from qualify import host_cache_isolation as iso


def _ok_run(within: bool = True, host_verified: bool = True, decode_errors: int = 0) -> dict:
    return {
        "baseline": {"decode": {"errors": decode_errors}, "prefill": {"errors": 0}},
        "offload": {
            "decode": {"errors": 0},
            "prefill": {"errors": 0},
            "inbound": {"errors": 0, "host_hits": 1 if host_verified else 0, "host_restore_verified": host_verified},
        },
        "comparison": [{"metric": "decode round p50 (us)", "baseline": 100.0, "offload": 100.5, "change": 0.005, "within_2_percent": within}],
    }


def test_runs_passed_checks_every_repeat_errors_and_host_restore():
    assert iso.runs_passed([_ok_run(), _ok_run()])
    assert not iso.runs_passed([])
    # Earlier repeat failing must not be masked by a passing final repeat.
    assert not iso.runs_passed([_ok_run(within=False), _ok_run(within=True)])
    # Zero host hits in inbound restore fails even if latency metrics pass.
    assert not iso.runs_passed([_ok_run(host_verified=False)])
    # Request errors fail even if percentiles pass.
    assert not iso.runs_passed([_ok_run(decode_errors=1)])


def test_main_uses_distinct_nonce_per_repeat_and_same_nonce_within_repeat(tmp_path, monkeypatch):
    seen: list[tuple[str, str]] = []

    def fake_measure(args, label: str, extra: list[str]) -> dict:
        seen.append((label, args.nonce))
        data = {
            "decode": {
                "round_p50_us": 100.0,
                "round_p99_us": 200.0,
                "ttft_p50_ms": 50.0,
                "ttft_p99_ms": 80.0,
                "tokens_per_second": 100.0,
                "errors": 0,
                "host_stored": 10,
                "host_bytes_out": 1024,
                "host_store_skipped": 0,
            },
            "prefill": {"prefill_tokens_per_second_median": 1000.0, "errors": 0},
        }
        if label.startswith("offload"):
            data["inbound"] = {
                "prompt_tokens": 32000,
                "cold_ttft_ms": 1000.0,
                "gpu_hit_ttft_ms": 10.0,
                "host_restore_ttft_ms": 100.0,
                "errors": 0,
                "host_hits": 1,
                "host_restore_verified": True,
                "host_inbound_bytes_per_second": 1e9,
            }
        return data

    monkeypatch.setattr(iso, "measure", fake_measure)
    monkeypatch.setattr(
        "sys.argv",
        [
            "host_cache_isolation.py",
            "--core",
            str(tmp_path / "core"),
            "--artifacts",
            str(tmp_path / "out"),
            "--disk",
            str(tmp_path / "disk"),
            "--repeat",
            "2",
        ],
    )
    rc = iso.main()
    assert rc == 0
    assert [label for label, _ in seen] == ["baseline-0", "offload-0", "baseline-1", "offload-1"]
    assert seen[0][1] == seen[1][1]
    assert seen[2][1] == seen[3][1]
    assert seen[0][1] != seen[2][1]
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["runs"][0]["nonce"] != report["runs"][1]["nonce"]


def test_inbound_latency_escalates_to_long_fillers_when_short_fillers_do_not_evict(tmp_path, monkeypatch):
    prompts_sent: list[str] = []
    state = {"hits": 0, "bytes_in": 0, "long_seen": 0}

    def fake_stream(base_url, request, timeout):
        content = request["messages"][0]["content"]
        prompts_sent.append(content)
        if "-evict-long-" in content:
            state["long_seen"] += 1
        elif state["long_seen"] >= 1 and "Filler " not in content:
            # Target prompt probed after long filler triggers a genuine host restore.
            state["hits"] += 1
            state["bytes_in"] += 65536
        return {
            "usage": {"prompt_tokens": 32000},
            "reused": 32000,
            "errors": [],
            "core_ns": [150_000_000],
            "performance": {"ingress_ns": 50_000_000},
        }

    def fake_wait_quiescent(run, name, timeout):
        return {
            "flare_snapshot_capacity": 2,
            "flare_host_cache_hits_total": state["hits"],
            "flare_host_cache_bytes_in_total": state["bytes_in"],
            "flare_host_cache_inbound_bytes_per_second": 1e9,
        }

    monkeypatch.setattr(iso, "stream", fake_stream)
    monkeypatch.setattr(iso, "wait_quiescent", fake_wait_quiescent)
    monkeypatch.setattr(iso, "resource_totals", lambda m: {"snapshots": int(m["flare_snapshot_capacity"])})

    args = SimpleNamespace(nonce="abc123", prefill_sentences=4, timeout=30, artifacts=tmp_path)
    server = SimpleNamespace(url="http://127.0.0.1:8061")
    summary = iso.inbound_latency(server, None, "test-model", args, "offload")
    assert summary["host_hits"] == 1
    assert summary["host_restore_verified"] is True
    assert summary["eviction_long_fillers"] == 1
    assert summary["host_bytes_in"] == 65536
    assert any("-evict-long-0" in p for p in prompts_sent)
