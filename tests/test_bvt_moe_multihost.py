# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for multi-host RemoteSource BVT shard detection, sizing, and streaming."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components import bvt_moe
from ignition.preparation import checkpoint_source


class _FakeRemoteSource:
    """In-memory stand-in for ignition's RemoteSource on metadata-only peer ranks."""

    def __init__(self, snapshot: Path, shard_payloads: dict[str, bytes]) -> None:
        self.snapshot = snapshot.resolve()
        self._payloads = dict(shard_payloads)
        self.files: dict[str, dict[str, int]] = {}
        self.read_calls: list[tuple[str, int, int]] = []
        for rel_name, blob in shard_payloads.items():
            hdr_len = struct.unpack("<Q", blob[:8])[0]
            self.files[rel_name] = {
                "bytes": len(blob),
                "header_bytes": 8 + int(hdr_len),
            }

    def name(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.snapshot).as_posix()

    def read(self, name: str, offset: int, width: int, rows: int = 1, stride: int = 0) -> bytes:
        assert rows == 1 and stride == 0
        self.read_calls.append((name, offset, width))
        blob = self._payloads[name]
        return blob[offset : offset + width]


def _make_bvt_shard_bytes(
    tmp_path: Path,
    *,
    layer: int,
    rank: int,
    tp_degree: int = 4,
    num_experts: int = 2,
    hidden: int = 128,
    inter: int = 256,
) -> tuple[bytes, dict[str, str], dict[str, torch.Tensor]]:
    prefix = f"model.language_model.layers.{layer}.mlp.bvt_tp{tp_degree}_r{rank}"
    # R200 (rate_id=1) -> 512 B/SB; gated W1 has 2 planes * (inter//32) * (hidden//64) SBs per expert.
    sb_bytes = 512
    w1_exp_bytes = 2 * (inter // 32) * (hidden // 64) * sb_bytes
    w2_exp_bytes = (hidden // 32) * (inter // 64) * sb_bytes
    raw = {
        "w1_codes": torch.randint(0, 256, (num_experts * w1_exp_bytes,), dtype=torch.uint8),
        "w1_expert_offsets": torch.tensor([e * w1_exp_bytes for e in range(num_experts)], dtype=torch.int64),
        "w1_expert_rates": torch.full((num_experts,), 1, dtype=torch.uint8),
        "w1_row_scales": torch.randn((num_experts, 2 * inter), dtype=torch.float16),
        "w2_codes": torch.randint(0, 256, (num_experts * w2_exp_bytes,), dtype=torch.uint8),
        "w2_expert_offsets": torch.tensor([e * w2_exp_bytes for e in range(num_experts)], dtype=torch.int64),
        "w2_expert_rates": torch.full((num_experts,), 1, dtype=torch.uint8),
        "w2_row_scales": torch.randn((num_experts, hidden), dtype=torch.float16),
        "codebook_lut_u16": torch.arange(4096, dtype=torch.int32).to(torch.uint16),
    }
    key_mapping = {k: f"{prefix}.{k}" for k in raw}
    shard_file = tmp_path / f"_tmp_l{layer}_r{rank}.safetensors"
    save_file({key_mapping[k]: v for k, v in raw.items()}, str(shard_file))
    blob = shard_file.read_bytes()
    shard_file.unlink()
    return blob, key_mapping, raw


def _write_remote_bvt_metadata(
    tmp_path: Path,
    *,
    layers: tuple[int, ...] = (3,),
    tp_degree: int = 2,
    num_experts: int = 2,
    hidden: int = 128,
    inter: int = 256,
    omit_remote_shard: tuple[int, int] | None = None,
) -> tuple[Path, _FakeRemoteSource, dict[tuple[int, int], dict[str, torch.Tensor]]]:
    peer_dir = tmp_path / "peer_metadata_only"
    peer_dir.mkdir(parents=True, exist_ok=True)
    shards_manifest = []
    payloads: dict[str, bytes] = {}
    expected_tensors: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    for layer in layers:
        for rank in range(tp_degree):
            fname = f"bvt_layer_{layer:02d}_r{rank}.safetensors"
            blob, km, raw = _make_bvt_shard_bytes(
                tmp_path,
                layer=layer,
                rank=rank,
                tp_degree=tp_degree,
                num_experts=num_experts,
                hidden=hidden,
                inter=inter,
            )
            if omit_remote_shard != (layer, rank):
                payloads[fname] = blob
            expected_tensors[(layer, rank)] = raw
            shards_manifest.append(
                {
                    "layer": layer,
                    "rank": rank,
                    "file": fname,
                    "key_mapping": km,
                    "meta": {
                        "codec_contract": "bvt_pair_e4m3_v1",
                        "tile_layout": "hyb_n32k64",
                        "sign_xor_mode": "hash_msb_d2",
                        "gated": True,
                        "activation": "silu",
                        "apply_h128_in": True,
                        "apply_h128_mid": True,
                        "w2_output_h512_fused": False,
                        "num_experts": num_experts,
                        "hidden_in": hidden,
                        "intermediate": inter,
                    },
                }
            )
    (peer_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "bvt",
                    "codec_contract": "bvt_pair_e4m3_v1",
                    "format": "bvt_v33_pair8k",
                    "codebook": "e4m3_pair8k",
                    "tp_degree": tp_degree,
                    "tile_layout": "hyb_n32k64",
                    "sign_xor_mode": "hash_msb_d2",
                    "rate_ids": [0, 1, 3, 5, 6, 7],
                    "rate_k_step": [3, 4, 5, 6, 7, 8],
                    "rate_s_bits": [11, 11, 11, 10, 9, 8],
                    "bvt_manifest": "bvt_manifest.json",
                }
            }
        ),
        encoding="utf-8",
    )
    (peer_dir / "bvt_manifest.json").write_text(
        json.dumps(
            {
                "schema": "bvt_hf_standalone_v1",
                "codec_contract": "bvt_pair_e4m3_v1",
                "format": "bvt_v33_pair8k",
                "codebook": "e4m3_pair8k",
                "tp_degree": tp_degree,
                "shards": shards_manifest,
            }
        ),
        encoding="utf-8",
    )
    remote = _FakeRemoteSource(peer_dir, payloads)
    return peer_dir, remote, expected_tensors


def test_remote_bvt_detect_estimate_and_chunked_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    peer_dir, remote, expected = _write_remote_bvt_metadata(tmp_path)
    # Force multi-chunk remote streaming on small test tensors.
    monkeypatch.setattr(checkpoint_source, "BLOCK_BYTES", 4096)
    token = checkpoint_source._OWNER.set(remote)
    try:
        # Confirm no local safetensors files exist in the peer metadata directory.
        assert list(peer_dir.glob("*.safetensors")) == []

        src = bvt_moe.detect_bvt_checkpoint(peer_dir, expected_layers=(3,), world_size=2)
        assert src is not None
        assert src.tp_degree == 2
        assert src.layers == (3,)

        # Split factor 1 size matches remote shard file size; split factor 2 reads remote header sizes.
        size_tp2 = bvt_moe.estimate_bvt_rank_bytes(src, rank=1, world_size=2)
        assert size_tp2 == remote.files["bvt_layer_03_r1.safetensors"]["bytes"]
        size_tp4 = bvt_moe.estimate_bvt_rank_bytes(src, rank=3, world_size=4)
        assert 0 < size_tp4 < size_tp2

        # Stream every tensor (including U16 LUT, I64 offsets, F16 scales, U8 codes) bit-exactly.
        entry = src.require_shard(3, 1)
        with bvt_moe._open_bvt_shard(peer_dir / entry.file) as fh:
            for raw_k, hf_k in entry.key_mapping.items():
                got = fh.get_tensor(hf_k)
                ref = expected[(3, 1)][raw_k]
                assert got.dtype == ref.dtype
                assert got.shape == ref.shape
                assert torch.equal(got, ref), f"mismatch for {raw_k}"

        # Confirm chunked remote reads were actually issued.
        assert len(remote.read_calls) > 10
    finally:
        checkpoint_source._OWNER.reset(token)


def test_remote_bvt_missing_shard_fails_closed(tmp_path: Path) -> None:
    peer_dir, remote, _ = _write_remote_bvt_metadata(tmp_path, omit_remote_shard=(3, 1))
    token = checkpoint_source._OWNER.set(remote)
    try:
        with pytest.raises(FileNotFoundError, match="remote source is missing safetensors file"):
            bvt_moe.detect_bvt_checkpoint(peer_dir, expected_layers=(3,), world_size=2)
    finally:
        checkpoint_source._OWNER.reset(token)


def test_remote_bvt_load_layer_split_factor_1_and_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    peer_dir, remote, expected = _write_remote_bvt_metadata(tmp_path)
    monkeypatch.setattr(checkpoint_source, "BLOCK_BYTES", 8192)

    captured: list[tuple[dict[str, torch.Tensor], dict[str, str], dict[str, object]]] = []

    class _FakeRuntime:
        persistent_tensors: tuple[str, ...] = ()

        def __init__(self, tensors, meta_str, **kwargs):
            captured.append((dict(tensors), dict(meta_str), dict(kwargs)))

    def _fake_prepare(runtime, meta_str, **kwargs):
        return SimpleNamespace(_impl=SimpleNamespace(representation=None), runtime=runtime, meta=meta_str)

    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt
    import b12x.moe.fused_moe.trellismx_p8 as tp8

    monkeypatch.setattr(bvt33_rt, "Bvt33Pair8kNativeTPMoE", _FakeRuntime)
    monkeypatch.setattr(tp8, "prepare_trellismx_bvt32_experts", _fake_prepare)

    token = checkpoint_source._OWNER.set(remote)
    try:
        src = bvt_moe.detect_bvt_checkpoint(peer_dir)
        assert src is not None

        # Exact TP match (split_factor == 1) on rank 1
        bvt_moe.load_bvt_pair8k_layer(
            src,
            layer=3,
            tp_rank=1,
            world_size=2,
            device=torch.device("cpu"),
            num_experts=2,
            top_k=2,
            hidden_size=128,
            local_intermediate_size=256,
            global_intermediate_size=512,
        )
        t_tp2, meta_tp2, kw_tp2 = captured[-1]
        assert kw_tp2["tp_rank"] == 1 and kw_tp2["world_size"] == 2
        assert meta_tp2["tile_layout"] == "hyb_n32k64"
        for k, ref in expected[(3, 1)].items():
            assert torch.equal(t_tp2[k], ref)

        # Online TP split (split_factor == 2: TP2 -> TP4) on rank 3 (src_rank=1, sub_idx=1)
        bvt_moe.load_bvt_pair8k_layer(
            src,
            layer=3,
            tp_rank=3,
            world_size=4,
            device=torch.device("cpu"),
            num_experts=2,
            top_k=2,
            hidden_size=128,
            local_intermediate_size=128,
            global_intermediate_size=512,
        )
        t_tp4, _, kw_tp4 = captured[-1]
        assert kw_tp4["tp_rank"] == 3 and kw_tp4["world_size"] == 4
        ref_sliced = bvt_moe.slice_bvt_n32k64_shard(
            expected[(3, 1)],
            split_factor=2,
            sub_idx=1,
            num_experts=2,
            hidden_size=128,
            src_intermediate=256,
            gated=True,
            apply_h128_mid=True,
            sign_xor_mode="hash_msb_d2",
        )
        for k, ref in ref_sliced.items():
            assert torch.equal(t_tp4[k], ref)
    finally:
        checkpoint_source._OWNER.reset(token)
