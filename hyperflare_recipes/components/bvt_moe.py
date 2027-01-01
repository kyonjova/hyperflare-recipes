# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared, fail-closed standalone Hugging Face BVT (PAIR8K / HYB-E4M3) MoE checkpoint loader.

Auto-detects checkpoints declaring ``quantization_config.quant_method == "bvt"``
with a companion ``bvt_manifest.json`` and loads per-rank Pure-CuTeDSL BVT v3.3 / v4.1
routed MoE layers directly into ``CoreStorage`` without unpacking or environment-variable
toggles. Supports fail-closed, bit-exact online TP-splitting
(``world_size = S * tp_degree``, ``S >= 1``) for ``tile_layout == "hyb_n32k64"``.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

__all__ = [
    "BvtCheckpointSource",
    "BvtLayerShardEntry",
    "detect_bvt_checkpoint",
    "estimate_bvt_rank_bytes",
    "load_bvt_pair8k_layer",
    "slice_bvt_n32k64_shard",
]

_SUPPORTED_CODEC_CONTRACTS = frozenset({"bvt_pair_e4m3_v1"})
_SUPPORTED_PAIR8K_FORMATS = frozenset({"bvt_v33_pair8k", "bvt_v4_n32k64"})
_SUPPORTED_PAIR8K_CODEBOOKS = frozenset({"e4m3_pair8k", "hyb_e4m3"})
_REQUIRED_SHARD_TENSORS = (
    "w1_codes",
    "w1_expert_offsets",
    "w1_expert_rates",
    "w1_row_scales",
    "w2_codes",
    "w2_expert_offsets",
    "w2_expert_rates",
    "w2_row_scales",
)
_ALLOWED_LUT_TENSOR_KEYS = frozenset(
    {
        "codebook_lut_u16",
        "pair8k_lut_u16",
        "codebook_lut_u8",
        "pair8k_lut_u8",
    }
)
_SHARDED_TENSOR_KEYS = frozenset({"w1_codes", "w2_codes", "w1_row_scales"})
_N32K64_RATE_SB_BYTES: dict[int, int] = {
    0: 384,   # R150 (k_step=3)
    1: 512,   # R200 (k_step=4)
    3: 640,   # R250 (k_step=5)
    5: 768,   # R300 (k_step=6)
    6: 896,   # R350 (k_step=7)
    7: 1024,  # R400 (k_step=8)
    8: 1280,  # R500_DUAL2 (R250 + R250)
    12: 1152, # R450_DUAL2 (R250 + R200)
}
_N32K64_DUAL2_RATE_IDS = frozenset({8, 12})


_TOP_LEVEL_META_KEYS = (
    "gated",
    "activation",
    "clamp_scale",
    "apply_h128_in",
    "apply_h128_mid",
    "w2_output_h512_fused",
    "lut",
    "sign_xor_mode",
    "tile_layout",
    "rate_ids",
    "rate_k_step",
    "rate_s_bits",
    "num_experts",
    "hidden_in",
    "intermediate",
)


def _allowed_shard_tensor_keys(meta: dict[str, Any]) -> frozenset[str]:
    allowed = set(_REQUIRED_SHARD_TENSORS) | set(_ALLOWED_LUT_TENSOR_KEYS)
    lut_meta = meta.get("lut")
    if isinstance(lut_meta, dict):
        tname = str(lut_meta.get("tensor_name") or "").strip()
        if tname:
            allowed.add(tname)
    return frozenset(allowed)


def _remote_checkpoint_source(path: Path):
    """Return the active ignition ``RemoteSource`` owning ``path``, or ``None`` for local files."""
    try:
        from ignition.preparation.checkpoint_source import source_for
    except ImportError:
        return None
    return source_for(path)


def _remote_shard_name(remote, path: Path) -> str | None:
    try:
        return str(remote.name(path))
    except (OSError, ValueError):
        return None


def _read_remote_safetensors_header(remote, rel_name: str) -> tuple[dict[str, Any], int]:
    """Read and parse a safetensors JSON header from a multi-host ``RemoteSource``."""
    from ignition.preparation.checkpoint_source import BLOCK_BYTES

    entry = remote.files.get(rel_name)
    if not isinstance(entry, dict) or entry.get("header_bytes") is None:
        raise FileNotFoundError(f"Remote checkpoint source has no safetensors header for {rel_name!r}")
    header_bytes = int(entry["header_bytes"])
    total_bytes = int(entry["bytes"])
    if header_bytes <= 8 or header_bytes > total_bytes:
        raise ValueError(
            f"Invalid remote safetensors header_bytes={header_bytes} (bytes={total_bytes}) for {rel_name!r}"
        )
    buf = bytearray(header_bytes)
    mv = memoryview(buf)
    offset = 0
    while offset < header_bytes:
        want = min(int(BLOCK_BYTES), header_bytes - offset)
        chunk = remote.read(rel_name, offset, want)
        if len(chunk) != want:
            raise OSError(
                f"Short remote header read for {rel_name!r} at offset={offset}: "
                f"expected {want}, got {len(chunk)}"
            )
        mv[offset : offset + want] = chunk
        offset += want
    hdr_len = struct.unpack("<Q", buf[:8])[0]
    if 8 + hdr_len != header_bytes:
        raise ValueError(
            f"Remote safetensors header length mismatch for {rel_name!r}: "
            f"8 + {hdr_len} != {header_bytes}"
        )
    header = json.loads(bytes(buf[8:header_bytes]).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Remote safetensors header for {rel_name!r} is not a JSON object")
    return header, header_bytes


class _RemoteSafetensorsShard:
    """``safe_open``-compatible reader streaming BVT tensors over ignition's ``RemoteSource``."""

    def __init__(self, remote, rel_name: str) -> None:
        self._remote = remote
        self._rel_name = rel_name
        self._header, self._data_base = _read_remote_safetensors_header(remote, rel_name)

    def __enter__(self) -> _RemoteSafetensorsShard:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def get_tensor(self, key: str) -> torch.Tensor:
        from ignition.preparation.checkpoint_source import BLOCK_BYTES, tensor_dtype

        info = self._header.get(key)
        if not isinstance(info, dict):
            raise KeyError(f"Tensor {key!r} not found in remote safetensors shard {self._rel_name!r}")
        dtype = tensor_dtype(str(info["dtype"]))
        shape = tuple(int(dim) for dim in info["shape"])
        start, end = info["data_offsets"]
        nbytes = int(end) - int(start)
        if nbytes < 0:
            raise ValueError(f"Invalid data_offsets {(start, end)!r} for {key!r} in {self._rel_name!r}")
        if nbytes == 0:
            return torch.empty(shape, dtype=dtype, device="cpu")
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        base = self._data_base + int(start)
        written = 0
        while written < nbytes:
            want = min(int(BLOCK_BYTES), nbytes - written)
            chunk = self._remote.read(self._rel_name, base + written, want)
            if len(chunk) != want:
                raise OSError(
                    f"Short remote tensor read for {self._rel_name!r}:{key!r} at byte {written}: "
                    f"expected {want}, got {len(chunk)}"
                )
            mv[written : written + want] = chunk
            written += want
        return torch.frombuffer(buf, dtype=dtype).reshape(shape)


def _open_bvt_shard(shard_path: Path):
    """Open a local BVT safetensors shard or stream from an active ignition ``RemoteSource``."""
    remote = _remote_checkpoint_source(shard_path)
    if remote is not None:
        rel_name = _remote_shard_name(remote, shard_path)
        if rel_name is None or rel_name not in remote.files:
            raise FileNotFoundError(
                f"Remote checkpoint source is missing BVT safetensors shard {shard_path}"
            )
        return _RemoteSafetensorsShard(remote, rel_name)
    if not shard_path.is_file():
        raise FileNotFoundError(f"Missing local BVT safetensors shard {shard_path}")
    return safe_open(str(shard_path), framework="pt", device="cpu")


def _shard_file_size(path: Path) -> int:
    remote = _remote_checkpoint_source(path)
    if remote is not None:
        rel_name = _remote_shard_name(remote, path)
        if rel_name is not None and rel_name in remote.files:
            return int(remote.files[rel_name]["bytes"])
    return path.stat().st_size


def _read_safetensors_tensor_sizes(path: Path) -> dict[str, int] | None:
    """Read exact tensor byte sizes from a safetensors header without touching tensor payloads."""
    try:
        remote = _remote_checkpoint_source(path)
        if remote is not None:
            rel_name = _remote_shard_name(remote, path)
            if rel_name is None or rel_name not in remote.files:
                return None
            header, _ = _read_remote_safetensors_header(remote, rel_name)
        else:
            st_size = path.stat().st_size
            if st_size < 8:
                return None
            with path.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                if hdr_len == 0 or 8 + hdr_len > st_size:
                    return None
                header = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(header, dict):
            return None
        sizes: dict[str, int] = {}
        for name, info in header.items():
            if name == "__metadata__" or not isinstance(info, dict):
                continue
            offsets = info.get("data_offsets")
            if isinstance(offsets, list) and len(offsets) == 2:
                sizes[name] = int(offsets[1]) - int(offsets[0])
        return sizes
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None


@dataclass(frozen=True)
class BvtLayerShardEntry:
    """Validated manifest entry for one ``(layer, rank)`` BVT shard."""

    layer: int
    rank: int
    file: str
    key_mapping: dict[str, str]
    meta: dict[str, Any]


@dataclass(frozen=True)
class BvtCheckpointSource:
    """Validated standalone Hugging Face BVT checkpoint descriptor."""

    root_dir: Path
    codec_contract: str
    format: str
    codebook: str
    tp_degree: int
    layers: tuple[int, ...]
    ranks: tuple[int, ...]
    manifest_sha256: str
    lut_sha256: str
    shards: dict[tuple[int, int], BvtLayerShardEntry]
    manifest_defaults: dict[str, Any] = dataclasses.field(default_factory=dict)

    def resolve_shard_meta(self, entry: BvtLayerShardEntry) -> dict[str, Any]:
        """Merge top-level manifest/config defaults with per-shard overrides."""
        merged = dict(self.manifest_defaults)
        top_lut = merged.get("lut")
        shard_meta = entry.meta
        merged.update(shard_meta)
        shard_lut = shard_meta.get("lut")
        if isinstance(top_lut, dict) and isinstance(shard_lut, dict):
            merged["lut"] = {**top_lut, **shard_lut}
        elif isinstance(top_lut, dict) and "lut" not in shard_meta:
            merged["lut"] = dict(top_lut)
        return merged

    def split_factor_for(self, world_size: int) -> int:
        """Validate ``world_size`` and return online TP split factor ``S = world_size // tp_degree``.

        Supports exact match (``S == 1``) for all BVT layouts and fail-closed, bit-exact
        online TP splitting (``S > 1``) for ``tile_layout == "hyb_n32k64"`` checkpoints
        whose split local intermediate satisfies Hadamard/superblock alignment.
        """
        ws = int(world_size)
        src_tp = int(self.tp_degree)
        if ws <= 0:
            raise ValueError(
                f"Invalid serving world_size={ws} for BVT checkpoint {self.root_dir}"
            )
        if ws < src_tp:
            raise ValueError(
                f"BVT checkpoint {self.root_dir} is pre-sharded for tp_degree={src_tp}, "
                f"which cannot be merged to smaller world_size={ws} "
                "(merging distinct w2_row_scales across source shards is unsupported)"
            )
        if ws % src_tp != 0:
            raise ValueError(
                f"BVT checkpoint {self.root_dir} has tp_degree={src_tp}, "
                f"which does not evenly divide requested world_size={ws}"
            )
        split_factor = ws // src_tp
        if split_factor == 1:
            return 1

        for entry in self.shards.values():
            meta = self.resolve_shard_meta(entry)
            tile_layout = str(meta.get("tile_layout") or "").strip()
            if tile_layout != "hyb_n32k64":
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}, split_factor={split_factor}) for "
                    f"BVT checkpoint {self.root_dir} requires tile_layout='hyb_n32k64'; "
                    f"shard (layer={entry.layer}, rank={entry.rank}) has tile_layout={tile_layout!r}"
                )
            if bool(meta.get("w2_output_h512_fused", False)):
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) is unsupported when "
                    f"w2_output_h512_fused=True (layer={entry.layer}, rank={entry.rank})"
                )
            src_inter_raw = meta.get("intermediate")
            if src_inter_raw is None or int(src_inter_raw) <= 0:
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) requires explicit positive "
                    f"'intermediate' metadata in shard (layer={entry.layer}, rank={entry.rank})"
                )
            src_inter = int(src_inter_raw)
            if src_inter % split_factor != 0:
                raise ValueError(
                    f"Cannot split BVT shard (layer={entry.layer}, rank={entry.rank}) "
                    f"intermediate={src_inter} by split_factor={split_factor} "
                    f"(world_size={ws}, tp_degree={src_tp})"
                )
            sub_inter = src_inter // split_factor
            apply_h128_mid = bool(meta.get("apply_h128_mid", True))
            req_align = 128 if apply_h128_mid else 64
            if sub_inter < 128 or sub_inter > 4096 or (sub_inter % req_align) != 0:
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) yields local intermediate={sub_inter} "
                    f"for shard (layer={entry.layer}, rank={entry.rank}), violating alignment "
                    f"(requires 128 <= I_sub <= 4096 and I_sub % {req_align} == 0 for "
                    f"apply_h128_mid={apply_h128_mid})"
                )
            hidden_raw = meta.get("hidden_in")
            if hidden_raw is not None and (int(hidden_raw) <= 0 or int(hidden_raw) % 64 != 0):
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) requires hidden_in % 64 == 0; "
                    f"got hidden_in={hidden_raw!r} in shard (layer={entry.layer}, rank={entry.rank})"
                )
            allowed_keys = _allowed_shard_tensor_keys(meta)
            extra_keys = sorted(set(entry.key_mapping.keys()) - allowed_keys)
            if extra_keys:
                raise ValueError(
                    f"Online TP splitting ({src_tp} -> {ws}) rejected unexpected tensor keys "
                    f"{extra_keys} in shard (layer={entry.layer}, rank={entry.rank})"
                )
        return split_factor

    def require_tp_degree(self, world_size: int) -> None:
        """Fail closed when serving ``world_size`` is incompatible with this checkpoint."""
        self.split_factor_for(world_size)

    def supports_world_size(self, world_size: int) -> bool:
        """Return whether ``world_size`` is supported (exact or via fail-closed online TP split)."""
        try:
            self.split_factor_for(world_size)
            return True
        except ValueError:
            return False

    def resolve_source_shard(
        self, layer: int, tp_rank: int, world_size: int
    ) -> tuple[BvtLayerShardEntry, int, int]:
        """Map serving ``(layer, tp_rank, world_size)`` to ``(source_entry, split_factor, sub_idx)``."""
        ws = int(world_size)
        rk = int(tp_rank)
        split_factor = self.split_factor_for(ws)
        if not (0 <= rk < ws):
            raise ValueError(
                f"Serving tp_rank={rk} out of range for world_size={ws} "
                f"on BVT checkpoint {self.root_dir}"
            )
        src_rank = rk // split_factor
        sub_idx = rk % split_factor
        return self.require_shard(layer, src_rank), split_factor, sub_idx

    def require_shard(self, layer: int, rank: int) -> BvtLayerShardEntry:
        """Return validated shard entry or raise ``FileNotFoundError`` (zero silent fallback)."""
        key = (int(layer), int(rank))
        entry = self.shards.get(key)
        if entry is None:
            raise FileNotFoundError(
                f"BVT checkpoint {self.root_dir} declares quant_method=bvt but is missing "
                f"routed MoE shard for layer={key[0]}, rank={key[1]} in bvt_manifest.json"
            )
        shard_path = self.root_dir / entry.file
        remote = _remote_checkpoint_source(self.root_dir)
        if remote is not None:
            rel_name = _remote_shard_name(remote, shard_path)
            if rel_name is None or rel_name not in remote.files:
                raise FileNotFoundError(
                    f"BVT checkpoint {self.root_dir} remote source is missing safetensors file "
                    f"{entry.file} for layer={key[0]}, rank={key[1]}"
                )
            return entry
        if not shard_path.is_file():
            raise FileNotFoundError(
                f"BVT checkpoint {self.root_dir} is missing safetensors file {shard_path} "
                f"for layer={key[0]}, rank={key[1]}"
            )
        return entry


def _is_pair8k_manifest(codec_contract: str, fmt: str, codebook: str) -> bool:
    if codec_contract:
        return codec_contract in _SUPPORTED_CODEC_CONTRACTS
    return fmt in _SUPPORTED_PAIR8K_FORMATS or codebook in _SUPPORTED_PAIR8K_CODEBOOKS


def detect_bvt_checkpoint(
    checkpoint_dir: Path | str,
    *,
    expected_layers: tuple[int, ...] | list[int] | None = None,
    world_size: int | None = None,
) -> BvtCheckpointSource | None:
    """Auto-detect and fail-closed validate a standalone HF BVT checkpoint.

    Returns ``None`` only when ``config.json`` does NOT declare ``quant_method == "bvt"``.
    Once ``quant_method == "bvt"`` is declared, any missing manifest, missing shard file,
    unsupported format, or ``tp_degree`` mismatch raises immediately.
    """
    root = Path(checkpoint_dir)
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return None
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qcfg = raw_cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "bvt":
        return None

    manifest_name = str(qcfg.get("bvt_manifest") or "bvt_manifest.json")
    manifest_path = root / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint {root} declares quantization_config.quant_method=bvt "
            f"but is missing {manifest_path}"
        )

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    codec_contract = str(
        manifest.get("codec_contract") or qcfg.get("codec_contract") or ""
    ).strip()
    fmt = str(manifest.get("format") or qcfg.get("format") or "")
    codebook = str(manifest.get("codebook") or qcfg.get("codebook") or "")
    if not _is_pair8k_manifest(codec_contract, fmt, codebook):
        raise ValueError(
            f"Unsupported BVT checkpoint codec_contract={codec_contract!r}, format={fmt!r}, "
            f"codebook={codebook!r} in {manifest_path}; expected codec_contract in "
            f"{sorted(_SUPPORTED_CODEC_CONTRACTS)} or format in {sorted(_SUPPORTED_PAIR8K_FORMATS)}"
        )
    resolved_contract = codec_contract or "bvt_pair_e4m3_v1"

    tp_degree = int(manifest.get("tp_degree") or qcfg.get("tp_degree") or 0)
    if tp_degree <= 0:
        raise ValueError(f"Invalid tp_degree={tp_degree} in {manifest_path}")

    raw_shards = manifest.get("shards")
    if not isinstance(raw_shards, list) or not raw_shards:
        raise FileNotFoundError(f"No shard entries found in {manifest_path}")

    shards: dict[tuple[int, int], BvtLayerShardEntry] = {}
    layers_set: set[int] = set()
    ranks_set: set[int] = set()
    for item in raw_shards:
        li = int(item["layer"])
        rk = int(item["rank"])
        key = (li, rk)
        if key in shards:
            raise ValueError(
                f"Duplicate shard entry for layer={li}, rank={rk} in {manifest_path}"
            )
        km = dict(item.get("key_mapping") or {})
        missing_keys = [k for k in _REQUIRED_SHARD_TENSORS if k not in km]
        if missing_keys:
            raise ValueError(
                f"Shard (layer={li}, rank={rk}) in {manifest_path} is missing required "
                f"key_mapping entries: {missing_keys}"
            )
        entry = BvtLayerShardEntry(
            layer=li,
            rank=rk,
            file=str(item["file"]),
            key_mapping=km,
            meta=dict(item.get("meta") or {}),
        )
        shards[key] = entry
        layers_set.add(li)
        ranks_set.add(rk)

    layers = tuple(sorted(layers_set))
    ranks = tuple(sorted(ranks_set))
    if ranks != tuple(range(tp_degree)):
        raise ValueError(
            f"Incomplete rank set {ranks} for tp_degree={tp_degree} in {manifest_path}"
        )

    manifest_lut = manifest.get("lut") if isinstance(manifest.get("lut"), dict) else {}
    qcfg_lut = qcfg.get("lut") if isinstance(qcfg.get("lut"), dict) else {}
    manifest_defaults: dict[str, Any] = {}
    for key in _TOP_LEVEL_META_KEYS:
        if key == "lut":
            merged_lut = {**qcfg_lut, **manifest_lut}
            if merged_lut:
                manifest_defaults["lut"] = merged_lut
        elif key in manifest and manifest[key] is not None:
            manifest_defaults[key] = manifest[key]
        elif key in qcfg and qcfg[key] is not None:
            manifest_defaults[key] = qcfg[key]
    lut_sha256 = str(
        manifest_lut.get("sha256")
        or qcfg_lut.get("sha256")
        or manifest.get("codebook_lut_sha256")
        or qcfg.get("codebook_lut_sha256")
        or manifest.get("pair8k_lut_sha256")
        or qcfg.get("pair8k_lut_sha256")
        or ""
    )
    source = BvtCheckpointSource(
        root_dir=root,
        codec_contract=resolved_contract,
        format=fmt,
        codebook=codebook,
        tp_degree=tp_degree,
        layers=layers,
        ranks=ranks,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        lut_sha256=lut_sha256,
        shards=shards,
        manifest_defaults=manifest_defaults,
    )
    if world_size is not None:
        source.require_tp_degree(world_size)

    check_layers = (
        tuple(int(li) for li in expected_layers)
        if expected_layers is not None
        else layers
    )
    for li in check_layers:
        for rk in ranks:
            source.require_shard(li, rk)
    return source


def _lut_bytes_from_meta(meta: dict[str, Any], ledger: dict[str, Any] | None = None) -> int:
    if isinstance(ledger, dict) and "lut_bytes" in ledger:
        return int(ledger["lut_bytes"])
    lut_cfg = meta.get("lut") if isinstance(meta.get("lut"), dict) else {}
    lut_entries = int(lut_cfg.get("lut_entries", 4096))
    num_luts = int(lut_cfg.get("num_luts", 1))
    return lut_entries * 2 * num_luts


def estimate_bvt_rank_bytes(
    source: BvtCheckpointSource,
    *,
    rank: int = 0,
    world_size: int | None = None,
) -> int:
    """Return exact total resident byte size of all BVT routed expert tensors on one TP rank.

    When ``world_size`` exceeds ``source.tp_degree`` (online TP splitting by ``S = world_size // tp_degree``),
    sharded tensors (``w1_codes``, ``w2_codes``, ``w1_row_scales``) scale by ``1 / S`` while
    replicated tensors (``w2_row_scales``, per-expert offsets/rates, and codebook LUT) remain un-divided.
    """
    ws = int(source.tp_degree) if world_size is None else int(world_size)
    split_factor = source.split_factor_for(ws)
    rk = int(rank)
    if not (0 <= rk < ws):
        raise ValueError(
            f"rank={rk} out of range for world_size={ws} on BVT checkpoint {source.root_dir}"
        )
    src_rk = rk // split_factor
    total = 0
    for li in source.layers:
        entry = source.require_shard(li, src_rk)
        meta = source.resolve_shard_meta(entry)
        ledger = meta.get("byte_ledger")
        if split_factor == 1:
            if isinstance(ledger, dict) and ledger.get("total_resident_bytes"):
                lut_bytes = _lut_bytes_from_meta(meta, ledger)
                total += int(ledger["total_resident_bytes"]) + lut_bytes
            else:
                total += _shard_file_size(source.root_dir / entry.file)
            continue

        if isinstance(ledger, dict) and ledger.get("total_resident_bytes"):
            lut_bytes = _lut_bytes_from_meta(meta, ledger)
            total_res = int(ledger["total_resident_bytes"])
            if "w2_row_scales_bytes" in ledger or "metadata_bytes" in ledger:
                replicated = int(ledger.get("w2_row_scales_bytes", 0)) + int(
                    ledger.get("metadata_bytes", 0)
                )
            elif meta.get("num_experts") is not None and meta.get("hidden_in") is not None:
                est_rep = int(meta["num_experts"]) * (int(meta["hidden_in"]) * 2 + 18)
                replicated = est_rep if est_rep <= total_res else 0
            else:
                replicated = 0
            sharded = max(0, total_res - replicated)
            total += (sharded + split_factor - 1) // split_factor + replicated + lut_bytes
            continue

        shard_path = source.root_dir / entry.file
        sf_sizes = _read_safetensors_tensor_sizes(shard_path)
        if sf_sizes is not None and all(hf_k in sf_sizes for hf_k in entry.key_mapping.values()):
            layer_bytes = 0
            for raw_k, hf_k in entry.key_mapping.items():
                nbytes = sf_sizes[hf_k]
                if raw_k in _SHARDED_TENSOR_KEYS:
                    layer_bytes += (nbytes + split_factor - 1) // split_factor
                else:
                    layer_bytes += nbytes
            total += layer_bytes
        else:
            st_size = _shard_file_size(shard_path)
            lut_bytes = _lut_bytes_from_meta(meta)
            if meta.get("num_experts") is not None and meta.get("hidden_in") is not None:
                est_rep = int(meta["num_experts"]) * (int(meta["hidden_in"]) * 2 + 18) + lut_bytes
                if est_rep <= st_size:
                    total += (st_size - est_rep + split_factor - 1) // split_factor + est_rep
                else:
                    total += (st_size + split_factor - 1) // split_factor
            else:
                total += (st_size + split_factor - 1) // split_factor
    return total


def _validate_n32k64_split_geometry(
    *,
    split_factor: int,
    sub_idx: int,
    num_experts: int,
    hidden_size: int,
    src_intermediate: int,
    apply_h128_mid: bool,
) -> int:
    sf = int(split_factor)
    si = int(sub_idx)
    if sf < 1:
        raise ValueError(f"split_factor must be >= 1, got {sf}")
    if not (0 <= si < sf):
        raise ValueError(f"sub_idx={si} out of range for split_factor={sf}")
    if int(num_experts) <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if int(hidden_size) <= 0 or int(hidden_size) % 64 != 0:
        raise ValueError(f"hyb_n32k64 TP-split requires hidden_size % 64 == 0, got {hidden_size}")
    if int(src_intermediate) <= 0 or int(src_intermediate) % sf != 0:
        raise ValueError(
            f"src_intermediate={src_intermediate} is not divisible by split_factor={sf}"
        )
    local_inter = int(src_intermediate) // sf
    if sf > 1:
        req_align = 128 if apply_h128_mid else 64
        if local_inter < 128 or local_inter > 4096 or (local_inter % req_align) != 0:
            raise ValueError(
                f"hyb_n32k64 TP-split yields local_intermediate={local_inter}, violating "
                f"128 <= I_sub <= 4096 and I_sub % {req_align} == 0 (apply_h128_mid={apply_h128_mid})"
            )
    return local_inter


def _validate_expert_rates_and_offsets(
    offsets: torch.Tensor,
    rates: torch.Tensor,
    *,
    num_experts: int,
    sign_xor_mode: str,
    label: str,
) -> tuple[list[int], list[int]]:
    if offsets.ndim != 1 or int(offsets.shape[0]) != int(num_experts):
        raise ValueError(
            f"{label}_expert_offsets shape {tuple(offsets.shape)} != ({num_experts},)"
        )
    if rates.ndim != 1 or int(rates.shape[0]) != int(num_experts):
        raise ValueError(
            f"{label}_expert_rates shape {tuple(rates.shape)} != ({num_experts},)"
        )
    if offsets.is_floating_point() or offsets.dtype == torch.bool:
        raise ValueError(f"{label}_expert_offsets must be an integer tensor, got {offsets.dtype}")
    if rates.is_floating_point() or rates.dtype == torch.bool:
        raise ValueError(f"{label}_expert_rates must be an integer tensor, got {rates.dtype}")
    off_list = [int(x) for x in offsets.detach().cpu().to(torch.int64).tolist()]
    rate_list = [int(x) for x in rates.detach().cpu().to(torch.int64).tolist()]
    for e, rid in enumerate(rate_list):
        if rid not in _N32K64_RATE_SB_BYTES:
            raise ValueError(
                f"Unsupported hyb_n32k64 rate_id={rid} for {label} expert {e}; "
                f"expected one of {sorted(_N32K64_RATE_SB_BYTES)}"
            )
        if rid in _N32K64_DUAL2_RATE_IDS and sign_xor_mode != "pair_msb_swap":
            raise ValueError(
                f"Dual-plane Vernier rate_id={rid} for {label} expert {e} requires "
                f"sign_xor_mode='pair_msb_swap'; got {sign_xor_mode!r}"
            )
    return off_list, rate_list


def _slice_n32k64_w1_codes(
    w1_codes_full: torch.Tensor,
    w1_offsets_list: list[int],
    w1_rates_list: list[int],
    *,
    num_experts: int,
    hidden_size: int,
    src_intermediate: int,
    local_intermediate: int,
    sub_idx: int,
    gated: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if w1_codes_full.ndim != 1 or w1_codes_full.dtype != torch.uint8:
        raise ValueError(
            f"w1_codes must be 1D uint8, got shape={tuple(w1_codes_full.shape)} dtype={w1_codes_full.dtype}"
        )
    if not w1_codes_full.is_contiguous():
        w1_codes_full = w1_codes_full.contiguous()
    total_src_bytes = int(w1_codes_full.numel())
    n_n32_src = int(src_intermediate) // 32
    n_n32_sub = int(local_intermediate) // 32
    n_k64_w1 = (int(hidden_size) + 63) // 64
    planes = 2 if gated else 1

    dst_offsets: list[int] = []
    spans: list[tuple[int, int, int, int]] = []  # (s_off, row_bytes, dst_off, half_bytes)
    cur_dst = 0
    prev_end = 0
    for e in range(int(num_experts)):
        s_off = w1_offsets_list[e]
        sb_bytes = _N32K64_RATE_SB_BYTES[w1_rates_list[e]]
        row_bytes = n_k64_w1 * sb_bytes
        src_exp_bytes = planes * n_n32_src * row_bytes
        half_dst_bytes = n_n32_sub * row_bytes
        dst_exp_bytes = planes * half_dst_bytes
        if s_off < prev_end or s_off + src_exp_bytes > total_src_bytes:
            raise ValueError(
                f"Invalid w1_expert_offsets[{e}]={s_off} (src_exp_bytes={src_exp_bytes}, "
                f"prev_end={prev_end}, total_src_bytes={total_src_bytes})"
            )
        prev_end = s_off + src_exp_bytes
        dst_offsets.append(cur_dst)
        spans.append((s_off, row_bytes, cur_dst, half_dst_bytes))
        cur_dst += dst_exp_bytes

    w1_dst = torch.empty((cur_dst,), dtype=torch.uint8)
    gate_tile_off = int(sub_idx) * n_n32_sub
    up_tile_off = n_n32_src + gate_tile_off
    for s_off, row_bytes, d_off, half_dst_bytes in spans:
        g0 = s_off + gate_tile_off * row_bytes
        w1_dst[d_off : d_off + half_dst_bytes].copy_(w1_codes_full[g0 : g0 + half_dst_bytes])
        if gated:
            u0 = s_off + up_tile_off * row_bytes
            w1_dst[d_off + half_dst_bytes : d_off + 2 * half_dst_bytes].copy_(
                w1_codes_full[u0 : u0 + half_dst_bytes]
            )
    return w1_dst, torch.tensor(dst_offsets, dtype=torch.int64)


def _slice_n32k64_w1_row_scales(
    w1_rs_full: torch.Tensor,
    *,
    num_experts: int,
    src_intermediate: int,
    local_intermediate: int,
    sub_idx: int,
    gated: bool,
) -> torch.Tensor:
    planes = 2 if gated else 1
    expected_shape = (int(num_experts), planes * int(src_intermediate))
    if tuple(w1_rs_full.shape) != expected_shape:
        raise ValueError(
            f"w1_row_scales shape {tuple(w1_rs_full.shape)} != expected {expected_shape}"
        )
    s0 = int(sub_idx) * int(local_intermediate)
    s1 = s0 + int(local_intermediate)
    if gated:
        return torch.cat(
            [w1_rs_full[:, s0:s1], w1_rs_full[:, int(src_intermediate) + s0 : int(src_intermediate) + s1]],
            dim=1,
        ).contiguous()
    return w1_rs_full[:, s0:s1].contiguous()


def _slice_n32k64_w2_codes(
    w2_codes_full: torch.Tensor,
    w2_offsets_list: list[int],
    w2_rates_list: list[int],
    *,
    num_experts: int,
    hidden_size: int,
    src_intermediate: int,
    local_intermediate: int,
    sub_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if w2_codes_full.ndim != 1 or w2_codes_full.dtype != torch.uint8:
        raise ValueError(
            f"w2_codes must be 1D uint8, got shape={tuple(w2_codes_full.shape)} dtype={w2_codes_full.dtype}"
        )
    if not w2_codes_full.is_contiguous():
        w2_codes_full = w2_codes_full.contiguous()
    total_src_bytes = int(w2_codes_full.numel())
    n_n32_h = (int(hidden_size) + 31) // 32
    n_k64_src = int(src_intermediate) // 64
    n_k64_sub = int(local_intermediate) // 64

    dst_offsets: list[int] = []
    spans: list[tuple[int, int, int, int, int]] = []  # (s_off, src_bytes, d_off, dst_bytes, sb_bytes)
    cur_dst = 0
    prev_end = 0
    for e in range(int(num_experts)):
        s_off = w2_offsets_list[e]
        sb_bytes = _N32K64_RATE_SB_BYTES[w2_rates_list[e]]
        src_exp_bytes = n_n32_h * n_k64_src * sb_bytes
        dst_exp_bytes = n_n32_h * n_k64_sub * sb_bytes
        if s_off < prev_end or s_off + src_exp_bytes > total_src_bytes:
            raise ValueError(
                f"Invalid w2_expert_offsets[{e}]={s_off} (src_exp_bytes={src_exp_bytes}, "
                f"prev_end={prev_end}, total_src_bytes={total_src_bytes})"
            )
        prev_end = s_off + src_exp_bytes
        dst_offsets.append(cur_dst)
        spans.append((s_off, src_exp_bytes, cur_dst, dst_exp_bytes, sb_bytes))
        cur_dst += dst_exp_bytes

    w2_dst = torch.empty((cur_dst,), dtype=torch.uint8)
    k0 = int(sub_idx) * n_k64_sub
    k1 = k0 + n_k64_sub
    for s_off, src_exp_bytes, d_off, dst_exp_bytes, sb_bytes in spans:
        src_view = w2_codes_full[s_off : s_off + src_exp_bytes].view(n_n32_h, n_k64_src, sb_bytes)
        dst_view = w2_dst[d_off : d_off + dst_exp_bytes].view(n_n32_h, n_k64_sub, sb_bytes)
        dst_view.copy_(src_view[:, k0:k1, :])
    return w2_dst, torch.tensor(dst_offsets, dtype=torch.int64)


def slice_bvt_n32k64_shard(
    tensors: dict[str, torch.Tensor],
    *,
    split_factor: int,
    sub_idx: int,
    num_experts: int,
    hidden_size: int,
    src_intermediate: int,
    gated: bool,
    apply_h128_mid: bool = True,
    sign_xor_mode: str = "hash_msb_d2",
    allowed_lut_keys: frozenset[str] = _ALLOWED_LUT_TENSOR_KEYS,
) -> dict[str, torch.Tensor]:
    """Fail-closed, bit-exact CPU slicer for one ``hyb_n32k64`` BVT source shard.

    Slices ``w1_codes``, ``w1_row_scales``, and ``w2_codes`` along the intermediate axis
    for sub-rank ``sub_idx in [0, split_factor)``, recomputes tight 128B-aligned
    ``w1_expert_offsets`` / ``w2_expert_offsets``, and preserves ``w2_row_scales``,
    ``w1_expert_rates``, ``w2_expert_rates``, and the codebook LUT unchanged.
    """
    local_inter = _validate_n32k64_split_geometry(
        split_factor=split_factor,
        sub_idx=sub_idx,
        num_experts=num_experts,
        hidden_size=hidden_size,
        src_intermediate=src_intermediate,
        apply_h128_mid=apply_h128_mid,
    )
    missing = [k for k in _REQUIRED_SHARD_TENSORS if k not in tensors]
    if missing:
        raise ValueError(f"Missing required BVT shard tensors: {missing}")
    allowed = set(_REQUIRED_SHARD_TENSORS) | set(allowed_lut_keys)
    extra = sorted(set(tensors.keys()) - allowed)
    if extra:
        raise ValueError(
            f"Online TP splitting rejected unexpected BVT shard tensor keys: {extra}"
        )
    if int(split_factor) == 1:
        return dict(tensors)

    w1_off_list, w1_rate_list = _validate_expert_rates_and_offsets(
        tensors["w1_expert_offsets"],
        tensors["w1_expert_rates"],
        num_experts=num_experts,
        sign_xor_mode=sign_xor_mode,
        label="w1",
    )
    w2_off_list, w2_rate_list = _validate_expert_rates_and_offsets(
        tensors["w2_expert_offsets"],
        tensors["w2_expert_rates"],
        num_experts=num_experts,
        sign_xor_mode=sign_xor_mode,
        label="w2",
    )
    w2_rs = tensors["w2_row_scales"]
    if tuple(w2_rs.shape) != (int(num_experts), int(hidden_size)):
        raise ValueError(
            f"w2_row_scales shape {tuple(w2_rs.shape)} != expected ({num_experts}, {hidden_size})"
        )

    w1_codes_sub, w1_offs_sub = _slice_n32k64_w1_codes(
        tensors["w1_codes"],
        w1_off_list,
        w1_rate_list,
        num_experts=num_experts,
        hidden_size=hidden_size,
        src_intermediate=src_intermediate,
        local_intermediate=local_inter,
        sub_idx=sub_idx,
        gated=gated,
    )
    w1_rs_sub = _slice_n32k64_w1_row_scales(
        tensors["w1_row_scales"],
        num_experts=num_experts,
        src_intermediate=src_intermediate,
        local_intermediate=local_inter,
        sub_idx=sub_idx,
        gated=gated,
    )
    w2_codes_sub, w2_offs_sub = _slice_n32k64_w2_codes(
        tensors["w2_codes"],
        w2_off_list,
        w2_rate_list,
        num_experts=num_experts,
        hidden_size=hidden_size,
        src_intermediate=src_intermediate,
        local_intermediate=local_inter,
        sub_idx=sub_idx,
    )

    out: dict[str, torch.Tensor] = {
        "w1_codes": w1_codes_sub,
        "w1_expert_offsets": w1_offs_sub,
        "w1_expert_rates": tensors["w1_expert_rates"].contiguous(),
        "w1_row_scales": w1_rs_sub,
        "w2_codes": w2_codes_sub,
        "w2_expert_offsets": w2_offs_sub,
        "w2_expert_rates": tensors["w2_expert_rates"].contiguous(),
        "w2_row_scales": w2_rs.contiguous(),
    }
    for k, v in tensors.items():
        if k not in out:
            out[k] = v.contiguous()
    return out


def _drop_page_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise") or _remote_checkpoint_source(path) is not None:
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def load_bvt_pair8k_layer(
    source: BvtCheckpointSource,
    *,
    layer: int,
    tp_rank: int,
    world_size: int,
    device: torch.device,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    local_intermediate_size: int,
    global_intermediate_size: int,
    default_swiglu_limit: float = 0.0,
):
    """Load one PAIR8K / HYB-E4M3 MoE layer from a standalone HF BVT checkpoint into ``CoreStorage``.

    When ``world_size = S * source.tp_degree`` with ``S > 1``, streams the parent source shard
    ``(layer, tp_rank // S)`` on CPU, slices sub-rank ``tp_rank % S`` bit-exactly, and copies
    only the ``1 / S`` sliced weight banks into ``CoreStorage`` persistent arenas.
    """
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33Pair8kNativeTPMoE
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts
    from hyperflare_recipes.components.tiered_moe.packer import layer_transient_scope

    entry, split_factor, sub_idx = source.resolve_source_shard(layer, tp_rank, world_size)
    shard_path = source.root_dir / entry.file
    raw_meta = source.resolve_shard_meta(entry)
    w2_h512_fused = bool(raw_meta.get("w2_output_h512_fused", False))
    activation = str(raw_meta.get("activation", "silu")).strip().lower()
    gated = bool(raw_meta.get("gated", activation != "clamped_relu2"))
    apply_h128_mid = bool(raw_meta.get("apply_h128_mid", True))
    sign_xor_mode = str(raw_meta.get("sign_xor_mode") or "hash_msb_d2").strip()

    # Stage heavy BVT weight banks directly from host into CoreStorage persistent arenas
    # so Bvt33Pair8kNativeTPMoE reuses them zero-copy without bloating the outer transient pool.
    _PERSISTENT_SHARD_DTYPES = {
        "w1_codes": torch.uint8,
        "w1_expert_offsets": torch.int64,
        "w1_expert_rates": torch.uint8,
        "w1_row_scales": torch.float16,
        "w2_codes": torch.uint8,
        "w2_expert_offsets": torch.int64,
        "w2_expert_rates": torch.uint8,
        "w2_row_scales": torch.float16,
    }
    staged_tensors: dict[str, torch.Tensor] = {}
    persisted_ptrs: set[int] = set()
    is_cuda = torch.device(device).type == "cuda"

    def _stage_tensor(raw_k: str, t_cpu: torch.Tensor) -> None:
        target_dt = _PERSISTENT_SHARD_DTYPES.get(raw_k)
        if target_dt is not None and is_cuda:
            if t_cpu.dtype != target_dt or not t_cpu.is_contiguous():
                t_cpu = t_cpu.to(dtype=target_dt).contiguous()
            pt = persistent_empty(t_cpu.shape, target_dt, device)
            pt.copy_(t_cpu)
            record_numeric_tensor(pt)
            staged_tensors[raw_k] = pt
            persisted_ptrs.add(int(pt.data_ptr()))
        else:
            staged_tensors[raw_k] = t_cpu

    if split_factor == 1:
        with _open_bvt_shard(shard_path) as fh:
            for raw_k, hf_k in entry.key_mapping.items():
                t_cpu = fh.get_tensor(hf_k)
                _stage_tensor(raw_k, t_cpu)
                del t_cpu
    else:
        src_inter = int(local_intermediate_size) * split_factor
        meta_inter = raw_meta.get("intermediate")
        if meta_inter is not None and int(meta_inter) != src_inter:
            raise ValueError(
                f"BVT shard (layer={layer}, src_rank={entry.rank}) declares "
                f"intermediate={meta_inter}, expected local_intermediate_size * split_factor = "
                f"{local_intermediate_size} * {split_factor} = {src_inter}"
            )
        if int(global_intermediate_size) != int(local_intermediate_size) * int(world_size):
            raise ValueError(
                f"BVT layer={layer} global_intermediate_size={global_intermediate_size} != "
                f"local_intermediate_size ({local_intermediate_size}) * world_size ({world_size})"
            )
        meta_hidden = raw_meta.get("hidden_in")
        if meta_hidden is not None and int(meta_hidden) != int(hidden_size):
            raise ValueError(
                f"BVT shard (layer={layer}, src_rank={entry.rank}) hidden_in={meta_hidden} != "
                f"hidden_size={hidden_size}"
            )
        meta_experts = raw_meta.get("num_experts")
        if meta_experts is not None and int(meta_experts) != int(num_experts):
            raise ValueError(
                f"BVT shard (layer={layer}, src_rank={entry.rank}) num_experts={meta_experts} != "
                f"num_experts={num_experts}"
            )
        _validate_n32k64_split_geometry(
            split_factor=split_factor,
            sub_idx=sub_idx,
            num_experts=num_experts,
            hidden_size=hidden_size,
            src_intermediate=src_inter,
            apply_h128_mid=apply_h128_mid,
        )
        km = entry.key_mapping
        allowed_keys = _allowed_shard_tensor_keys(raw_meta)
        extra_keys = sorted(set(km.keys()) - allowed_keys)
        if extra_keys:
            raise ValueError(
                f"Online TP splitting rejected unexpected tensor keys {extra_keys} "
                f"in shard (layer={layer}, src_rank={entry.rank})"
            )

        # Stream large code banks one tensor at a time on CPU, slice immediately to 1/S,
        # stage directly into persistent arenas, and release the full source tensor.
        with _open_bvt_shard(shard_path) as fh:
            w1_off_full = fh.get_tensor(km["w1_expert_offsets"])
            w1_rates_cpu = fh.get_tensor(km["w1_expert_rates"])
            w2_off_full = fh.get_tensor(km["w2_expert_offsets"])
            w2_rates_cpu = fh.get_tensor(km["w2_expert_rates"])

            w1_off_list, w1_rate_list = _validate_expert_rates_and_offsets(
                w1_off_full,
                w1_rates_cpu,
                num_experts=num_experts,
                sign_xor_mode=sign_xor_mode,
                label="w1",
            )
            w2_off_list, w2_rate_list = _validate_expert_rates_and_offsets(
                w2_off_full,
                w2_rates_cpu,
                num_experts=num_experts,
                sign_xor_mode=sign_xor_mode,
                label="w2",
            )
            del w1_off_full, w2_off_full
            _stage_tensor("w1_expert_rates", w1_rates_cpu)
            _stage_tensor("w2_expert_rates", w2_rates_cpu)
            del w1_rates_cpu, w2_rates_cpu

            w1_codes_full = fh.get_tensor(km["w1_codes"])
            w1_codes_sub, w1_offs_sub = _slice_n32k64_w1_codes(
                w1_codes_full,
                w1_off_list,
                w1_rate_list,
                num_experts=num_experts,
                hidden_size=hidden_size,
                src_intermediate=src_inter,
                local_intermediate=local_intermediate_size,
                sub_idx=sub_idx,
                gated=gated,
            )
            del w1_codes_full
            _stage_tensor("w1_codes", w1_codes_sub)
            _stage_tensor("w1_expert_offsets", w1_offs_sub)
            del w1_codes_sub, w1_offs_sub

            w1_rs_full = fh.get_tensor(km["w1_row_scales"])
            w1_rs_sub = _slice_n32k64_w1_row_scales(
                w1_rs_full,
                num_experts=num_experts,
                src_intermediate=src_inter,
                local_intermediate=local_intermediate_size,
                sub_idx=sub_idx,
                gated=gated,
            )
            del w1_rs_full
            _stage_tensor("w1_row_scales", w1_rs_sub)
            del w1_rs_sub

            w2_codes_full = fh.get_tensor(km["w2_codes"])
            w2_codes_sub, w2_offs_sub = _slice_n32k64_w2_codes(
                w2_codes_full,
                w2_off_list,
                w2_rate_list,
                num_experts=num_experts,
                hidden_size=hidden_size,
                src_intermediate=src_inter,
                local_intermediate=local_intermediate_size,
                sub_idx=sub_idx,
            )
            del w2_codes_full
            _stage_tensor("w2_codes", w2_codes_sub)
            _stage_tensor("w2_expert_offsets", w2_offs_sub)
            del w2_codes_sub, w2_offs_sub

            w2_rs_cpu = fh.get_tensor(km["w2_row_scales"])
            if tuple(w2_rs_cpu.shape) != (int(num_experts), int(hidden_size)):
                raise ValueError(
                    f"w2_row_scales shape {tuple(w2_rs_cpu.shape)} != expected "
                    f"({num_experts}, {hidden_size})"
                )
            _stage_tensor("w2_row_scales", w2_rs_cpu)
            del w2_rs_cpu

            for raw_k, hf_k in km.items():
                if raw_k not in staged_tensors:
                    t_cpu = fh.get_tensor(hf_k)
                    _stage_tensor(raw_k, t_cpu)
                    del t_cpu

    meta_str = {
        "codec_contract": source.codec_contract,
        "gated": "1" if gated else "0",
        "activation": activation,
        "num_experts": str(raw_meta.get("num_experts", num_experts)),
        "apply_h128_in": "1" if raw_meta.get("apply_h128_in", True) else "0",
        "apply_h128_mid": "1" if apply_h128_mid else "0",
        "w2_output_h512_fused": "1" if w2_h512_fused else "0",
        "tp_size": str(int(world_size)),
        "rank": str(int(tp_rank)),
        "layer": str(int(layer)),
    }
    if isinstance(raw_meta.get("lut"), dict):
        meta_str["lut"] = json.dumps(raw_meta["lut"], sort_keys=True)
    if "sign_xor_mode" in raw_meta:
        meta_str["sign_xor_mode"] = str(raw_meta["sign_xor_mode"])
    if raw_meta.get("tile_layout"):
        meta_str["tile_layout"] = str(raw_meta["tile_layout"])
    for rate_key in ("rate_ids", "rate_k_step", "rate_s_bits"):
        if raw_meta.get(rate_key) is not None:
            val = raw_meta[rate_key]
            meta_str[rate_key] = val if isinstance(val, str) else json.dumps(val)
    clamp_val = float(raw_meta.get("clamp_scale", default_swiglu_limit))

    with layer_transient_scope():
        runtime = Bvt33Pair8kNativeTPMoE(
            staged_tensors,
            meta_str,
            layer=int(layer),
            tp_rank=int(tp_rank),
            world_size=int(world_size),
            device=device,
            topk=int(top_k),
            hidden=int(hidden_size),
            intermediate=int(local_intermediate_size),
            gated=gated,
            activation=activation,
            swiglu_limit=clamp_val,
        )
        runtime.sidecar_manifest_sha256 = source.manifest_sha256
        del staged_tensors

        # Persist remaining small runtime tensors (LUT + boundary vectors) into CoreStorage.
        for attr in runtime.persistent_tensors:
            old_t = getattr(runtime, attr, None)
            if isinstance(old_t, torch.Tensor) and old_t.is_cuda:
                if int(old_t.data_ptr()) in persisted_ptrs:
                    continue
                pt = persistent_copy(old_t)
                record_numeric_tensor(pt)
                setattr(runtime, attr, pt)
                del old_t

        prepared = prepare_trellismx_bvt32_experts(
            runtime,
            meta_str,
            top_k=int(top_k),
            global_intermediate_size=int(global_intermediate_size),
        )

        impl = prepared._impl
        rep = getattr(impl, "representation", None)
        if rep is not None:
            val = rep.value
            unit_p = persistent_copy(val.w13_global_scale)
            record_numeric_tensor(unit_p)
            val = dataclasses.replace(val, w13_global_scale=unit_p, w2_global_scale=unit_p)
            rep = dataclasses.replace(rep, value=val)
            impl = dataclasses.replace(
                impl,
                a1_gscale=unit_p,
                a2_gscale=unit_p,
                w1_alphas=unit_p,
                w2_alphas=unit_p,
                representation=rep,
            )
            prepared = dataclasses.replace(prepared, _impl=impl)
            del val, rep, impl, unit_p
        gc.collect()

    _drop_page_cache(shard_path)
    gc.collect()
    return prepared
