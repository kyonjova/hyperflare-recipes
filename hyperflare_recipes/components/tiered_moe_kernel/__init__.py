# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Build and cache the SM120/SM121 CUDA kernels for 3-tier MoE offloading."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import hashlib
import os
from pathlib import Path
import tempfile
import threading

_LOADED: dict[str, object] = {}
_BUILD_LOCK = threading.Lock()

_LOW_MEM_SINGLE_JOB_BYTES = 8 << 30
_LOW_MEM_DUAL_JOB_BYTES = 16 << 30
_LOW_MEM_QUAD_JOB_BYTES = 32 << 30


def default_cache_dir(kernel_cache: Path | str | None) -> Path:
    """Resolve the extension build cache directory for tiered MoE CUDA kernels."""
    if kernel_cache is not None:
        return Path(kernel_cache)
    return Path(tempfile.gettempdir()) / "flare-tiered-moe-kernel"


def _host_available_bytes() -> int | None:
    try:
        from ignition.preparation.host_memory import available_bytes

        return int(available_bytes())
    except Exception:
        pass
    if os.name != "nt":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
    return None


def _has_explicit_max_jobs() -> bool:
    raw = os.environ.get("MAX_JOBS")
    return raw is not None and raw.strip() != ""


def _build_max_jobs(*, available_bytes: int | None = None) -> int | None:
    """Bound concurrent nvcc/g++ jobs when host RAM is tight so ninja does not force swap."""
    if _has_explicit_max_jobs():
        return None
    avail = _host_available_bytes() if available_bytes is None else int(available_bytes)
    if avail is None or avail < 0:
        return None
    if avail < _LOW_MEM_SINGLE_JOB_BYTES:
        return 1
    if avail < _LOW_MEM_DUAL_JOB_BYTES:
        return 2
    if avail < _LOW_MEM_QUAD_JOB_BYTES:
        return 4
    return None


@contextmanager
def _scoped_ninja_max_jobs(max_jobs: int | None):
    prev = os.environ.get("MAX_JOBS")
    if max_jobs is None or (prev is not None and prev.strip() != ""):
        yield
        return
    os.environ["MAX_JOBS"] = str(max_jobs)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("MAX_JOBS", None)
        else:
            os.environ["MAX_JOBS"] = prev


def initialize(kernel_cache: Path | str | None):
    """Compile or load the cached tiered MoE offload CUDA extension before graph capture."""
    key = str(default_cache_dir(kernel_cache).resolve())
    cached = _LOADED.get(key)
    if cached is not None:
        return cached

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("tiered MoE offload kernels require a CUDA device")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("tiered MoE offload kernels must be built before CUDA graph capture")
    major, minor = torch.cuda.get_device_capability()
    mod = _build(Path(key), major, minor)
    _LOADED[key] = mod
    return mod


@cache
def _build(kernel_cache: Path, major: int, minor: int):
    import torch
    from torch.utils.cpp_extension import load
    from ignition.components import async_transfer

    root = Path(__file__).parent
    csrc_dir = root / "csrc"
    abi_header = async_transfer.header_path()
    digest = hashlib.sha256()
    source_globs = ("*.cu", "*.cuh", "*.cpp", "*.h")
    hashed_paths = sorted({p for pat in source_globs for p in csrc_dir.rglob(pat)})
    for path in hashed_paths:
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    digest.update(b"async_transfer_abi.h\0" + abi_header.read_bytes())
    digest.update(f"{torch.__version__}|{torch.version.cuda}|sm_{major}{minor}".encode())
    build = Path(kernel_cache) / "tiered-moe-offload" / digest.hexdigest()
    build.mkdir(parents=True, exist_ok=True)

    arch_suffix = "a" if (major, minor) in ((9, 0), (10, 0), (10, 3), (12, 0), (12, 1)) else ""
    gencode = f"-gencode=arch=compute_{major}{minor}{arch_suffix},code=sm_{major}{minor}{arch_suffix}"
    sources = [
        str(csrc_dir / "directory_init.cu"),
        str(csrc_dir / "demand_and_wait.cu"),
        str(csrc_dir / "prefill_planner.cu"),
        str(csrc_dir / "predictor_int8.cu"),
        str(csrc_dir / "unpack_w4a8.cu"),
        str(csrc_dir / "unpack_trellismx.cu"),
        str(csrc_dir / "bindings.cpp"),
    ]
    with _BUILD_LOCK, _scoped_ninja_max_jobs(_build_max_jobs()):
        return load(
            name="flare_tiered_moe_offload",
            sources=sources,
            extra_include_paths=[str(csrc_dir), str(async_transfer.include_dir())],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-lineinfo",
                "--use_fast_math",
                "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                gencode,
            ],
            build_directory=str(build),
            verbose=False,
        )
