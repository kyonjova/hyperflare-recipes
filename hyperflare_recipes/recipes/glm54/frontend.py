# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate and verify frontend assets for GLM-5.4 checkpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import annotated_template_asset, downloaded_template_asset

ASSETS = Path(__file__).with_name("assets")
# Canonical zai-org/GLM-5.4 chat_template.jinja (inherited by eidonix/GLM-5.4-BVT-HYB-E4M3-3.30bpw);
# functionally equivalent to RadixArk/GLM-5.4-NVFP4 (uses `.0` indexing), so fall back to the
# pinned RadixArk template asset for message-boundary annotation while rejecting unknown/corrupt files.
_ZAI_GLM54_CHAT_TEMPLATE_SHA256 = "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4"


def chat_template_asset(snapshot: str | Path, *, cache_dir=None) -> dict[str, str]:
    """Return the message-boundary-annotated chat template asset for a GLM-5.4 snapshot."""
    template_path = Path(snapshot) / "chat_template.jinja"
    patch_path = ASSETS / "chat_template.patch.json"
    if not template_path.is_file():
        return downloaded_template_asset(patch_path, cache_dir=cache_dir)
    raw = template_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == _ZAI_GLM54_CHAT_TEMPLATE_SHA256:
        return downloaded_template_asset(patch_path, cache_dir=cache_dir)
    return annotated_template_asset(raw, patch_path)


def runtime_assets(snapshot: str | Path, *, cache_dir=None) -> dict[str, dict[str, str]]:
    """Return verified tokenizer and annotated chat template descriptors for native core export."""
    root = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(root / "tokenizer.json"),
        "chat_template": chat_template_asset(root, cache_dir=cache_dir),
    }
