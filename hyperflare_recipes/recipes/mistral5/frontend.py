# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 frontend settings, contract metadata, and verified runtime assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hyperflare_recipes.components.frontend_assets import verified_text_asset
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import ImageProcessorSpec, image_settings, tokenizer_settings

from .config import Mistral5Config
from .tokenizer import convert_with_config

VOCABULARY = 262_144
EOS_TOKEN_IDS: tuple[int, ...] = (2,)

CONTROL_TOKEN_IDS: dict[str, int] = {
    "<s>": 1,
    "</s>": 2,
    "[INST]": 3,
    "[/INST]": 4,
    "[TOOL_CALLS]": 9,
    "[IMG]": 10,
    "[IMG_BREAK]": 12,
    "[IMG_END]": 13,
    "[ARGS]": 32,
    "[CALL_ID]": 33,
    "[THINK]": 34,
    "[/THINK]": 35,
    "[MODEL_SETTINGS]": 36,
    "[/MODEL_SETTINGS]": 37,
}

# Pixtral vision normalization and grid bounds for 1540x1540 max side with 2x2 patch merging.
IMAGE_SETTINGS: dict[str, Any] = {
    "patch_size": 14,
    "spatial_merge_size": 2,
    "max_image_size": 1540,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "image_token": "[IMG]",
    "image_break_token": "[IMG_BREAK]",
    "image_end_token": "[IMG_END]",
}

# Maximum row-broken image span length for a 1540x1540 image: 55 merged rows * (55 [IMG] + 1 delimiter).
MAX_IMAGE_SPAN_TOKENS = 55 * 56

IMAGE_SPEC = ImageProcessorSpec(
    profile="max_side_patch_merge",
    label="Mistral 5",
    requires_preprocessor=False,
    extract=lambda _image, _model: IMAGE_SETTINGS,
)

_CHAT_TEMPLATE_PATH = Path(__file__).resolve().parent / "assets" / "chat_template.jinja"


def chat_template_text() -> str:
    """Return the TokenSegments chat template body with leading SPDX comment headers removed."""
    raw = _CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    text = raw.lstrip()
    while text.startswith("{#"):
        end = text.find("#}")
        if end < 0:
            raise ValueError(f"{_CHAT_TEMPLATE_PATH}: unterminated leading Jinja comment")
        text = text[end + 2 :].lstrip("\r\n")
    if not text:
        raise ValueError(f"{_CHAT_TEMPLATE_PATH}: chat template body is empty")
    return text


def verify_tokenizer(tokenizer) -> None:
    """Verify Tekken-converted tokenizer vocabulary size and required control token IDs."""
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    if vocab_size != VOCABULARY:
        raise ValueError(f"Mistral 5 tokenizer vocabulary size must be {VOCABULARY}, got {vocab_size}")
    for token_str, expected_id in CONTROL_TOKEN_IDS.items():
        actual_id = tokenizer.token_to_id(token_str)
        if actual_id != expected_id:
            raise ValueError(
                f"Mistral 5 control token {token_str!r} must map to ID {expected_id}, got {actual_id!r}"
            )


def _validate_vision_params(snapshot: Path) -> None:
    config = Mistral5Config.load(snapshot)
    vision = config.vision
    if vision is None:
        raise ValueError(f"{snapshot}: Mistral 5 vision preparation requires vision_encoder in params.json")
    expected = (
        ("patch_size", vision.patch_size, IMAGE_SETTINGS["patch_size"]),
        ("spatial_merge_size", vision.spatial_merge_size, IMAGE_SETTINGS["spatial_merge_size"]),
        ("max_image_size", vision.max_image_size, IMAGE_SETTINGS["max_image_size"]),
        ("image_token_id", vision.image_token_id, CONTROL_TOKEN_IDS["[IMG]"]),
        ("image_break_token_id", vision.image_break_token_id, CONTROL_TOKEN_IDS["[IMG_BREAK]"]),
        ("image_end_token_id", vision.image_end_token_id, CONTROL_TOKEN_IDS["[IMG_END]"]),
    )
    for field_name, actual, target in expected:
        if actual != target:
            raise ValueError(
                f"{snapshot}: params.json vision_encoder.{field_name}={actual!r} disagrees with {target!r}"
            )


def frontend_contract(*, include_vision: bool = True) -> dict[str, Any]:
    """Return the Helios FrontendContract using domain-agnostic parser and image-layout primitives."""
    vision_fields: dict[str, Any] = {}
    if include_vision:
        vision_fields = {
            "image_preparation": p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION,
            "image_layout": p.ROW_BROKEN_IMAGE_LAYOUT,
            "image_tokens": dict(
                feature_token=CONTROL_TOKEN_IDS["[IMG]"],
                span=dict(
                    start_token=CONTROL_TOKEN_IDS["[IMG]"],
                    end_token=CONTROL_TOKEN_IDS["[IMG_END]"],
                    max_tokens=MAX_IMAGE_SPAN_TOKENS,
                    interior_tokens=[CONTROL_TOKEN_IDS["[IMG_BREAK]"]],
                    unscoped_tokens=[],
                ),
            ),
        }
    return c.frontend(
        tools=p.DELIMITED_ARGS_JSON,
        assistant_marker="[/INST]",
        message_end_markers=("</s>", "[/TOOL_RESULTS]"),
        prefix_boundary=None,
        wrapping_newlines=0,
        tool_open="[TOOL_CALLS]",
        tool_close="",
        args_marker="[ARGS]",
        call_id_marker="[CALL_ID]",
        reasoning_open="[THINK]",
        reasoning_close="[/THINK]",
        terminal_markers=("[TOOL_CALLS]",),
        **vision_fields,
    )


def prepare(
    snapshot: str | Path,
    *,
    language_model_only: bool = False,
    converted: tuple[Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build verified Helios FrontendSettings from ``tekken.json`` and ``params.json``."""
    snapshot_path = Path(snapshot)
    tokenizer, tok_config = convert_with_config(snapshot_path) if converted is None else converted
    verify_tokenizer(tokenizer)
    result: dict[str, Any] = {
        "tokenizer": tokenizer_settings(tok_config),
        "eos_token_ids": list(EOS_TOKEN_IDS),
        "template_encoding": int(p.TEMPLATE_TOKEN_SEGMENTS),
    }
    if not language_model_only:
        _validate_vision_params(snapshot_path)
        result["image"] = image_settings({}, {}, IMAGE_SPEC)
    return result


def runtime_assets(
    snapshot: str | Path,
    *,
    tokenizer: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Return verified inline ``tokenizer`` and ``chat_template`` assets for Helios export."""
    snapshot_path = Path(snapshot)
    if tokenizer is None:
        tokenizer, _ = convert_with_config(snapshot_path)
    verify_tokenizer(tokenizer)
    return {
        "tokenizer": verified_text_asset(tokenizer.to_str(pretty=False)),
        "chat_template": verified_text_asset(chat_template_text()),
    }


__all__ = [
    "CONTROL_TOKEN_IDS",
    "EOS_TOKEN_IDS",
    "IMAGE_SETTINGS",
    "MAX_IMAGE_SPAN_TOKENS",
    "VOCABULARY",
    "chat_template_text",
    "frontend_contract",
    "prepare",
    "runtime_assets",
    "verify_tokenizer",
]
