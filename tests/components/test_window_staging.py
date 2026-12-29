# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract checks for Triton window staging query defaults and launch config."""

from hyperflare_recipes.components.window_staging import CONTRACT, Query, _stage_config


def test_window_staging_query_output_dtype_defaults_and_encodes():
    default_query = Query(heads=4, dim=128, capacity=2176, window=2048, history_dtype="float8_e4m3fn", first_position=0)
    assert default_query.zero_pad is True
    assert default_query.output_dtype == "float8_e4m3fn"

    bf16_query = Query(
        heads=4, dim=128, capacity=2176, window=2048,
        history_dtype="bfloat16", first_position=0, output_dtype="bfloat16",
    )
    assert bf16_query.zero_pad is True
    assert bf16_query.output_dtype == "bfloat16"
    assert CONTRACT.encode_query(default_query) != CONTRACT.encode_query(bf16_query)

    no_pad_bf16_query = Query(
        heads=4, dim=128, capacity=2176, window=2048,
        history_dtype="bfloat16", first_position=0, zero_pad=False, output_dtype="bfloat16",
    )
    assert CONTRACT.encode_query(bf16_query) != CONTRACT.encode_query(no_pad_bf16_query)


def test_window_staging_launch_config_bounds():
    assert _stage_config(rows=1, heads=4, capacity=2176, dim=128) == (128, 32, 4)
    assert _stage_config(rows=8, heads=4, capacity=2176, dim=128) == (128, 64, 8)
    assert _stage_config(rows=1, heads=3, capacity=65, dim=128) == (128, 32, 4)
    assert _stage_config(rows=2, heads=4, capacity=128, dim=256) == (256, 16, 4)
