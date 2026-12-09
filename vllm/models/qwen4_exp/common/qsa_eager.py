# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch reference operations for text-only QSA on CPU and MCPU."""

import math

import torch

from .qsa_cache import QSAForwardMetadata


def store_cache_rows(
    cache: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor
) -> None:
    if (
        rows.device.type == "mcpu"
        and rows.dtype == cache.dtype == torch.bfloat16
        and rows.shape[-1] in (128, 256)
        and rows.stride(-1) == cache.stride(-1) == 1
        and hasattr(torch.ops.torch_xcpu, "qwen4_store_cache_rows")
    ):
        torch.ops.torch_xcpu.qwen4_store_cache_rows(cache, slots, rows)
        return
    page_size = cache.shape[1]
    for row, slot in enumerate(slots.tolist()):
        if slot >= 0:
            page, offset = divmod(slot, page_size)
            cache[page, offset].copy_(rows[row])


def compress_key_groups(
    keys: torch.Tensor,
    ring: torch.Tensor,
    raw: QSAForwardMetadata,
    compressed: QSAForwardMetadata,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups before writing new rows to the raw-key ring."""
    pool = torch.zeros_like(keys)
    requests = raw.token_to_req.tolist()
    positions = raw.logical_positions.tolist()
    query_starts = raw.query_start_loc.tolist()
    ring_pages = raw.block_table[:, 0].tolist()
    ratio = compressed.compress_ratio
    for row, slot in enumerate(compressed.slot_mapping.tolist()):
        if slot < 0:
            continue
        request = requests[row]
        start_row = row - ratio + 1
        ring_page = ring_pages[request]
        group_start = positions[row] - ratio + 1
        group = [
            keys[source_row]
            if source_row >= query_starts[request]
            else ring[ring_page, (group_start + i) % ring.shape[1]]
            for i, source_row in enumerate(range(start_row, row + 1))
        ]
        pool[row].copy_(torch.stack(group).float().mean(dim=0))
    return pool, (raw.logical_positions - ratio + 1).clamp_min(0)


def select_tokens(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    metadata: QSAForwardMetadata,
    token_budget: int,
    out: torch.Tensor,
) -> None:
    """Select complete groups and append the causal tail of the current group."""
    out.fill_(-1)
    out[:, -1].zero_()
    ratio = metadata.compress_ratio
    requests = metadata.token_to_req.tolist()
    page_size = key_cache.shape[1]
    page_tables = metadata.block_table.tolist()
    offsets = torch.arange(ratio, device=query.device)
    for row, (position, visible) in enumerate(
        zip(metadata.logical_positions.tolist(), metadata.visible_blocks.tolist())
    ):
        if position < 0:
            continue
        count = min(visible, token_budget // ratio)
        if visible > count:
            pages = page_tables[requests[row]][: math.ceil(visible / page_size)]
            keys = torch.cat([key_cache[page, :, 0] for page in pages])[:visible]
            scores = (query[row].float() @ keys.float().T).relu().sum(dim=0)
            groups = scores.topk(count).indices
        else:
            groups = torch.arange(count, device=query.device)
        selected = (groups[:, None] * ratio + offsets).flatten()
        out[row, : selected.numel()].copy_(selected)
        tail_start = (position + 1) // ratio * ratio
        tail_len = position + 1 - tail_start
        offset = selected.numel()
        out[row, offset : offset + tail_len].copy_(offsets[:tail_len] + tail_start)
        out[row, -1] = offset + tail_len


def sparse_paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    selection: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    scale: float,
    gate: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Apply grouped-query attention to selected request-relative KV rows."""
    page_size = key_cache.shape[1]
    num_kv_heads = key_cache.shape[2]
    page_tables = block_table.tolist()
    for row, (request, packed) in enumerate(
        zip(token_to_req.tolist(), selection.tolist())
    ):
        count = packed[-1]
        if not count:
            continue
        pages = page_tables[request]
        locations = [
            (pages[position // page_size], position % page_size)
            for position in packed[:count]
        ]
        keys = torch.stack([key_cache[page, offset] for page, offset in locations])
        values = torch.stack([value_cache[page, offset] for page, offset in locations])
        q = query[row].reshape(num_kv_heads, -1, query.shape[-1]).float()
        logits = q @ keys.transpose(0, 1).float().transpose(-1, -2)
        probs = torch.softmax(logits * scale, dim=-1)
        result = (probs @ values.transpose(0, 1).float()).reshape_as(query[row])
        output[row].copy_(result.to(output.dtype) * gate[row].view_as(result).sigmoid())
