# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Metal path of :func:`newton._src.geometry.utils.scan_with_total`.

The CUDA scan is one launch with decoupled look-back: blocks spin on the
status words of earlier tiles. Metal gives no forward-progress guarantee
between threadgroups, and the scan's ``__threadfence`` is a CUDA snippet, so
Metal runs the three-pass chunked scan instead (chunk sums, one-block scan of
the chunk sums, apply), which captures into a Metal graph. The kernels live in
their own module so CPU and CUDA code generation is unchanged.
"""

from __future__ import annotations

import warp as wp

SCAN_BLOCK_DIM = 256
SCAN_ITEMS_PER_THREAD = 8
SCAN_METAL_BLOCKS = 64


def scan_scratch_size_metal(capacity: int) -> int:
    """Return the ``int64`` scratch length the Metal scan needs for ``capacity`` counts.

    Sized for one lane per block: Metal runs these tile kernels with at least
    one lane, and a block of more lanes only uses a prefix of the scratch.
    """
    chunk_size = SCAN_ITEMS_PER_THREAD
    return (capacity + chunk_size - 1) // chunk_size + 1


@wp.func
def _active_count(num_elements: wp.array[int], max_elements: int) -> int:
    return wp.max(wp.min(num_elements[0], max_elements), 0)


@wp.kernel(enable_backward=False)
def _scan_chunk_sums_kernel_metal(
    counts: wp.array[int],
    num_elements: wp.array[int],
    max_elements: int,
    num_blocks: int,
    chunk_sums: wp.array[wp.int64],
):
    """Sum each chunk of active counts."""
    block_id, t = wp.tid()
    n = _active_count(num_elements, max_elements)
    chunk_size = wp.block_dim() * SCAN_ITEMS_PER_THREAD
    num_chunks = (n + chunk_size - 1) // chunk_size
    for chunk in range(block_id, num_chunks, num_blocks):
        base = chunk * chunk_size + t * SCAN_ITEMS_PER_THREAD
        thread_sum = int(0)
        for i in range(SCAN_ITEMS_PER_THREAD):
            idx = base + i
            if idx < n:
                thread_sum += counts[idx]
        chunk_total = wp.tile_sum(wp.tile(thread_sum))
        if t == 0:
            chunk_sums[chunk] = wp.int64(wp.tile_extract(chunk_total, 0))


@wp.kernel(enable_backward=False)
def _scan_chunk_offsets_kernel_metal(
    num_elements: wp.array[int],
    max_elements: int,
    chunk_offsets: wp.array[wp.int64],
    total: wp.array[int],
):
    """Exclusively scan the chunk sums in place with a single block and emit the grand total."""
    _block_id, t = wp.tid()
    n = _active_count(num_elements, max_elements)
    block_dim = wp.block_dim()
    chunk_size = block_dim * SCAN_ITEMS_PER_THREAD
    num_chunks = (n + chunk_size - 1) // chunk_size
    carry = int(0)
    for start in range(0, num_chunks, block_dim):
        idx = start + t
        value = int(0)
        if idx < num_chunks:
            value = int(chunk_offsets[idx])
        inclusive = wp.tile_scan_inclusive(wp.tile(value))
        if idx < num_chunks:
            chunk_offsets[idx] = wp.int64(carry + wp.untile(inclusive) - value)
        carry += wp.tile_extract(inclusive, block_dim - 1)
    if t == 0:
        total[0] = carry


@wp.kernel(enable_backward=False)
def _scan_apply_kernel_metal(
    counts: wp.array[int],
    num_elements: wp.array[int],
    max_elements: int,
    num_blocks: int,
    chunk_offsets: wp.array[wp.int64],
    prefix_sums: wp.array[int],
):
    """Write the exclusive prefix of every active count from its chunk offset."""
    block_id, t = wp.tid()
    n = _active_count(num_elements, max_elements)
    chunk_size = wp.block_dim() * SCAN_ITEMS_PER_THREAD
    num_chunks = (n + chunk_size - 1) // chunk_size
    for chunk in range(block_id, num_chunks, num_blocks):
        base = chunk * chunk_size + t * SCAN_ITEMS_PER_THREAD
        thread_sum = int(0)
        for i in range(SCAN_ITEMS_PER_THREAD):
            idx = base + i
            if idx < n:
                thread_sum += counts[idx]
        running = int(chunk_offsets[chunk]) + wp.untile(wp.tile_scan_exclusive(wp.tile(thread_sum)))
        for i in range(SCAN_ITEMS_PER_THREAD):
            idx = base + i
            if idx < n:
                prefix_sums[idx] = running
                running += counts[idx]


@wp.kernel(enable_backward=False)
def _scan_zero_scratch_kernel_metal(scratch: wp.array[wp.int64]):
    scratch[wp.tid()] = wp.int64(0)


def scan_with_total_metal(
    counts: wp.array[int],
    prefix_sums: wp.array[int],
    num_elements: wp.array[int],
    total: wp.array[int],
    scratch: wp.array[wp.int64],
):
    """Scan the first ``num_elements[0]`` counts on Metal and leave ``scratch`` zeroed."""
    device = counts.device
    capacity = counts.shape[0]
    wp.launch_tiled(
        _scan_chunk_sums_kernel_metal,
        dim=(SCAN_METAL_BLOCKS,),
        inputs=[counts, num_elements, capacity, SCAN_METAL_BLOCKS],
        outputs=[scratch],
        block_dim=SCAN_BLOCK_DIM,
        device=device,
        record_tape=False,
    )
    wp.launch_tiled(
        _scan_chunk_offsets_kernel_metal,
        dim=(1,),
        inputs=[num_elements, capacity],
        outputs=[scratch, total],
        block_dim=SCAN_BLOCK_DIM,
        device=device,
        record_tape=False,
    )
    wp.launch_tiled(
        _scan_apply_kernel_metal,
        dim=(SCAN_METAL_BLOCKS,),
        inputs=[counts, num_elements, capacity, SCAN_METAL_BLOCKS, scratch],
        outputs=[prefix_sums],
        block_dim=SCAN_BLOCK_DIM,
        device=device,
        record_tape=False,
    )
    wp.launch(
        _scan_zero_scratch_kernel_metal,
        dim=scratch.shape[0],
        outputs=[scratch],
        device=device,
        record_tape=False,
    )
