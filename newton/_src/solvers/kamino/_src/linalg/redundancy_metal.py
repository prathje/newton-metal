# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""KAMINO: Linear Algebra: Metal variants of the redundant-row detection kernels.

:class:`~.redundancy.RedundantRowShift` checks the dropped rows with a kernel that builds its
factor views as ``wp.array(ptr=get_float32_array_offset_ptr(L[wid], 0), ...)``. Warp's Metal
backend only builds such views from kernel array arguments, so on Metal the check runs this
copy, which takes the factor storage flattened with its row stride (the same views, the same
arithmetic). Its factorization uses the tile-free Metal RCM kernels
(:mod:`.factorize.llt_blocked_rcm_metal`). Kept in its own module so CPU/CUDA code generation
is unchanged.
"""

from __future__ import annotations

from functools import cache

import warp as wp

from ..core.math import FLOAT32_EPS
from .factorize._array_ptr import get_float32_array_offset_ptr
from .redundancy import (
    _CHECK_ITERATIONS,
    _CHECK_TILE,
    _ITERATE_SEED,
    _REFERENCE_MARGIN,
    _SHIFTED_ROW_MARGIN,
    _make_triangular_solves,
    _sync_threads,
)

__all__ = ["make_check_kernel_metal"]


@cache
def make_check_kernel_metal():
    """Metal copy of :func:`redundancy._make_check_kernel`.

    Identical except that the factor rows are passed as a flat view ``L_flat`` with their row stride
    ``L_ld``: Warp's Metal backend builds ``wp.array(ptr=...)`` views only from kernel array arguments,
    not from a row view ``L[wid]`` local.
    """
    tile = _CHECK_TILE
    forward, backward = _make_triangular_solves(1)

    @wp.kernel(module="unique", enable_backward=False)
    def _check_shifted_rows_metal(
        # Inputs:
        num_rows: wp.array[wp.int32],
        factor_dim: wp.array[wp.int32],
        num_kept: wp.array[wp.int32],
        order: wp.array2d[wp.int32],
        L_flat: wp.array[wp.float32],
        L_ld: wp.int32,
        diagonal: wp.array2d[wp.float32],
        reference: wp.array[wp.float32],
        threshold: wp.float32,
        # Scratch:
        X: wp.array3d[wp.float32],
        V: wp.array2d[wp.float32],
        # Outputs:
        pivot_rows: wp.array[wp.int32],
        eigenvalue_out: wp.array[wp.float32],
    ):
        wid, tid = wp.tid()
        threads = wp.block_dim()
        rows = num_rows[wid]
        n = factor_dim[wid]
        if n == 0:
            if tid == 0:
                pivot_rows[wid] = rows
                eigenvalue_out[wid] = 0.0
            return
        m = num_kept[wid]
        L_i = wp.array(ptr=get_float32_array_offset_ptr(L_flat, wid * L_ld), shape=(n, n), dtype=wp.float32)
        X_i = X[wid]
        V_i = V[wid]

        # A shifted row is independent if its Schur complement on the kept rows exceeds its shift
        # NOTE: The Schur complement of the shifted rows is the product of the trailing block of the factor with
        # its transpose, and its diagonal minus the shifts is the residual of each row on the span of the kept rows.
        independent = wp.int32(0)
        for k in range(m + tid, n, threads):
            schur = wp.float32(0.0)
            for c in range(m, k + 1):
                schur += L_i[k, c] * L_i[k, c]
            d = wp.max(diagonal[wid, order[wid, k]], FLOAT32_EPS)
            if not ((schur - (1.0 + FLOAT32_EPS) * d) / d <= _SHIFTED_ROW_MARGIN * threshold):
                independent += 1
        failed = wp.tile_sum(wp.tile(independent))[0]

        # Estimate the smallest eigenvalue of the Jacobi-scaled kept rows by inverse iterations
        # NOTE: The rows of the factor beyond the kept rows are out of bounds, and loaded as zeros by the solves.
        eigenvalue = wp.float32(1.0)
        if m > 0:
            L_kept = wp.array(ptr=get_float32_array_offset_ptr(L_flat, wid * L_ld), shape=(m, n), dtype=wp.float32)
            padded = ((m + tile - 1) // tile) * tile
            partial = wp.float32(0.0)
            for h in range(tid, m, threads):
                value = wp.randf(wp.rand_init(_ITERATE_SEED, h)) - 0.5
                V_i[h] = value
                partial += value * value
            inv_norm = 1.0 / wp.sqrt(wp.tile_sum(wp.tile(partial))[0])
            rayleigh = wp.float32(0.0)
            for _iteration in range(_CHECK_ITERATIONS):
                for h in range(tid, padded, threads):
                    value = wp.float32(0.0)
                    if h < m:
                        value = wp.sqrt(wp.max(diagonal[wid, order[wid, h]], FLOAT32_EPS)) * V_i[h] * inv_norm
                    X_i[h, 0] = value
                _sync_threads()
                forward(L_kept, X_i, m, tid)
                backward(L_kept, X_i, m, tid)
                _sync_threads()

                # Accumulate the Rayleigh quotient of the inverse
                quotient = wp.float32(0.0)
                norm = wp.float32(0.0)
                for h in range(tid, m, threads):
                    x = V_i[h] * inv_norm
                    z = wp.sqrt(wp.max(diagonal[wid, order[wid, h]], FLOAT32_EPS)) * X_i[h, 0]
                    quotient += x * z
                    norm += z * z
                    V_i[h] = z
                rayleigh = wp.tile_sum(wp.tile(quotient))[0]
                inv_norm = 1.0 / wp.sqrt(wp.tile_sum(wp.tile(norm))[0])

            # NOTE: The regularization of the checked block lifts its Jacobi-scaled eigenvalues by `FLOAT32_EPS`
            eigenvalue = 1.0 / rayleigh - FLOAT32_EPS

        # The kept rows are dependent if the smallest eigenvalue is small, or much smaller than its reference
        limit = threshold
        if reference[wid] > 0.0:
            limit = wp.min(threshold, _REFERENCE_MARGIN * reference[wid])
        if not (eigenvalue >= limit):
            failed += 1

        # Select the world for a new elimination
        if tid == 0:
            pivot_rows[wid] = wp.where(failed > 0, rows, 0)
            eigenvalue_out[wid] = eigenvalue

    return _check_shifted_rows_metal
