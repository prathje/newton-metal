# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""KAMINO: Linear Algebra: Metal variant of the redundant-row check.

:class:`~.redundancy.RedundantRowShift` factorizes the shifted block of each world and checks its
dropped rows from the factor, with kernels built on 32x32 tiles. Warp's Metal backend keeps a tile in
each thread's private memory and runs a tile kernel with one working thread per block, so the check
of a 180-row block took 15 ms there. The kernel here factorizes and checks each block with one
threadgroup:

1. left-looking Cholesky with 32-column panels: lane ``c`` of each SIMD group owns column ``c`` of
   the panel for 4 rows at a time, the previous panels are staged in threadgroup memory, and the
   diagonal block and the rows below it are eliminated column by column across the lanes;
2. SIMD group 0 checks the Schur complements of the shifted rows, and runs the inverse iterations
   with one lane per row of a tile.

It keeps the operations of the tile kernels and, for each entry, their order (tiles and columns
ascending, one subtraction per tile, sums over the rows ascending), and skips the tiles that are
zero in the pattern of the factor. Its factors, decisions and eigenvalues are the same bits as those
of the tile-free factorization (:mod:`.factorize.llt_blocked_rcm_metal`) and the tile check kernel.

One case differs from the CPU: a kept row that depends exactly on the others can leave a zero on the diagonal of
the factor. The tile solves of Warp's CPU backend skip the division by a zero diagonal, so the CPU estimates a
finite eigenvalue and can pass the dependent rows. The division here gives an infinity or a NaN, which fails the check.

The kernel is MSL source dispatched through Warp's Metal dispatcher, so it is recorded into captured
graphs like any Warp launch. Nothing here runs on CPU or CUDA.
"""

from __future__ import annotations

import struct

import warp as wp

from ..core.math import FLOAT32_EPS
from .factorize.llt_wide_metal import _slice

__all__ = ["check_blocks_metal"]


_CHECK_MSL = r"""
#include <metal_stdlib>
using namespace metal;

// Fused operations are explicit: Warp's generated kernels round each product and sum on its own
#pragma clang fp contract(off)

#define NSG (TG / 32)
#define EPS as_type<float>(EPS_BITS)
#define SG_SYNC simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)
#define TG_SYNC threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)

// Warp's random number generator (`wp.rand_init(seed, offset)` and `wp.randf`)
static inline uint rand_pcg(uint state)
{
    const uint b = state * 747796405u + 2891336453u;
    const uint c = ((b >> ((b >> 28u) + 4u)) ^ b) * 277803737u;
    return (c >> 22u) ^ c;
}

static inline float iterate_seed(int h)
{
    const uint state = rand_pcg(rand_pcg(uint(SEED) + rand_pcg(uint(h))));
    return (state >> 8) * (1.0f / 16777216.0f) - 0.5f;
}

static inline int load_flag(device const atomic_int* flags, int i)
{
    return atomic_load_explicit(flags + i, memory_order_relaxed);
}

static inline void store_flag(device atomic_int* flags, int i, int value)
{
    atomic_store_explicit(flags + i, value, memory_order_relaxed);
}

kernel void kamino_check_redundant_rows(device const int* num_rows [[buffer(0)]],
                                        device const int* selected [[buffer(1)]],
                                        device const int* initialized [[buffer(2)]],
                                        device const int* shifted_all [[buffer(3)]],
                                        device const int* ordering_all [[buffer(4)]],
                                        device const int* ld [[buffer(5)]],
                                        device const int* row_offset [[buffer(6)]],
                                        device const float* A_all [[buffer(7)]],
                                        device const float* diagonal_all [[buffer(8)]],
                                        device const float* reference [[buffer(9)]],
                                        device int* factor_dim [[buffer(10)]],
                                        device int* num_kept [[buffer(11)]],
                                        device int* order_all [[buffer(12)]],
                                        device atomic_int* pattern_all [[buffer(13)]],
                                        device float* L_all [[buffer(14)]],
                                        device float* X_all [[buffer(15)]],
                                        device float* V_all [[buffer(16)]],
                                        device int* pivot_rows [[buffer(17)]],
                                        device float* eigenvalue_out [[buffer(18)]],
                                        constant int* strides [[buffer(19)]],
                                        constant float& threshold [[buffer(20)]],
                                        uint w [[threadgroup_position_in_grid]],
                                        uint t [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float T[32 * 33];  // a diagonal tile (row stride 33)
    threadgroup float P[32 * 33];  // a tile of the factor, transposed
    threadgroup int kept_shared;

    // Worlds that were never eliminated fail the check, and those not selected have no rows to check
    const int n = initialized[w] != 0 && selected[w] > 0 ? num_rows[w] : 0;
    if (n <= 0) {
        if (t == 0) {
            factor_dim[w] = 0;
            num_kept[w] = 0;
            pivot_rows[w] = num_rows[w];
            eigenvalue_out[w] = 0.0f;
        }
        return;
    }
    device const int* shifted = shifted_all + (long)w * strides[0];
    device const int* ordering = ordering_all + (long)w * strides[0];
    device const float* A = A_all + (long)w * strides[1] + (long)row_offset[w] * (ld[w] + 1) * strides[2];
    device const float* diagonal = diagonal_all + (long)w * strides[3];
    device int* order = order_all + (long)w * strides[4];
    device atomic_int* pattern = pattern_all + (long)w * strides[5];
    device float* L = L_all + (long)w * strides[6];
    device float* X = X_all + (long)w * strides[7];
    device float* V = V_all + (long)w * strides[8];
    const long row_step = (long)ld[w] * strides[2];
    const int tiles = (n + 31) / 32;
    const int c = int(lane);

    ///
    // 1. Order the kept rows first and the shifted rows last, each in the order of `ordering`
    ///
    if (sg == 0) {
        int kept = 0;
        for (int i = c; i < n; i += 32) {
            kept += shifted[i] != 0 ? 0 : 1;
        }
        kept = simd_sum(kept);
        int next_kept = 0;
        int next_shifted = kept;
        for (int h0 = 0; h0 < n; h0 += 32) {
            const bool valid = h0 + c < n;
            const int i = valid ? ordering[h0 + c] : 0;
            const int is_shifted = valid && shifted[i] != 0 ? 1 : 0;
            const int is_kept = valid ? 1 - is_shifted : 0;
            const int before_shifted = next_shifted + simd_prefix_exclusive_sum(is_shifted);
            const int before_kept = next_kept + simd_prefix_exclusive_sum(is_kept);
            if (valid) {
                order[is_shifted != 0 ? before_shifted : before_kept] = i;
            }
            next_kept += simd_sum(is_kept);
            next_shifted += simd_sum(is_shifted);
        }
        if (c == 0) {
            kept_shared = kept;
            factor_dim[w] = n;
            num_kept[w] = kept;
        }
    }
    for (int e = int(t); e < tiles * tiles; e += TG) {
        store_flag(pattern, e, 0);
    }
    TG_SYNC;
    const int m = kept_shared;

    ///
    // 2. Copy the lower triangle of the ordered block, shifted on its diagonal, and mark its non-zero tiles
    ///
    for (int row = int(sg); row < n; row += NSG) {
        const int i = order[row];
        for (int col = c; col <= row; col += 32) {
            const int j = order[col];
            float value;
            if (row == col) {
                // NOTE: The regularization keeps the factorization finite when the elimination misses a dependent row
                const float d = diagonal[i];
                value = d + EPS * max(d, EPS) + (shifted[i] != 0 ? max(d, EPS) : 0.0f);
            } else {
                value = A[max(i, j) * row_step + (long)min(i, j) * strides[2]];
            }
            L[(long)row * n + col] = value;
            // The factorization keeps the diagonal tiles in any case
            if (value != 0.0f || row == col) {
                store_flag(pattern, (row / 32) * tiles + col / 32, 1);
            }
        }
    }
    // Eliminating column j fills the tiles (i, k) of the rows i > k > j with non-zero tiles in column j
    for (int j = 0; j + 2 < tiles; ++j) {
        TG_SYNC;
        for (int i = j + 2 + int(t); i < tiles; i += TG) {
            if (load_flag(pattern, i * tiles + j) == 0) {
                continue;
            }
            for (int k = j + 1; k < i; ++k) {
                if (load_flag(pattern, k * tiles + j) != 0) {
                    store_flag(pattern, i * tiles + k, 1);
                }
            }
        }
    }
    TG_SYNC;

    ///
    // 3. Cholesky factorization of the block, in place
    ///
    for (int tk = 0; tk < tiles; ++tk) {
        const int k0 = 32 * tk;
        const int kv = min(32, n - k0);
        const int groups = (n - k0 + 3) / 4;

        // Panel update: L[i, k0 + c] = A[i, k0 + c] - sum_tj L[i, tj] . L[k0 + c, tj], where a SIMD group
        // takes 4 rows (of the same tile) at a time. The tiles outside of the pattern hold zeros.
        for (int tj = 0; tj < tk; ++tj) {
            if (load_flag(pattern, tk * tiles + tj) == 0) {
                continue;
            }
            const int j0 = 32 * tj;
            TG_SYNC;
            for (int e = int(t); e < 32 * 32; e += TG) {
                const int cc = e >> 5;
                const int jj = e & 31;
                P[jj * 33 + cc] = cc < kv ? L[(long)(k0 + cc) * n + j0 + jj] : 0.0f;
            }
            TG_SYNC;
            for (int g = int(sg); g < groups; g += NSG) {
                const int ti = tk + g / 8;
                if (load_flag(pattern, ti * tiles + tj) == 0 || load_flag(pattern, ti * tiles + tk) == 0) {
                    continue;
                }
                float li[4];
                float acc[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    li[u] = L[(long)min(k0 + 4 * g + u, n - 1) * n + j0 + c];
                    acc[u] = 0.0f;
                }
#pragma unroll
                for (int jj = 0; jj < 32; ++jj) {
                    const float pj = P[jj * 33 + c];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        acc[u] = fma(simd_shuffle(li[u], ushort(jj)), pj, acc[u]);
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int i = k0 + 4 * g + u;
                    if (i < n && c < kv) {
                        L[(long)i * n + k0 + c] = L[(long)i * n + k0 + c] - acc[u];
                    }
                }
            }
        }
        TG_SYNC;

        // Diagonal tile: lane r of SIMD group 0 holds row r, padded with the identity
        if (sg == 0) {
            const int r = c;
            device const float* row = L + (long)(k0 + min(r, kv - 1)) * n + k0;
@LOAD_ROW@
@CHOLESKY@
@STORE_ROW@
        }
        TG_SYNC;

        // Rows below: X L_kk^T = L[i, k0:], column by column, where lane c owns column c of 4 rows at a time
        {
            const float dc = T[c * 33 + c];
            for (int g = 8 + int(sg); g < groups; g += NSG) {
                if (load_flag(pattern, (tk + g / 8) * tiles + tk) == 0) {
                    continue;
                }
                float x[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    x[u] = L[(long)min(k0 + 4 * g + u, n - 1) * n + k0 + c];
                }
#pragma unroll
                for (int k = 0; k < 32; ++k) {
                    const float lck = T[c * 33 + k];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (c == k) {
                            x[u] = dc != 0.0f ? x[u] / dc : x[u];
                        }
                        const float y = simd_shuffle(x[u], ushort(k));
                        if (c > k) {
                            x[u] = x[u] - lck * y;
                        }
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int i = k0 + 4 * g + u;
                    if (i < n) {
                        L[(long)i * n + k0 + c] = x[u];
                    }
                }
            }
        }
        TG_SYNC;
    }

    // The remaining work fits one SIMD group
    if (sg != 0) {
        return;
    }
    ///
    // 4. Independent shifted rows: their Schur complement on the kept rows exceeds their shift
    ///
    int failed = 0;
    for (int k = m + c; k < n; k += 32) {
        float schur = 0.0f;
        for (int j = m; j <= k; ++j) {
            const float l = L[(long)k * n + j];
            schur += l * l;
        }
        const float d = max(diagonal[order[k]], EPS);
        if (!((schur - (1.0f + EPS) * d) / d <= SHIFTED_ROW_MARGIN * threshold)) {
            failed += 1;
        }
    }
    failed = simd_sum(failed);

    ///
    // 5. Smallest eigenvalue of the Jacobi-scaled kept rows by inverse iterations
    ///
    float eigenvalue = 1.0f;
    if (m > 0) {
        const int kept_tiles = (m + 31) / 32;
        float partial = 0.0f;
        for (int h0 = 0; h0 < m; h0 += 32) {
            const float v = h0 + c < m ? iterate_seed(h0 + c) : 0.0f;
            if (h0 + c < m) {
                V[h0 + c] = v;
            }
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float vk = simd_shuffle(v, ushort(k));
                partial += vk * vk;
            }
        }
        float inv_norm = 1.0f / sqrt(partial);
        float rayleigh = 0.0f;
        for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
            SG_SYNC;
            for (int h = c; h < m; h += 32) {
                X[h] = sqrt(max(diagonal[order[h]], EPS)) * V[h] * inv_norm;
            }

            // Forward substitution: lane r owns row r of a tile
            for (int ti = 0; ti < kept_tiles; ++ti) {
                const int i0 = 32 * ti;
                const int kv = min(32, m - i0);
                const int r = c;
                SG_SYNC;
                float y = r < kv ? X[i0 + r] : 0.0f;
                for (int tj = 0; tj < ti; ++tj) {
                    if (load_flag(pattern, ti * tiles + tj) == 0) {
                        continue;
                    }
                    device const float* l = L + (long)(i0 + min(r, kv - 1)) * n + 32 * tj;
                    const float xl = X[32 * tj + c];
                    float s = 0.0f;
#pragma unroll
                    for (int q = 0; q < 32; ++q) {
                        s = fma(l[q], simd_shuffle(xl, ushort(q)), s);
                    }
                    y = r < kv ? y - s : 0.0f;
                }
                device const float* row = L + (long)(i0 + min(r, kv - 1)) * n + i0;
@LOAD_ROW@
@FORWARD@
                if (r < kv) {
                    X[i0 + r] = y;
                }
            }

            // Backward substitution: lane r owns column r of a tile
            for (int ti = kept_tiles - 1; ti >= 0; --ti) {
                const int i0 = 32 * ti;
                const int kv = min(32, m - i0);
                const int r = c;
                SG_SYNC;
                float y = r < kv ? X[i0 + r] : 0.0f;
                for (int tj = ti + 1; tj < kept_tiles; ++tj) {
                    if (load_flag(pattern, tj * tiles + ti) == 0) {
                        continue;
                    }
                    const int j0 = 32 * tj;
                    const int jv = min(32, m - j0);
                    const float xl = c < jv ? X[j0 + c] : 0.0f;
                    float s = 0.0f;
#pragma unroll
                    for (int q = 0; q < 32; ++q) {
                        const float l = q < jv ? L[(long)(j0 + q) * n + i0 + r] : 0.0f;
                        s = fma(l, simd_shuffle(xl, ushort(q)), s);
                    }
                    y = r < kv ? y - s : 0.0f;
                }
                // The columns of the tile are staged as rows, with zeros on and above the diagonal
                for (int q = 0; q < 32; ++q) {
                    const float l = (q < kv && r < kv) ? L[(long)(i0 + q) * n + i0 + r] : (q == r ? 1.0f : 0.0f);
                    P[r * 33 + q] = l;
                }
                SG_SYNC;
@BACKWARD@
                if (r < kv) {
                    X[i0 + r] = y;
                }
            }
            SG_SYNC;

            // Accumulate the Rayleigh quotient of the inverse
            float quotient = 0.0f;
            float norm = 0.0f;
            for (int h0 = 0; h0 < m; h0 += 32) {
                const int h = h0 + c;
                float x = 0.0f;
                float z = 0.0f;
                if (h < m) {
                    x = V[h] * inv_norm;
                    z = sqrt(max(diagonal[order[h]], EPS)) * X[h];
                    V[h] = z;
                }
#pragma unroll
                for (int k = 0; k < 32; ++k) {
                    const float zk = simd_shuffle(z, ushort(k));
                    quotient += simd_shuffle(x, ushort(k)) * zk;
                    norm += zk * zk;
                }
            }
            rayleigh = quotient;
            inv_norm = 1.0f / sqrt(norm);
        }

        // NOTE: The regularization of the checked block lifts its Jacobi-scaled eigenvalues by EPS
        eigenvalue = 1.0f / rayleigh - EPS;
    }

    if (lane == 0) {
        // The kept rows are dependent if the smallest eigenvalue is small, or much smaller than its reference
        float limit = threshold;
        if (reference[w] > 0.0f) {
            limit = min(threshold, REFERENCE_MARGIN * reference[w]);
        }
        if (!(eigenvalue >= limit)) {
            failed += 1;
        }
        pivot_rows[w] = failed > 0 ? num_rows[w] : 0;
        eigenvalue_out[w] = eigenvalue;
    }
}
"""


def _tile_code() -> dict[str, str]:
    """Straight-line MSL of the 32x32 tile operations, whose rows stay in registers."""
    load = ["float d = 0.0f;"]
    load += [f"float x{k} = (r < kv && {k} < kv) ? row[{k}] : (r == {k} ? 1.0f : 0.0f);" for k in range(32)]

    # Lane r holds row r. The entry (r, c) gets the subtractions of the columns k < c in ascending order.
    cholesky = []
    for k in range(32):
        cholesky += [
            f"d = sqrt(simd_shuffle(x{k}, ushort({k})));",
            f"x{k} = r == {k} ? d : (r > {k} ? x{k} * (1.0f / d) : x{k});",
        ]
        cholesky += [f"x{c} = x{c} - x{k} * simd_shuffle(x{k}, ushort({c}));" for c in range(k + 1, 32)]
    store = [f"T[r * 33 + {k}] = r >= {k} ? x{k} : 0.0f;" for k in range(32)]
    store += [
        f"if (r < kv && {k} < kv) {{ L[(long)(k0 + r) * n + k0 + {k}] = r >= {k} ? x{k} : 0.0f; }}" for k in range(32)
    ]

    # Lane r holds the right-hand side of row r, and gets the subtractions of the rows k < r in ascending order
    forward = []
    for k in range(32):
        forward += [
            f"if (r == {k}) {{ y = y / x{k}; }}",
            f"d = simd_shuffle(y, ushort({k}));",
            f"if (r > {k}) {{ y = fma(-x{k}, d, y); }}",
        ]

    # The subtractions of the rows k > r in ascending order start with the last solved row: a serial chain,
    # which every lane runs with the solved rows in registers
    backward = [f"float y{k} = simd_shuffle(y, ushort({k}));" for k in range(32)]
    for r in range(31, -1, -1):
        backward += [f"y{r} = fma(-P[{r * 33 + k}], y{k}, y{r});" for k in range(r + 1, 32)]
        backward += [f"y{r} = y{r} / P[{r * 33 + r}];"]
        backward += [f"if (r == {r}) {{ y = y{r}; }}"]
    blocks = {"LOAD_ROW": load, "CHOLESKY": cholesky, "STORE_ROW": store, "FORWARD": forward, "BACKWARD": backward}
    return {name: "\n".join(lines) for name, lines in blocks.items()}


_PSO_CACHE: dict = {}


def _pso(tg: int):
    """Return the pipeline for at most ``tg`` threads per world, and its number of threads per world."""
    from warp._src.metal_dispatch import get_dispatcher  # noqa: PLC0415

    from . import redundancy as r  # noqa: PLC0415

    cached = _PSO_CACHE.get(tg)
    if cached is not None:
        return cached
    if r._FACTOR_BLOCK_SIZE != 32 or r._CHECK_TILE != 32:
        raise ValueError("The Metal redundancy check requires tiles of 32 rows.")
    defines = {
        "EPS_BITS": f"{struct.unpack('<I', struct.pack('<f', float(FLOAT32_EPS)))[0]}u",
        "ITERATIONS": int(r._CHECK_ITERATIONS),
        "SEED": int(r._ITERATE_SEED),
        "SHIFTED_ROW_MARGIN": f"{float(r._SHIFTED_ROW_MARGIN)!r}f",
        "REFERENCE_MARGIN": f"{float(r._REFERENCE_MARGIN)!r}f",
    }
    source = _CHECK_MSL
    for name, code in _tile_code().items():
        source = source.replace(f"@{name}@", code)
    source = "".join(f"#define {k} {v}\n" for k, v in defines.items()) + source

    # The results do not depend on the number of threads: use fewer on GPUs whose limit for this kernel is lower
    threads = tg
    while True:
        pso = get_dispatcher().compile(f"#define TG {threads}\n{source}", "kamino_check_redundant_rows")
        limit, width = int(pso.maxTotalThreadsPerThreadgroup()), int(pso.threadExecutionWidth())
        if width != 32:
            raise RuntimeError(f"Kamino redundancy check: the kernel needs SIMD groups of 32 threads, got {width}")
        if threads <= limit:
            break
        if threads <= 32:
            raise RuntimeError(f"Kamino redundancy check: the kernel allows at most {limit} threads per threadgroup")
        threads //= 2
    _PSO_CACHE[tg] = (pso, threads)
    return pso, threads


def check_blocks_metal(
    num_worlds: int,
    # Inputs:
    num_rows: wp.array[wp.int32],
    selected: wp.array[wp.int32],
    initialized: wp.array[wp.int32],
    shifted: wp.array2d[wp.int32],
    ordering: wp.array[wp.int32],
    ld: wp.array[wp.int32],
    row_offset: wp.array[wp.int32],
    A: wp.array2d[wp.float32],
    diagonal: wp.array2d[wp.float32],
    reference: wp.array[wp.float32],
    threshold: float,
    # Scratch:
    factor_dim: wp.array[wp.int32],
    num_kept: wp.array[wp.int32],
    order: wp.array2d[wp.int32],
    tile_pattern: wp.array[wp.int32],
    L: wp.array2d[wp.float32],
    X: wp.array3d[wp.float32],
    V: wp.array2d[wp.float32],
    # Outputs:
    pivot_rows: wp.array[wp.int32],
    eigenvalue: wp.array[wp.float32],
) -> None:
    """Order, factorize and check the shifted blocks of the ``selected`` worlds (Metal only), as the kernels
    :func:`.redundancy._order_shifted_rows_last`, :func:`.redundancy._copy_shifted_block`, the factorization and
    :func:`.redundancy._make_check_kernel` do. ``ordering`` holds the rows of each world with the stride of
    ``shifted``, and ``tile_pattern`` the tiles of each world with an equal stride."""
    from warp._src.metal_dispatch import get_dispatcher  # noqa: PLC0415

    for array in (shifted, diagonal, order, L, X, V):
        if not array.is_contiguous:
            raise ValueError("Kamino redundancy check: expected contiguous arrays.")
    # The kernel indexes these without a stride
    for array in (num_rows, selected, initialized, ordering, ld, row_offset, reference):
        if array.ndim != 1 or not array.is_contiguous:
            raise ValueError(
                f"Kamino redundancy check: expected contiguous 1-D arrays, got shape {array.shape} "
                f"with strides {array.strides}."
            )
    # Like the wide factorization: more threads per world while there are fewer worlds than GPU cores. The blocks
    # of a single tile only have work for a few SIMD groups.
    pso, tg = _pso(128 if order.shape[1] <= 32 else (512 if num_worlds <= 32 else 256))
    strides = struct.pack(
        "<9i",
        shifted.strides[0] // 4,
        A.strides[0] // 4,
        A.strides[1] // 4,
        diagonal.strides[0] // 4,
        order.strides[0] // 4,
        tile_pattern.shape[0] // num_worlds,
        L.strides[0] // 4,
        X.strides[0] // 4,
        V.strides[0] // 4,
    )
    inputs = [num_rows, selected, initialized, shifted, ordering, ld, row_offset, A, diagonal, reference]
    scratch = [factor_dim, num_kept, order, tile_pattern, L, X, V]
    outputs = [pivot_rows, eigenvalue]
    get_dispatcher().dispatch(
        pso,
        [*(_slice(a) for a in inputs + scratch + outputs), (strides, len(strides)), (struct.pack("<f", threshold), 4)],
        (tg * num_worlds, 1, 1),
        (tg, 1, 1),
        binding_modes=["r"] * len(inputs) + ["rw"] * len(scratch) + ["w"] * len(outputs) + [None, None],
    )
