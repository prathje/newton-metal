# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Metal-only comparisons for Kamino's lane-parallel Metal code paths.

- :class:`LLTBlockedSolver` uses the lane-parallel ``llt_lanes`` kernels on Metal; its factor and
  solution must match the blocked tile kernels on CPU.
- The accelerated PADMM projection kernel runs with 32 lanes per world on Metal. With more constraint
  rows than lanes each lane handles several rows; the result must match a one-lane launch (the
  serial sweep the CPU runs) and the CPU solve.
- The SCC dense colored PGS kernel runs as one threadgroup of 64..1024 threads per world on Metal
  (row-owned velocity update, ``scc/kernels_metal.py``). On one problem it must reproduce the one-lane
  CUDA/CPU kernel bit for bit, and match the CPU solve within tolerance.
- The bilateral-unilateral response (sparse Schur SCC) runs one thread per column on Metal and skips
  exactly-zero terms (RCM tile mask, zero coupling rows, all-zero solution tiles); it must match the
  one-lane kernel bit for bit and the CPU kernel within tolerance.
- :class:`LLTBlockedRCMSolver` uses tile-free factorize/solve kernels on Metal
  (``llt_blocked_rcm_metal``) and an in-order RCM traversal (``rcm_batch_metal``); permutation, factor
  and solutions are bit-identical to CPU.
- The general sparse PGS kernel runs as one 256-thread threadgroup per world on Metal for a few worlds
  (wide blocks),
  the contact-only one with 64 threads; lanes accumulate with atomics, so both must match one lane and
  CPU within tolerance.
"""

import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
import newton._src.solvers.kamino.config as kamino_config
from newton._src.solvers.kamino._src.core.model import ModelKamino
from newton._src.solvers.kamino._src.dynamics.dual import DualProblem
from newton._src.solvers.kamino._src.linalg.core import DenseLinearOperatorData, DenseSquareMultiLinearInfo
from newton._src.solvers.kamino._src.linalg.factorize.llt_blocked_rcm_solver import LLTBlockedRCMSolver
from newton._src.solvers.kamino._src.linalg.linear import LLTBlockedSolver
from newton._src.solvers.kamino._src.solvers.common import WarmStartMode
from newton._src.solvers.kamino._src.solvers.padmm import PADMMSolver, PADMMWarmStartMode, metal_fused
from newton._src.solvers.kamino._src.solvers.scc import SCCSolver
from newton._src.solvers.kamino._src.solvers.scc import sparse as scc_sparse
from newton._src.solvers.kamino._src.solvers.scc.kernels import (
    _solve_bilateral_unilateral_response,
    _solve_scc_inequalities_colored_pgs,
)
from newton._src.solvers.kamino._src.solvers.scc.kernels_metal import _solve_bilateral_unilateral_response_columns
from newton._src.solvers.kamino.solver_kamino import SolverKamino
from newton.tests.kamino import setup_tests, test_context
from newton.tests.kamino import test_kamino_solver_kamino_joint_friction as joint_friction
from newton.tests.kamino.test_kamino_solvers_padmm import TestSetup
from newton.tests.kamino.test_kamino_solvers_scc import _build_five_box_stack, _build_reduced_kapla_tower
from newton.tests.kamino.utils.make import make_containers, update_containers
from newton.tests.kamino.utils.rand import RandomProblemLLT
from newton.tests.utils import basics


def _block_rows(blocks, row_size=None):
    """One flattened (row-major) block per row, zero-padded: Kamino's 2-D dense matrix storage."""
    flat = [np.asarray(b, np.float32).ravel() for b in blocks]
    width = max([row_size or 0] + [f.size for f in flat] + [1])
    rows = np.zeros((len(flat), width), np.float32)
    for k, f in enumerate(flat):
        rows[k, : f.size] = f
    return rows


def _metal_device():
    for d in wp.get_devices():
        if getattr(d, "is_metal", False):
            return d
    return None


def _llt_on(device, dims, maxdims):
    problem = RandomProblemLLT(
        dims=dims, maxdims=maxdims, seed=5, np_dtype=np.float32, wp_dtype=wp.float32, device=device
    )
    opinfo = DenseSquareMultiLinearInfo()
    opinfo.finalize(dimensions=problem.maxdims, dtype=wp.float32, device=device)
    operator = DenseLinearOperatorData(info=opinfo, mat=problem.A_wp)
    llt = LLTBlockedSolver(operator=operator, device=device)
    operator.info.dim.assign(dims)
    llt.compute(A=problem.A_wp)
    x = wp.zeros_like(problem.b_wp)
    llt.solve(b=problem.b_wp, x=x)
    return llt.L.numpy(), x.numpy(), problem.b_wp.numpy()


def _padmm_builder():
    # Four-bar linkage plus two box stacks in one world: more than 32 constraint rows.
    builder = basics.build_boxes_fourbar()
    basics.build_boxes_stacked_on_plane(builder=builder, z_offset=2.0, ground=False, new_world=False)
    basics.build_boxes_stacked_on_plane(builder=builder, z_offset=4.0, ground=False, new_world=False)
    return builder


def _padmm_solve(device, block_dim=None, fused=None, builder_fn=_padmm_builder, captured=False, **config_overrides):
    """One accelerated PADMM solve; ``fused`` forces (True) or disables (False) the fused Metal loop."""
    orig = PADMMSolver._project_dual_convergence_accel_block_dim
    if block_dim is not None:
        PADMMSolver._project_dual_convergence_accel_block_dim = lambda self: block_dim
    patch = mock.patch.object(metal_fused, "fused_padmm_enabled", return_value=bool(fused))
    try:
        if fused is not None:
            patch.start()
        test = TestSetup(builder_fn=builder_fn, max_world_contacts=64, device=device)
        config = PADMMSolver.Config()
        config.primal_tolerance = config.dual_tolerance = 1e-6
        config.max_iterations = 300
        for name, value in config_overrides.items():
            setattr(config, name, value)
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.NONE,
            use_acceleration=True,
        )
        test.build()
        solver.reset()
        solver.coldstart()
        if captured:
            with wp.ScopedCapture(device=device) as capture:
                solver.solve(problem=test.problem)
            wp.capture_launch(capture.graph)
        else:
            solver.solve(problem=test.problem)
        return (
            solver.data.status.numpy(),
            solver.data.solution.lambdas.numpy(),
            int(test.problem.data.dim.numpy().max()),
            solver,
            test,
        )
    finally:
        if fused is not None:
            patch.stop()
        PADMMSolver._project_dual_convergence_accel_block_dim = orig


def _padmm_stacks_builder():
    # Box stacks without kinematic loops (a unique solution without redundant-row detection).
    builder = basics.build_box_on_plane()
    basics.build_boxes_stacked_on_plane(builder=builder, z_offset=2.0, ground=False, new_world=False)
    basics.build_boxes_stacked_on_plane(builder=builder, z_offset=4.0, ground=False, new_world=False)
    return builder


def _padmm_mixed_worlds_builder():
    # Worlds that converge after different iteration counts (and one with joint rows only).
    builder = newton.ModelBuilder()
    builder.add_world(_padmm_builder())
    builder.add_world(basics.build_box_on_plane())
    builder.add_world(basics.build_boxes_fourbar())
    return builder


def _scc_pgs_builders():
    def stacks():
        builder = newton.ModelBuilder()
        builder.replicate(builder=_build_five_box_stack(), world_count=3)
        return builder

    def kapla():
        return _build_reduced_kapla_tower(layer_count=3)[0]

    def mixed_worlds():
        # Worlds of 60 / 56 / 240 rows (not powers of two) in one launch.
        builder = newton.ModelBuilder()
        builder.add_world(_build_five_box_stack())
        builder.add_world(_padmm_builder())
        builder.add_world(_build_reduced_kapla_tower(layer_count=2)[0])
        return builder

    # name -> (builder, forced block width or None for the solver's choice, check CPU world totals,
    #          Warp coop tiles on)
    return {
        "five_box_stacks": (stacks, None, True, True),
        "fourbar_and_boxes": (_padmm_builder, None, True, True),
        # 64 threads for a few hundred rows: every thread owns several rows.
        "kapla_tower_64_threads": (kapla, 64, True, True),
        # CPU emits world 0's contacts in another order, so its 40-iteration PGS stops at a
        # different unconverged iterate (0.1547 vs 0.1487; both reach 0.14715 = 15 g dt with
        # 1000+ iterations): no CPU totals check here.
        "mixed_worlds": (mixed_worlds, None, False, True),
        # Warp keeps the serial model (block_dim() == 1): lane 0 must sweep the world alone.
        "five_box_stacks_coop_tiles_off": (stacks, 256, True, False),
    }


def _scc_pgs_problem(device, builder_fn):
    """A dense SCC problem with contacts (and, for the four-bar, bilateral joint rows)."""
    model = ModelKamino.from_newton(builder_fn().finalize(device=device))
    model, data, state, limits, detector, jacobians = make_containers(
        model=model, max_world_contacts=256, sparse=False, dt=1.0e-3
    )
    update_containers(model, data, state, limits, detector, jacobians)
    problem = DualProblem(
        model=model,
        data=data,
        limits=limits,
        contacts=detector.contacts,
        jacobians=jacobians,
        solver=LLTBlockedSolver,
        sparse=False,
    )
    problem.build(model=model, data=data, limits=limits, contacts=detector.contacts, jacobians=jacobians)
    solver = SCCSolver(
        model=model,
        data=data,
        limits=limits,
        contacts=detector.contacts,
        jacobians=jacobians,
        config=kamino_config.SCCSolverConfig(
            unilateral_solver="pgs",
            max_alternating_iterations=40,
            inequality_sweeps_per_iteration=2,
            tolerance=1e-6,
            regularization=1e-6,
        ),
        warmstart=WarmStartMode.NONE,
    )
    return problem, solver


def _scc_pgs_solve(problem, solver, kernel=None, threads_per_world=None):
    """Solve with an overridden dense PGS kernel / block width; returns (lambdas, v_aug, kernel launches)."""
    launches = [0]
    if threads_per_world is not None:
        solver._dense_pgs_threads_per_world = lambda: threads_per_world
    chosen = kernel or solver._dense_pgs_kernel()

    def _kernel():
        launches[0] += 1
        return chosen

    solver._dense_pgs_kernel = _kernel
    if chosen is _solve_scc_inequalities_colored_pgs:
        # The CUDA/CPU kernel reads the operator directly (no transposed copy).
        solver._dense_pgs_operator = lambda _problem, D: (D,)
    try:
        solver.reset()
        solver.coldstart()
        solver.solve(problem)
        return solver.data.solution.lambdas.numpy(), solver.data.state.v_aug.numpy(), launches[0]
    finally:
        del solver._dense_pgs_kernel
        solver.__dict__.pop("_dense_pgs_threads_per_world", None)
        solver.__dict__.pop("_dense_pgs_operator", None)


def _response_problem(device, block_sparse=False, failed=False):
    """Two worlds of bilateral-unilateral response inputs.

    ``block_sparse``: the factor is zero outside a random 8x8-tile mask (as the
    RCM factorization leaves it) and some coupling columns are zero or start
    with zero rows; the Metal kernel then skips those terms.
    ``failed``: world 0 has NaN pivots (a failed factorization), world 1 a zero
    pivot; the NaNs must reach the entries they reach in the one-lane kernel.
    """
    rng = np.random.default_rng(11)
    njc, nu = [37, 9], [50, 5]
    ld, stride, bs = 40, 56, 8
    L = np.zeros((2, ld, ld), np.float32)
    patterns = []
    for w in range(2):
        n = njc[w]
        L[w, :n, :n] = np.tril(rng.uniform(-0.3, 0.3, (n, n)))
        tiles = (n + bs - 1) // bs
        pattern = np.ones((tiles, tiles), np.int32)
        if block_sparse:
            pattern = np.tril((rng.random((tiles, tiles)) < 0.4).astype(np.int32), -1)
            pattern[np.arange(tiles), np.arange(tiles)] = 1
            mask = np.kron(pattern, np.ones((bs, bs)))[:n, :n]
            L[w, :n, :n] *= mask
        patterns.append(pattern.ravel())
        L[w, np.arange(n), np.arange(n)] = rng.uniform(1.0, 2.0, n)
    if failed:
        L[0, 20:, 20] = np.nan
        L[1, 3, 3] = 0.0
    perm = np.concatenate([np.pad(rng.permutation(n), (0, ld - n)) for n in njc]).astype(np.int32)
    coupling = rng.uniform(-1.0, 1.0, (2, ld, stride)).astype(np.float32)
    if block_sparse:
        # Columns 0-9: zero; columns 10-29: nonzero only from a random permuted row on.
        coupling[:, :, :10] = 0.0
        for w in range(2):
            for col in range(10, 30):
                first = rng.integers(0, njc[w])
                coupling[w, perm[w * ld : w * ld + first], col] = 0.0
    arrays = {
        "dim": np.array([a + b for a, b in zip(njc, nu, strict=True)], np.int32),
        "njc": np.array(njc, np.int32),
        "ld": np.array([ld, ld], np.int32),
        "vio": np.array([0, ld], np.int32),
        "P": rng.uniform(0.5, 2.0, 2 * ld).astype(np.float32),
        "L": L.reshape(2, ld * ld),
        "perm": perm,
        "rmio": np.array([0, ld * stride], np.int32),
        "stride": np.array([stride, stride], np.int32),
        "coupling": coupling.ravel(),
        "tpo": np.array([0, patterns[0].size], np.int32),
        "pattern": np.concatenate(patterns).astype(np.int32),
    }
    a = {k: wp.array(v, device=device) for k, v in arrays.items()}
    factor = wp.zeros(2 * ld * stride, dtype=wp.float32, device=device)
    response = wp.zeros(2 * ld * stride, dtype=wp.float32, device=device)
    inputs = [
        a["dim"],
        a["njc"],
        a["ld"],
        a["vio"],
        a["P"],
        a["L"],
        a["perm"],
        True,
        a["rmio"],
        a["stride"],
        a["coupling"],
        factor,
        response,
    ]
    pattern_inputs = [block_sparse, a["tpo"], a["pattern"], bs]
    return inputs, pattern_inputs, factor, response, max(nu)


def _rcm_matrices(seed=3):
    """Shuffled SPD blocks: block-diagonal (Kamino joint rows), banded, random sparse, dense and 1x1.

    Banded and random sparse graphs have BFS levels with several vertices, whose order the
    atomic GPU traversal used to change from run to run.
    """
    rng = np.random.default_rng(seed)

    def shuffled(A):
        p = rng.permutation(A.shape[0])
        return A[np.ix_(p, p)].astype(np.float32)

    def block_diagonal(n, block):
        A = np.zeros((n, n))
        for s in range(0, n, block):
            e = min(n, s + block)
            m = rng.standard_normal((e - s, e - s))
            A[s:e, s:e] = m @ m.T + (e - s) * np.eye(e - s)
        return shuffled(A)

    band = np.tril(np.triu(rng.standard_normal((70, 70)), -6), 6)
    sparse = rng.standard_normal((80, 80)) * (rng.random((80, 80)) < 0.04)
    dense = rng.standard_normal((40, 40))
    return [
        block_diagonal(90, 5),
        block_diagonal(37, 5),
        shuffled(band @ band.T + 7.0 * np.eye(70)),
        shuffled(sparse @ sparse.T + 16.0 * np.eye(80)),
        (dense @ dense.T + 40 * np.eye(40)).astype(np.float32),
        np.eye(1, dtype=np.float32),
    ]


def _rcm_solve(device, mats, capacity_stride):
    """Factor and solve with :class:`LLTBlockedRCMSolver`; returns (P, L, x from solve, x from solve_inplace)."""
    dims = [m.shape[0] for m in mats]
    caps = [(d + 31) // 32 * 32 for d in dims] if capacity_stride else dims
    info = DenseSquareMultiLinearInfo()
    info.finalize(dimensions=caps, dtype=wp.float32, device=device)
    info.dim.assign(np.array(dims, np.int32))
    if capacity_stride:
        blocks = [np.pad(m, ((0, c - m.shape[0]), (0, c - m.shape[0]))) for m, c in zip(mats, caps, strict=True)]
    else:
        blocks = mats
    A = wp.array(_block_rows(blocks, info.matrix_shape[1]), dtype=wp.float32, device=device)
    solver = LLTBlockedRCMSolver(
        operator=DenseLinearOperatorData(info=info, mat=A),
        capacity_stride=capacity_stride,
        failed_pivot_shift=1.0e-4,
        device=device,
    )
    solver.compute(A)
    rhs = np.random.default_rng(5).standard_normal(sum(caps)).astype(np.float32)
    x = wp.zeros(sum(caps), dtype=wp.float32, device=device)
    solver.solve(wp.array(rhs, device=device), x)
    x_inplace = wp.array(rhs, device=device)
    solver.solve_inplace(x_inplace)
    return solver.P.numpy(), solver.L.numpy(), x.numpy(), x_inplace.numpy()


def _compact_schur_rollout(device, steps=4):
    """A short sparse compact-Schur SCC rollout (the joint-friction test's model); returns joint_qd per step."""
    builder = newton.ModelBuilder()
    SolverKamino.register_custom_attributes(builder)
    joint_counts = (40, 9)
    frictions = np.resize(np.array([0.02, 0.2, 2.0, 20.0]), sum(joint_counts))
    joint_index = 0
    for count in joint_counts:
        builder.begin_world()
        for _ in range(count):
            body = builder.add_link(
                mass=joint_friction._BODY_MASS,
                inertia=np.eye(3).ravel().tolist(),
                com=wp.vec3f(joint_friction._BODY_COM_X, 0.0, 0.0),
                lock_inertia=True,
            )
            joint = builder.add_joint_revolute(-1, body, axis=newton.Axis.Y, friction=float(frictions[joint_index]))
            joint_index += 1
            builder.add_articulation([joint])
        builder.end_world()
    model = builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, 0.0))
    config = SolverKamino.Config(
        dynamics_solver="scc",
        sparse_dynamics=True,
        sparse_jacobian=True,
        use_collision_detector=False,
        use_fk_solver=False,
        scc=kamino_config.SCCSolverConfig(
            tolerance=1.0e-5,
            use_schur_complement=True,
            bilateral_solver_type="LLTBRCM",
            max_alternating_iterations=8,
            bilateral_solve_interval=8,
            inequality_sweeps_per_iteration=2,
        ),
    )
    solver = SolverKamino(model, config)
    initial = np.resize(np.array([-0.04, 0.008, 0.0, -0.008, 0.04], dtype=np.float32), sum(joint_counts))
    model.joint_qd.assign(initial * frictions / 2.0)
    state, next_state = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    control = model.control()
    control.joint_f.assign((np.resize([0.5, -1.5, 1.0001], sum(joint_counts)) * frictions).astype(np.float32))
    out = []
    for _ in range(steps):
        solver.step(state, next_state, control=control, contacts=None, dt=joint_friction.DT)
        state, next_state = next_state, state
        out.append(state.joint_qd.numpy().copy())
    return np.array(out)


def _sparse_kapla_rollout(device, steps=12):
    """A short sparse SCC rollout of a reduced kapla tower (contact-only sparse PGS); returns body_q per step."""
    builder, _bodies, _ = _build_reduced_kapla_tower(layer_count=3)
    model = builder.finalize(device=device)
    config = SolverKamino.Config(
        dynamics_solver="scc",
        use_collision_detector=True,
        sparse_dynamics=True,
        sparse_jacobian=True,
        collision_detector=kamino_config.CollisionDetectorConfig(
            max_contacts=256, max_contacts_per_world=256, max_contacts_per_pair=8
        ),
    )
    solver = SolverKamino(model, config=config)
    state_0, state_1 = model.state(), model.state()
    impulse, qd = [], []
    for _ in range(steps):
        solver.step(state_0, state_1, control=None, contacts=None, dt=1.0e-3)
        state_0, state_1 = state_1, state_0
        # Total impulse: independent of the (device-dependent) contact order.
        impulse.append(float(solver._solver_kamino.solver_fd.data.solution.lambdas.numpy().astype(np.float64).sum()))
        qd.append(state_0.body_qd.numpy().copy())
    return np.array(impulse), np.array(qd)


def _failed_pivot_blocks(shift):
    """Healthy and slightly indefinite SPD-like blocks (a ragged tile and the DR Legs size)."""
    rng = np.random.default_rng(97)
    blocks, failing = [], []
    for n in (40, 192):
        basis = rng.normal(size=(n, n))
        blocks.append((basis @ basis.T / n + np.eye(n)).astype(np.float32))
        failing.append(False)
        # One slightly negative eigenvalue mimics round-off on a singular block.
        eigenvectors = np.linalg.qr(rng.normal(size=(n, n)))[0]
        eigenvalues = np.linspace(1.0, 2.0, n)
        eigenvalues[0] = -0.2 * shift
        blocks.append((eigenvectors * eigenvalues @ eigenvectors.T).astype(np.float32))
        failing.append(True)
    return blocks, failing


def _failed_pivot_factor(device, solver_cls, blocks, shift, captured, **kwargs):
    """Factor ``blocks`` with ``failed_pivot_shift``; returns (factor rows, matrix rows after compute, P)."""
    info = DenseSquareMultiLinearInfo()
    info.finalize(dimensions=[b.shape[0] for b in blocks], dtype=wp.float32, device=device)
    matrix = wp.array(_block_rows(blocks, info.matrix_shape[1]), dtype=wp.float32, device=device)
    solver = solver_cls(
        operator=DenseLinearOperatorData(info=info, mat=matrix), failed_pivot_shift=shift, device=device, **kwargs
    )
    solver.compute(matrix)
    if captured:
        with wp.ScopedCapture(device=device) as capture:
            solver.compute(matrix)
        wp.capture_launch(capture.graph)
    P = solver.P.numpy() if hasattr(solver, "P") else None
    return solver.L.numpy(), matrix.numpy(), P


class TestKaminoMetalLanes(unittest.TestCase):
    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.metal = _metal_device()
        if self.metal is None:
            self.skipTest("needs a Metal device")

    def test_llt_blocked_solver_metal_matches_cpu(self):
        dims = [33, 64, 140, 5]
        maxdims = [40, 64, 150, 8]
        L_m, x_m, b_m = _llt_on(self.metal, dims, maxdims)
        L_c, x_c, b_c = _llt_on("cpu", dims, maxdims)
        np.testing.assert_array_equal(b_m, b_c)  # same problem data
        np.testing.assert_allclose(L_m, L_c, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(x_m, x_c, rtol=1e-4, atol=1e-5)

    def test_padmm_projection_with_more_rows_than_lanes(self):
        # The per-kernel iteration loop (the fused Metal loop would ignore the block width).
        st_c, lam_c, ncts, *_ = _padmm_solve("cpu")
        st_1, lam_1, *_ = _padmm_solve(self.metal, block_dim=1, fused=False)
        st_32, lam_32, ncts_m, *_ = _padmm_solve(self.metal, fused=False)
        self.assertEqual(ncts, ncts_m)
        self.assertGreater(ncts, 32, "the test needs several rows per lane")
        self.assertTrue(bool(st_32["converged"][0]))
        self.assertTrue(bool(st_1["converged"][0]))
        # simd_sum reorders the r_dx/r_dy/r_dz sums: equal within tolerance, not bitwise.
        self.assertEqual(int(st_32["iterations"][0]), int(st_1["iterations"][0]))
        np.testing.assert_allclose(lam_32, lam_1, rtol=1e-4, atol=1e-6)
        for field in ("r_p", "r_d", "r_dx", "r_dy", "r_dz"):
            np.testing.assert_allclose(st_32[field], st_1[field], rtol=1e-3, atol=1e-9, err_msg=field)
        # CPU runs the same algorithm with different rounding (iteration counts may differ).
        self.assertTrue(bool(st_c["converged"][0]))
        np.testing.assert_allclose(lam_32, lam_c, rtol=1e-3, atol=1e-5)

    def test_fused_padmm_matches_kernel_loop_and_cpu(self):
        """The fused Metal PADMM loop (one dispatch per solve) against the per-kernel loop and CPU."""
        for name, builder_fn in (("fourbar_and_boxes", _padmm_builder), ("mixed_worlds", _padmm_mixed_worlds_builder)):
            for captured in (False, True):
                with self.subTest(name, captured=captured):
                    _st_c, lam_c, *_ = _padmm_solve("cpu", builder_fn=builder_fn)
                    st_k, lam_k, *_ = _padmm_solve(self.metal, fused=False, builder_fn=builder_fn, captured=captured)
                    with mock.patch.object(
                        metal_fused, "launch_fused_padmm_accel", wraps=metal_fused.launch_fused_padmm_accel
                    ) as launch:
                        st_f, lam_f, ncts, solver, _test = _padmm_solve(
                            self.metal, fused=True, builder_fn=builder_fn, captured=captured
                        )
                    self.assertEqual(launch.call_count, 1, "the fused loop must replace the iteration loop")
                    self.assertGreater(ncts, 32, "the test needs several panels")
                    self.assertEqual(int(solver.data.state.done.numpy()[0]), 0)
                    nw = st_f.shape[0]
                    for w in range(nw):
                        self.assertEqual(bool(st_f["converged"][w]), bool(st_k["converged"][w]), f"world {w}")
                        self.assertTrue(bool(st_f["converged"][w]), f"world {w}")
                        # The iterates agree to rounding, but the restart test (r_a < 0.999 r_a_p) flips on
                        # rounding late in the solve, so iteration counts differ like CPU vs Metal (here
                        # 109 / 96 / 64 for CPU / kernel loop / fused): not compared.
                        self.assertGreater(int(st_f["iterations"][w]), 1, f"world {w}")
                    np.testing.assert_allclose(lam_f, lam_k, rtol=1e-4, atol=1e-6)
                    np.testing.assert_allclose(lam_f, lam_c, rtol=1e-3, atol=1e-5)
                    for field in ("r_p", "r_d"):
                        self.assertTrue(np.all(st_f[field] <= 1e-6), field)

    def test_fused_padmm_standard_residual_variant(self):
        """The fused loop's other compile variant: standard dual residual, no contact relative tolerance,
        penalized bilateral rows, no redundant-row detection (the r12 PADMM semantics)."""
        legacy = {
            "dual_residual_mode": "standard",
            "contact_primal_relative_tolerance": 0.0,
            "unpenalized_bilateral_rows": False,
            "detect_redundant_kinematics": False,
        }
        # No kinematic loops: without the redundant-row detection a loop's impulses are not unique.
        _st_c, lam_c, *_ = _padmm_solve("cpu", builder_fn=_padmm_stacks_builder, **legacy)
        st_k, lam_k, *_ = _padmm_solve(self.metal, fused=False, builder_fn=_padmm_stacks_builder, **legacy)
        with mock.patch.object(
            metal_fused, "launch_fused_padmm_accel", wraps=metal_fused.launch_fused_padmm_accel
        ) as launch:
            st_f, lam_f, ncts, solver, _test = _padmm_solve(
                self.metal, fused=True, builder_fn=_padmm_stacks_builder, **legacy
            )
        self.assertGreater(ncts, 32)
        self.assertEqual(launch.call_count, 1)
        self.assertIsNone(solver._redundant_joints)
        for w in range(st_f.shape[0]):
            self.assertTrue(bool(st_f["converged"][w]), f"world {w}")
            self.assertTrue(bool(st_k["converged"][w]), f"world {w}")
        # A box resting on four contact points has a non-unique load split, along which the converged
        # iterates differ by rounding (~3e-6 of 1.5e-2 here): compare absolutely.
        np.testing.assert_allclose(lam_f, lam_k, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(lam_f, lam_c, rtol=0.0, atol=2e-5)

    def test_redundant_row_shift_matches_cpu(self):
        """PADMM's redundant-row detection (linalg/redundancy.py) uses the Metal RCM factorization and check
        kernels on Metal: same shifted rows, shifts and check decisions as CPU, also replayed from a graph."""
        from newton._src.solvers.kamino._src.linalg import RedundantRowShift  # noqa: PLC0415
        from newton.tests.kamino.test_kamino_linalg_redundancy import RedundantProblem  # noqa: PLC0415

        kwargs = {"dims": [30, 61, 12], "offsets": [2, 10, 0], "num_rows": [20, 40, 8], "num_redundant": [3, 6, 2]}
        results = {}
        for device in ("cpu", self.metal):
            problem = RedundantProblem(device=device, **kwargs)
            shift = RedundantRowShift(3, problem.max_rows, threshold=1e-5, check=True, device=device)
            problem.detect(shift)
            first = (shift.shifted.numpy().copy(), shift.shifts.numpy().copy(), problem.D.numpy().copy())
            problem.detect(shift, reuse=True)
            results[str(device)] = (*first, shift.pivot_rows.numpy().copy(), shift._eigenvalue.numpy().copy())
            if device != "cpu":
                shift.reset()
                problem.D.assign(problem.D_in)
                with wp.ScopedCapture(device=device) as capture:
                    shift.load(problem.dim, problem.row_offset, problem.rows, problem.D)
                    shift.detect(True)
                problem.D.assign(problem.D_in)
                wp.capture_launch(capture.graph)
                # reset() fails the check, so the replay eliminates again: the same rows.
                np.testing.assert_array_equal(shift.shifted.numpy(), first[0])
                np.testing.assert_array_equal(problem.D.numpy(), first[2])
        cpu, metal = results["cpu"], results[str(self.metal)]
        self.assertGreater(int(cpu[0].sum()), 0, "the problem must shift rows")
        np.testing.assert_array_equal(metal[0], cpu[0])
        np.testing.assert_allclose(metal[1], cpu[1], rtol=1e-6)
        np.testing.assert_allclose(metal[2], cpu[2], rtol=1e-6)
        np.testing.assert_array_equal(metal[3], cpu[3])
        np.testing.assert_allclose(metal[4], cpu[4], rtol=1e-3, atol=1e-6)

    def test_redundant_row_check_matches_cpu(self):
        """The Metal check kernel (linalg/redundancy_metal.py) detects the rows, takes the decisions and estimates
        the eigenvalues of the CPU kernels: blocks within and across tiles, without redundant rows, with all but
        one row redundant, empty blocks, single worlds and batches, and rows dropped or kept by mistake."""
        from newton._src.solvers.kamino._src.linalg import RedundantRowShift  # noqa: PLC0415
        from newton.tests.kamino.test_kamino_linalg_redundancy import RedundantProblem  # noqa: PLC0415

        rng = np.random.default_rng(3)
        batch = [int(r) for r in rng.integers(1, 70, size=40)]
        # The rows and the redundant rows of the block of each world
        cases = {
            "single row": ([1], [0]),
            "tile boundaries": ([31, 32, 33, 63, 64, 65, 96, 97], [0, 3, 1, 5, 0, 2, 8, 1]),
            "no redundant rows": ([7, 40, 100], [0, 0, 0]),
            "all rows but one redundant": ([2, 12, 33, 70], [1, 11, 32, 69]),
            "empty blocks": ([0, 20, 0, 45, 0], [0, 4, 0, 0, 0]),
            "large block": ([180], [12]),
            "batch": (batch, [r // 4 if w % 3 else 0 for w, r in enumerate(batch)]),
        }
        for name, (num_rows, num_redundant) in cases.items():
            worlds = len(num_rows)
            offsets = [w % 4 for w in range(worlds)]
            # The checks of the valid rows, of a dropped independent row and of a kept redundant row
            results = {}
            for device in ("cpu", self.metal):
                problem = RedundantProblem(
                    dims=[r + o + 2 for r, o in zip(num_rows, offsets, strict=True)],
                    offsets=offsets,
                    num_rows=num_rows,
                    num_redundant=num_redundant,
                    device=device,
                )
                shift = RedundantRowShift(worlds, problem.max_rows, threshold=1e-5, check=True, device=device)

                def check(flags, problem=problem, shift=shift):
                    # The content of the scratch does not matter
                    shift._factor.fill_(np.nan)
                    problem.D.assign(problem.D_in)
                    shift.shifted.assign(flags)
                    shift.load(problem.dim, problem.row_offset, problem.rows, problem.D)
                    shift.check()
                    return shift.pivot_rows.numpy().copy(), shift._eigenvalue.numpy().copy()

                # Worlds that were never eliminated fail the check
                never = check(np.zeros_like(shift.shifted.numpy()))
                np.testing.assert_array_equal(never[0], num_rows)
                problem.detect(shift)
                flags = shift.shifted.numpy().copy()
                dropped, kept = flags.copy(), flags.copy()
                for w, rows in enumerate(num_rows):
                    if np.any(flags[w, :rows] == 0):
                        dropped[w, np.flatnonzero(flags[w, :rows] == 0)[0]] = 1
                    if np.any(flags[w, :rows]):
                        kept[w, np.flatnonzero(flags[w, :rows])[0]] = 0
                results[str(device)] = (flags, check(flags), check(dropped), check(kept))
            cpu, metal = results["cpu"], results[str(self.metal)]
            with self.subTest(case=name):
                np.testing.assert_array_equal(cpu[0].sum(axis=1), num_redundant)
                np.testing.assert_array_equal(metal[0], cpu[0])
                np.testing.assert_array_equal(cpu[1][0], np.zeros(worlds))
                for state, expected, actual in zip(("valid", "dropped", "kept"), cpu[1:], metal[1:], strict=True):
                    np.testing.assert_array_equal(actual[0], expected[0], err_msg=state)
                    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-3, atol=1e-6, err_msg=state)
                # Every block with a mistake fails the check, and the others pass it
                np.testing.assert_array_equal(cpu[3][0] > 0, np.array(num_redundant) > 0)

    def test_redundant_row_check_orders_blocks_loaded_with_pivot_rows(self):
        """The second check of `detect` skips the ordering launches on Metal, but not if no check ran before it:
        with `pivot_rows` itself as the number of rows, the rows were ordered from the zeros of the new ordering."""
        from newton._src.solvers.kamino._src.linalg import RedundantRowShift  # noqa: PLC0415
        from newton.tests.kamino.test_kamino_linalg_redundancy import RedundantProblem  # noqa: PLC0415

        results = {}
        for device in ("cpu", self.metal):
            problem = RedundantProblem([24, 42, 36], [2, 0, 1], [20, 40, 33], [3, 6, 2], device=device)
            shift = RedundantRowShift(3, problem.max_rows, threshold=1e-5, check=True, device=device)
            shift.pivot_rows.assign(problem.rows)
            shift.load(problem.dim, problem.row_offset, shift.pivot_rows, problem.D)
            shift.detect()
            for w, rows in enumerate(problem.num_rows):
                np.testing.assert_array_equal(np.sort(shift._order.numpy()[w, :rows]), np.arange(rows))
            results[str(device)] = (shift._recheck_rows.numpy().copy(), shift._reference.numpy().copy())
        cpu, metal = results["cpu"], results[str(self.metal)]
        np.testing.assert_array_equal(cpu[0], 0)
        np.testing.assert_array_equal(metal[0], cpu[0])
        np.testing.assert_allclose(metal[1], cpu[1], rtol=1e-3)

    def test_redundant_row_check_rejects_strided_inputs(self):
        """The Metal check kernel indexes the arrays of one entry per world without a stride: strided views raise
        instead of reading the entries of other worlds."""
        from newton._src.solvers.kamino._src.linalg import RedundantRowShift  # noqa: PLC0415
        from newton.tests.kamino.test_kamino_linalg_redundancy import RedundantProblem  # noqa: PLC0415

        problem = RedundantProblem([24, 42, 36], [2, 0, 1], [20, 40, 33], [3, 6, 2], device=self.metal)
        shift = RedundantRowShift(3, problem.max_rows, threshold=1e-5, check=True, device=self.metal)
        arrays = [problem.dim, problem.row_offset, problem.rows]
        for i, array in enumerate(arrays):
            strided = wp.array(np.stack([array.numpy(), np.full(3, 99)], axis=1), dtype=wp.int32, device=self.metal)
            args = [*arrays[:i], strided[:, 0], *arrays[i + 1 :]]
            with self.subTest(argument=i):
                shift.load(*args, problem.D)
                with self.assertRaisesRegex(ValueError, "contiguous"):
                    shift.check()

    def test_redundant_row_check_fails_exactly_dependent_rows(self):
        """A kept row that depends exactly on the others leaves a zero on the diagonal of the factor. The Metal check
        fails there, also with the zero in an inner tile (the CPU tile solves skip the division by the zero, and can
        pass the rows)."""
        from newton._src.solvers.kamino._src.linalg import RedundantRowShift  # noqa: PLC0415

        for rows, pair in ((2, (0, 1)), (40, (3, 9)), (70, (0, 69)), (100, (40, 41))):
            # Two equal rows, on a diagonal where the rounding cancels its regularization
            D = 2.75 * np.eye(rows, dtype=np.float32)
            D[pair[0], pair[1]] = D[pair[1], pair[0]] = 2.75
            shift = RedundantRowShift(1, rows, threshold=1e-5, check=True, device=self.metal)
            dim = wp.array([rows], dtype=wp.int32, device=self.metal)
            offset = wp.zeros(1, dtype=wp.int32, device=self.metal)
            shift.load(dim, offset, dim, wp.array(D.reshape(1, -1), dtype=wp.float32, device=self.metal))
            shift._initialized.fill_(1)
            shift.check()
            with self.subTest(rows=rows):
                factor = shift._factor.numpy().reshape(rows, rows)
                self.assertEqual(np.count_nonzero(np.diag(factor) == 0.0), 1)
                self.assertEqual(int(shift.pivot_rows.numpy()[0]), rows)

    def test_redundant_row_check_does_not_depend_on_threads(self):
        """The Metal check kernel runs with fewer threads where the GPU allows fewer for it, with the same results."""
        from warp._src.metal_dispatch import get_dispatcher  # noqa: PLC0415

        from newton._src.solvers.kamino._src.linalg import RedundantRowShift, redundancy_metal  # noqa: PLC0415
        from newton.tests.kamino.test_kamino_linalg_redundancy import RedundantProblem  # noqa: PLC0415

        dispatcher = get_dispatcher()
        compile_pso = dispatcher.compile
        results = []
        for limit in (1024, 300, 200, 100, 32):

            def compile_limited(source, entry_point, limit=limit, **kwargs):
                pso = compile_pso(source, entry_point, **kwargs)
                if entry_point != "kamino_check_redundant_rows":
                    return pso
                threads = int(source.split("#define TG ")[1].split("\n")[0])
                if threads <= limit:
                    return pso
                return mock.Mock(
                    **{"maxTotalThreadsPerThreadgroup.return_value": limit, "threadExecutionWidth.return_value": 32}
                )

            problem = RedundantProblem([24, 42, 120], [2, 0, 1], [20, 40, 100], [3, 6, 9], device=self.metal)
            shift = RedundantRowShift(3, problem.max_rows, threshold=1e-5, check=True, device=self.metal)
            with (
                mock.patch.dict(redundancy_metal._PSO_CACHE, clear=True),
                mock.patch.object(dispatcher, "compile", compile_limited),
            ):
                problem.detect(shift)
                self.assertLessEqual(redundancy_metal._PSO_CACHE[512][1], limit)
                problem.detect(shift, reuse=True)
            results.append(
                (shift.pivot_rows.numpy().copy(), shift._eigenvalue.numpy().copy(), shift._reference.numpy().copy())
            )
        np.testing.assert_array_equal(results[0][0], 0)
        self.assertTrue(np.all(results[0][2] > 0.0))
        for other in results[1:]:
            for expected, actual in zip(results[0], other, strict=True):
                np.testing.assert_array_equal(actual, expected)

    def test_fused_padmm_unsupported_configs_use_kernel_loop(self):
        """Per-world iteration budgets and info collection keep the per-kernel loop."""
        test = TestSetup(builder_fn=_padmm_builder, max_world_contacts=64, device=self.metal)
        config = PADMMSolver.Config()
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=config,
            warmstart=PADMMWarmStartMode.NONE,
            use_acceleration=True,
        )
        test.build()
        self.assertTrue(metal_fused.fused_padmm_supported(solver, test.problem))
        solver._collect_info = True
        self.assertFalse(metal_fused.fused_padmm_supported(solver, test.problem))
        solver._collect_info = False
        solver._use_acceleration = False
        self.assertFalse(metal_fused.fused_padmm_supported(solver, test.problem))
        solver._use_acceleration = True
        with mock.patch.dict("os.environ", {"NEWTON_KAMINO_METAL_FUSED_PADMM": "0"}):
            self.assertFalse(metal_fused.fused_padmm_supported(solver, test.problem))
        # A Delassus capacity beyond the threadgroup vector sized from the solver would overflow it.
        delassus = test.problem._delassus
        with mock.patch.object(delassus, "_world_maxdims", [solver._size.max_of_max_total_cts + 64]):
            self.assertFalse(metal_fused.fused_padmm_supported(solver, test.problem))
        self.assertTrue(metal_fused.fused_padmm_supported(solver, test.problem))

    def test_fused_padmm_device_memory_solve_vector_is_bitwise(self):
        """Worlds with more constraints than the threadgroup solve vector holds run the fused loop on
        device memory: same arithmetic, bit-identical to the threadgroup path (captured and eager)."""
        for captured in (False, True):
            with self.subTest(captured=captured):
                st_t, lam_t, ncts, *_ = _padmm_solve(
                    self.metal, fused=True, builder_fn=_padmm_mixed_worlds_builder, captured=captured
                )
                self.assertGreater(ncts, 32)
                # 32: the large world runs on device memory, the small ones in threadgroup memory.
                with mock.patch.object(metal_fused, "_XCAP_LIMIT", 32):
                    st_d, lam_d, *_ = _padmm_solve(
                        self.metal, fused=True, builder_fn=_padmm_mixed_worlds_builder, captured=captured
                    )
                np.testing.assert_array_equal(lam_d, lam_t)
                np.testing.assert_array_equal(st_d, st_t)

    def test_fused_padmm_capacity_beyond_threadgroup_memory(self):
        """A constraint capacity whose solve vector does not fit threadgroup memory (r10 fell back to
        the per-kernel loop, e.g. dr_testmech: 12065 rows, 59 used) still runs the fused loop."""
        test = TestSetup(builder_fn=_padmm_builder, max_world_contacts=4096, device=self.metal)
        solver = PADMMSolver(
            model=test.model,
            problem=test.problem,
            config=PADMMSolver.Config(),
            warmstart=PADMMWarmStartMode.NONE,
            use_acceleration=True,
        )
        test.build()
        ncap = metal_fused._ncap(solver._size.max_of_max_total_cts)
        tg = metal_fused._tg_for(solver._size.num_worlds, metal_fused.FUSED_TG_SIZE)
        self.assertGreater(metal_fused._tg_bytes(tg, ncap), metal_fused._max_tg_memory())
        self.assertLess(metal_fused._xcap(tg, ncap), ncap)
        self.assertTrue(metal_fused.fused_padmm_supported(solver, test.problem))

    def test_wide_llt_solve_matches_reference(self):
        """The threadgroup-wide triangular solves of the fused loop against float64 numpy."""
        rng = np.random.default_rng(3)
        dims = [204, 252, 1, 31, 32, 33, 65, 0, 100, 97]
        vio, mats, rhs = [], [], []
        v = 0
        for n in dims:
            A = rng.standard_normal((n, n))
            D = A @ A.T + n * np.eye(n)
            mats.append(np.linalg.cholesky(D).astype(np.float32) if n else np.zeros((0, 0), np.float32))
            rhs.append(rng.standard_normal(n).astype(np.float32))
            vio.append(v)
            v += n
        dev = self.metal
        # Row stride not a multiple of the largest block, to catch stride mix-ups.
        L = wp.array(_block_rows(mats, max(dims) ** 2 + 7), dtype=wp.float32, device=dev)
        b = wp.array(np.concatenate(rhs), dtype=wp.float32, device=dev)
        dim = wp.array(dims, dtype=wp.int32, device=dev)
        vio_w = wp.array(vio, dtype=wp.int32, device=dev)
        for tg in (64, 256, 512):
            x = wp.zeros(v, dtype=wp.float32, device=dev)
            metal_fused.launch_wide_llt_solve(len(dims), max(dims), dim, vio_w, L, b, x, tg=tg)
            xs = x.numpy()
            # Blocks larger than the threadgroup solve vector solve on device memory, bit-identically.
            with mock.patch.object(metal_fused, "_XCAP_LIMIT", 64):
                x_dev = wp.zeros(v, dtype=wp.float32, device=dev)
                metal_fused.launch_wide_llt_solve(len(dims), max(dims), dim, vio_w, L, b, x_dev, tg=tg)
            np.testing.assert_array_equal(x_dev.numpy(), xs, err_msg=f"tg={tg}")
            for k, n in enumerate(dims):
                if n == 0:
                    continue
                Lk = mats[k].astype(np.float64)
                ref = np.linalg.solve(Lk @ Lk.T, rhs[k].astype(np.float64))
                got = xs[vio[k] : vio[k] + n]
                self.assertLess(np.abs(got - ref).max() / np.abs(ref).max(), 2e-6, f"tg={tg} n={n}")

    def test_wide_llt_factorize_matches_lanes_and_reference(self):
        """Threadgroup-wide Cholesky (llt_wide_metal) against the SIMD-group kernel and float64 numpy."""
        from newton._src.solvers.kamino._src.linalg.factorize import llt_lanes, llt_wide_metal  # noqa: PLC0415

        rng = np.random.default_rng(6)
        dims = [204, 1, 31, 32, 33, 65, 0, 97, 300]
        blocks = []
        for n in dims:
            X = rng.standard_normal((n, n))
            blocks.append((X @ X.T + n * np.eye(n)).astype(np.float32))
        # A last block that is not positive definite: NaN factor like the SIMD-group kernel.
        bad = -np.eye(5, dtype=np.float32)
        blocks.append(bad)
        dims.append(5)
        dev = self.metal
        rows = _block_rows(blocks, max(dims) ** 2 + 3)
        A = wp.array(rows, dtype=wp.float32, device=dev)
        dim = wp.array(dims, dtype=wp.int32, device=dev)
        L_lanes = wp.zeros(rows.shape, dtype=wp.float32, device=dev)
        llt_lanes.llt_lanes_factorize(len(dims), dim, A, L_lanes)
        for tg in (64, 256, 512):
            L_wide = wp.full(rows.shape, 7.0, dtype=wp.float32, device=dev)
            llt_wide_metal.llt_wide_factorize(len(dims), dim, A, L_wide, tg=tg)
            lw, ll = L_wide.numpy(), L_lanes.numpy()
            for k, n in enumerate(dims[:-1]):
                if n == 0:
                    continue
                got = lw[k, : n * n].reshape(n, n)
                ref = np.linalg.cholesky(blocks[k].astype(np.float64))
                self.assertEqual(np.abs(np.triu(got, 1)).max(), 0.0)
                self.assertLess(np.abs(got - ref).max() / np.abs(ref).max(), 1e-6, f"tg={tg} n={n}")
                np.testing.assert_allclose(got, ll[k, : n * n].reshape(n, n), rtol=1e-4, atol=1e-5)
                # Entries past the block (row padding) are not written.
                self.assertTrue(np.all(lw[k, n * n :] == 7.0), f"tg={tg} n={n}")
            self.assertTrue(np.isnan(lw[-1, :25]).any())
            self.assertTrue(np.isnan(ll[-1, :25]).any())

    def test_metal_delassus_build_and_preconditioning_bitwise(self):
        """Metal's Delassus build (tiles) and preconditioning (active-element loops), both in
        dynamics/kernels_metal.py, reproduce the per-capacity-element CUDA/CPU kernels bit for bit."""
        test = TestSetup(builder_fn=_padmm_mixed_worlds_builder, max_world_contacts=64, device=self.metal)
        test.build()
        D_strided = test.problem.data.D.numpy().copy()
        P_strided = test.problem.data.P.numpy().copy()
        dims = test.problem.data.dim.numpy()
        self.assertGreater(int(dims.max()), 32)
        with (
            mock.patch("newton._src.solvers.kamino._src.dynamics.delassus.is_metal", return_value=False),
            mock.patch("newton._src.solvers.kamino._src.dynamics.dual.is_metal", return_value=False),
        ):
            test.build()
        np.testing.assert_array_equal(test.problem.data.P.numpy(), P_strided)
        np.testing.assert_array_equal(test.problem.data.D.numpy(), D_strided)
        # (No CPU comparison: CPU emits the contacts in another order, so D's rows are permuted.)

    def test_fused_division_is_ieee(self):
        """The solve's reciprocal + Newton-correction division rounds like IEEE division."""
        rng = np.random.default_rng(4)
        n = 1 << 20
        for scale in (1.0, 1e-20, 1e20):
            a = (rng.standard_normal(n) * scale).astype(np.float32)
            b = ((np.abs(rng.standard_normal(n)) + 1e-3) * rng.choice([1e-10, 1e-3, 1.0, 1e3, 1e10], n)).astype(
                np.float32
            )
            dev = self.metal
            out = wp.zeros(n, dtype=wp.float32, device=dev)
            metal_fused.probe_div_rn(
                wp.array(a, device=dev), wp.array(b, device=dev), out, wp.array([n], dtype=wp.int32, device=dev)
            )
            np.testing.assert_array_equal(out.numpy().view(np.int32), (a / b).view(np.int32))

    def test_scc_dense_pgs_lanes_match_one_lane_bitwise(self):
        from newton._src.solvers.kamino._src.solvers.scc.kernels_metal import dense_pgs_rows_kernel  # noqa: PLC0415

        for name, (builder_fn, width, check_cpu, coop_tiles) in _scc_pgs_builders().items():
            with self.subTest(name):
                problem, solver = _scc_pgs_problem(self.metal, builder_fn)
                ncts = problem.data.dim.numpy()
                self.assertGreater(int(ncts.max()), 32, "the test needs several rows per lane")
                # One problem on Metal, solved by the CUDA/CPU kernel with one lane and by the Metal
                # kernel with one threadgroup per world (row-owned velocity update: same summation
                # order).
                lam_ref, v_ref, n_ref = _scc_pgs_solve(problem, solver, _solve_scc_inequalities_colored_pgs, 1)
                saved = wp.config.metal_coop_tiles
                wp.config.metal_coop_tiles = coop_tiles
                try:
                    lam_m, v_m, n_m = _scc_pgs_solve(problem, solver, threads_per_world=width)
                finally:
                    wp.config.metal_coop_tiles = saved
                self.assertGreater(n_m, 0)
                launch_width = width or solver._dense_pgs_threads_per_world()
                self.assertGreater(launch_width, 32)
                if name.startswith("kapla"):
                    self.assertGreater(int(ncts.max()), 4 * launch_width)
                # Wide-block model (one real threadgroup per world), or the serial model when
                # coop tiles are off.
                expected_block = launch_width if coop_tiles else 0
                self.assertEqual(
                    getattr(dense_pgs_rows_kernel(launch_width).adj, "_metal_coop_block_n", 0), expected_block
                )
                self.assertEqual(n_ref, n_m)
                self.assertGreater(np.abs(lam_ref).max(), 0.0)
                np.testing.assert_array_equal(lam_m, lam_ref)
                np.testing.assert_array_equal(v_m, v_ref)
                if not check_cpu:
                    continue
                # CPU: same algorithm and rows, but contacts may come in another order and redundant
                # contact patches split their load non-uniquely; compare each world's total impulse.
                problem_c, solver_c = _scc_pgs_problem("cpu", builder_fn)
                np.testing.assert_array_equal(problem_c.data.dim.numpy(), ncts)
                lam_c, _v_c, _ = _scc_pgs_solve(problem_c, solver_c)
                vio = problem.data.vio.numpy()
                for w, (o, n) in enumerate(zip(vio, ncts, strict=True)):
                    np.testing.assert_allclose(
                        lam_m[o : o + n].sum(), lam_c[o : o + n].sum(), rtol=2e-3, err_msg=f"world {w}"
                    )

    def test_bilateral_response_columns_match_one_lane(self):
        for block_sparse, failed in ((False, False), (True, False), (True, True)):
            results = {}
            for name, device, kernel in (
                ("cpu", "cpu", _solve_bilateral_unilateral_response),
                ("metal_1", self.metal, _solve_bilateral_unilateral_response),
                ("metal_columns", self.metal, _solve_bilateral_unilateral_response_columns),
            ):
                inputs, pattern_inputs, factor, response, max_nu = _response_problem(device, block_sparse, failed)
                if kernel is _solve_bilateral_unilateral_response:
                    wp.launch(kernel, dim=2, inputs=inputs, device=device, block_dim=1)
                else:
                    wp.launch(kernel, dim=(2, max_nu), inputs=inputs + pattern_inputs, device=device, block_dim=256)
                results[name] = (factor.numpy(), response.numpy())
            if failed:
                # Both worlds fail; a skipped 0 * NaN term would leave finite entries.
                self.assertTrue(np.isnan(results["cpu"][1]).any())
            else:
                self.assertGreater(np.abs(results["cpu"][1]).max(), 0.1)
            # Skipped terms are exact zeros: equal values (a zero may differ in sign), NaNs in
            # the same places.
            for a, b in zip(results["metal_columns"], results["metal_1"], strict=True):
                np.testing.assert_array_equal(a, b, err_msg=f"block_sparse={block_sparse} failed={failed}")
            for a, b in zip(results["metal_columns"], results["cpu"], strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)

    def test_failed_pivot_retry_on_metal(self):
        # failed_pivot_shift (#4839) refactorizes blocks with a non-finite pivot after a diagonal
        # shift. LLTB runs the lane-parallel kernels on Metal and LLTBRCM the tile-free ones;
        # both must take the retry (no NaN factors) and leave healthy blocks untouched.
        shift = 1.0e-5
        blocks, failing = _failed_pivot_blocks(shift)
        for solver_cls in (LLTBlockedSolver, LLTBlockedRCMSolver):
            for captured in (False, True):
                with self.subTest(solver=solver_cls.__name__, captured=captured):
                    L, matrix, P = _failed_pivot_factor(self.metal, solver_cls, blocks, shift, captured)
                    L_cpu, _, _ = _failed_pivot_factor("cpu", solver_cls, blocks, shift, False)
                    source = _block_rows(blocks, matrix.shape[1])
                    if solver_cls is LLTBlockedSolver:
                        # The shift is removed from the caller's matrix again.
                        np.testing.assert_allclose(matrix, source, rtol=0.0, atol=1.0e-6)
                    vio = 0
                    for index, (A, fails) in enumerate(zip(blocks, failing, strict=True)):
                        n = A.shape[0]
                        self.assertTrue(np.isfinite(L[index, : n * n]).all())
                        factor = np.tril(L[index, : n * n].reshape(n, n))
                        np.testing.assert_allclose(
                            factor, np.tril(L_cpu[index, : n * n].reshape(n, n)), rtol=0.0, atol=2.0e-3
                        )
                        A64 = A.astype(np.float64)
                        if P is not None:
                            order = P[vio : vio + n]
                            A64 = A64[np.ix_(order, order)]
                        vio += n
                        expected = np.linalg.cholesky(A64 + (shift if fails else 0.0) * np.eye(n))
                        np.testing.assert_allclose(factor, expected, rtol=0.0, atol=2.0e-3)

    def test_lox_solver_rejected_on_metal(self):
        # LOX's kernels cannot be compiled (or would race) on Metal: construction must fail loudly.
        builder = newton.ModelBuilder()
        SolverKamino.register_custom_attributes(builder)
        body = builder.add_link(mass=1.0, inertia=np.eye(3).ravel().tolist())
        builder.add_articulation([builder.add_joint_revolute(-1, body, axis=newton.Axis.Y)])
        model = builder.finalize(device=self.metal)
        with self.assertRaisesRegex(NotImplementedError, "LOX dynamics solver is not supported on Metal"):
            SolverKamino(model, SolverKamino.Config(dynamics_solver="lox", use_collision_detector=False))

    def test_dense_ldl_solver_on_metal(self):
        # Implicit complete pattern (no block_rows/block_edges): one matrix view per world handed to native
        # snippets. Compare worlds of different sizes with the CPU.
        from newton._src.solvers.kamino._src.linalg.factorize.ldl_sparse import LDLBlockSparseSolver  # noqa: PLC0415

        rng = np.random.default_rng(16)
        dims = [5, 1, 33, 64, 17]
        for ordering in ("meca", "rcm"):
            # The solver adopts the operator's device: no ``device`` (or another one) must not matter.
            for device in (self.metal, None, "cpu"):
                with self.subTest(ordering=ordering, device=device):
                    info = DenseSquareMultiLinearInfo()
                    info.finalize(dimensions=dims, dtype=wp.float32, device=self.metal)
                    flat = np.zeros(info.matrix_shape, dtype=np.float32)
                    matrices, rhs = [], rng.normal(size=sum(dims)).astype(np.float32)
                    for world, n in enumerate(dims):
                        a = rng.normal(size=(n, n))
                        matrices.append((a @ a.T + n * np.eye(n)).astype(np.float32))
                        flat[world, : n * n] = matrices[-1].ravel()
                    matrix = wp.array(flat, device=self.metal)
                    solver = LDLBlockSparseSolver(
                        DenseLinearOperatorData(info=info, mat=matrix), ordering=ordering, device=device
                    )
                    solver.compute(matrix)
                    x = wp.array(rhs, device=self.metal)
                    solver.solve_inplace(x)
                    offset = 0
                    for a, n in zip(matrices, dims, strict=True):
                        expected = np.linalg.solve(a.astype(np.float64), rhs[offset : offset + n])
                        np.testing.assert_allclose(x.numpy()[offset : offset + n], expected, rtol=0.0, atol=1.0e-5)
                        offset += n
        # A CPU operator must still work while a Metal device is the default.
        cpu_info = DenseSquareMultiLinearInfo()
        cpu_info.finalize(dimensions=[6], dtype=wp.float32, device="cpu")
        cpu_matrix = wp.array(np.eye(6, dtype=np.float32).reshape(1, 36), device="cpu")
        with wp.ScopedDevice(self.metal):
            solver = LDLBlockSparseSolver(DenseLinearOperatorData(info=cpu_info, mat=cpu_matrix))
            solver.compute(cpu_matrix)
            x = wp.ones(6, dtype=wp.float32, device="cpu")
            solver.solve_inplace(x)
        np.testing.assert_allclose(x.numpy(), 1.0)

    def test_ldl_block_sparse_matches_cpu(self):
        # The block-sparse LDL factor (ldl_sparse._factor_level: in-place lower solve into the transpose of a
        # reshape view) was silently wrong on Metal before Warp 4cc7abb1a (off-diagonal blocks = B / d, the
        # RCM SCC rollout diverged). Factor, solves and a captured re-factorization must match the CPU.
        from newton._src.solvers.kamino._src.linalg.factorize.ldl_sparse import LDLBlockSparseSolver  # noqa: PLC0415

        rng = np.random.default_rng(619)
        groups = [[[0, 3], [1, 4, 6], [2, 5], [7]], [[0], [1, 3], [2]], [[0]]]
        edges = [[(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 2)], []]
        matrices = []
        for rows, pairs in zip(groups, edges, strict=True):
            n = sum(map(len, rows))
            a = np.zeros((n, n), dtype=np.float32)
            for i, j in [*pairs, *((k, k) for k in range(len(rows)))]:
                block = rng.normal(0.0, 0.1, (len(rows[i]), len(rows[j])))
                a[np.ix_(rows[i], rows[j])] += block
                a[np.ix_(rows[j], rows[i])] += block.T
            a += np.diag(np.sum(np.abs(a), axis=1) + 1.0)
            matrices.append(a)
        rhs = rng.normal(size=13).astype(np.float32)

        def run(device, ordering):
            info = DenseSquareMultiLinearInfo()
            info.finalize([8, 4, 1], dtype=wp.float32, device=device)
            source = np.zeros(info.matrix_shape, dtype=np.float32)
            for world, matrix in enumerate(matrices):
                source[world, : matrix.size] = matrix.ravel()
            a = wp.array(source, device=device)
            solver = LDLBlockSparseSolver(block_rows=groups, block_edges=edges, ordering=ordering, device=device)
            solver.finalize(DenseLinearOperatorData(info=info, mat=a))
            b = wp.array(rhs, device=device)
            x = wp.zeros(13, dtype=wp.float32, device=device)
            solver.compute(a)
            solver.solve(b, x)
            out = [solver.factors.numpy(), solver.diagonal.numpy(), x.numpy()]
            if not wp.get_device(device).is_cpu:
                with wp.ScopedCapture(device) as capture:
                    solver.compute(a)
                    solver.solve(b, x)
                a.assign(source * 2.0)
                wp.capture_launch(capture.graph)
                out.append(x.numpy())
            return out

        for ordering in ("meca", "rcm"):
            with self.subTest(ordering=ordering):
                cpu = run("cpu", ordering)
                metal = run(self.metal, ordering)
                for name, m, c in zip(("factors", "diagonal", "x"), metal[:3], cpu, strict=True):
                    np.testing.assert_allclose(m, c, rtol=2e-6, atol=2e-6, err_msg=name)
                np.testing.assert_allclose(metal[3], cpu[2] / 2.0, rtol=3e-6, atol=3e-6, err_msg="captured")

    def test_rcm_blocked_cholesky_matches_cpu_bitwise(self):
        # Metal traverses the RCM graph in the CPU's order, and its factorize/solve kernels
        # reproduce the CPU tile kernels' arithmetic order (fmaf tile dot products, scalar
        # Cholesky, dividing solves): permutation, factor and both solves are bit-identical.
        mats = _rcm_matrices()
        for capacity_stride in (True, False):
            cpu = _rcm_solve("cpu", mats, capacity_stride)
            metal = _rcm_solve(self.metal, mats, capacity_stride)
            np.testing.assert_array_equal(metal[0], cpu[0])
            for a, b in zip(metal[1:], cpu[1:], strict=True):
                self.assertGreater(np.abs(b).max(), 0.01)
                np.testing.assert_array_equal(a, b, err_msg=f"capacity_stride={capacity_stride}")

    def test_rcm_symbolic_fill_in_matches_cpu(self):
        """Threadgroup-parallel symbolic fill-in (Metal) gives the CPU kernel's tile pattern, for
        patterns with up to 64 tiles (CPU bitset path) and beyond (CPU column scans)."""
        from newton._src.solvers.kamino._src.linalg.factorize import (  # noqa: PLC0415
            llt_blocked_rcm,
            llt_blocked_rcm_metal,
        )

        rng = np.random.default_rng(9)
        bs = 32
        dims = [1, 31, 33, 640, 2048, 3553, 4700, 0, 1000]
        max_n_tiles = max((d + bs - 1) // bs for d in dims)
        tiles = [(d + bs - 1) // bs for d in dims]
        tpo = np.concatenate([[0], np.cumsum([t * t for t in tiles])[:-1]]).astype(np.int32)
        pattern = np.zeros(sum(t * t for t in tiles), dtype=np.int32)
        for k, t in enumerate(tiles):
            block = (rng.random((t, t)) < (0.03 if t > 20 else 0.3)).astype(np.int32)
            pattern[tpo[k] : tpo[k] + t * t] = block.ravel()
        results = {}
        for device in ("cpu", self.metal):
            dim = wp.array(np.array(dims, dtype=np.int32), device=device)
            tpo_w = wp.array(tpo, device=device)
            tp = wp.array(pattern, device=device)
            if device == "cpu":
                kernel = llt_blocked_rcm.make_llt_blocked_rcm_symbolic_fill_in_kernel(max_n_tiles)
                llt_blocked_rcm.llt_blocked_rcm_symbolic_fill_in(kernel, dim, tpo_w, bs, tp, len(dims), device)
            else:
                masks = wp.zeros(
                    len(dims) * llt_blocked_rcm_metal.symbolic_fill_in_words(max_n_tiles),
                    dtype=wp.uint32,
                    device=device,
                )
                kernel = llt_blocked_rcm_metal.symbolic_fill_in_kernel(max_n_tiles)
                for _ in range(2):  # stale bitsets from a previous call must not leak
                    tp.assign(pattern)
                    llt_blocked_rcm_metal.launch_symbolic_fill_in(kernel, dim, tpo_w, bs, tp, masks, len(dims), device)
            results[str(device)] = tp.numpy()
        self.assertGreater(int(results["cpu"].sum()), int(pattern.sum()), "the patterns must fill in")
        np.testing.assert_array_equal(results[str(self.metal)], results["cpu"])

    def test_rcm_symbolic_fill_in_other_block_width_is_conservative(self):
        """Launched at a block width other than its own, the symbolic fill-in kernel marks the whole
        lower triangle (a superset of the fill-in) instead of leaving the pattern unfilled."""
        from newton._src.solvers.kamino._src.linalg.factorize import llt_blocked_rcm_metal  # noqa: PLC0415

        bs, n = 32, 40 * 32
        t = n // bs
        rng = np.random.default_rng(5)
        block = np.zeros((t, t), dtype=np.int32)  # no fill-in at all: only the diagonal is set
        block[np.triu_indices(t, 1)] = rng.integers(0, 3, t * (t - 1) // 2)
        dev = self.metal
        dim = wp.array(np.array([n], dtype=np.int32), device=dev)
        tpo = wp.array(np.zeros(1, dtype=np.int32), device=dev)
        tp = wp.array(block.ravel(), device=dev)
        masks = wp.zeros(llt_blocked_rcm_metal.symbolic_fill_in_words(t), dtype=wp.uint32, device=dev)
        # A fresh kernel object (block model fixed at its first launch), launched 64 wide.
        kernel = llt_blocked_rcm_metal._make_symbolic_fill_in_kernel(t, 128)
        llt_blocked_rcm_metal.launch_symbolic_fill_in(kernel, dim, tpo, bs, tp, masks, 1, dev, width=64)
        got = tp.numpy().reshape(t, t)
        want = block.copy()
        want[np.tril_indices(t)] = np.maximum(want[np.tril_indices(t)], 1)
        np.testing.assert_array_equal(got, want)

    def test_sparse_pgs_wide_block_matches_one_lane(self):
        # One lane first: a kernel object keeps the block model it gets at 256 threads.
        with mock.patch.object(scc_sparse, "_metal_sparse_inequality_pgs_threads", lambda num_worlds: 1):
            qd_1 = _compact_schur_rollout(self.metal)
        qd_256 = _compact_schur_rollout(self.metal)
        qd_cpu = _compact_schur_rollout("cpu")
        kernel = scc_sparse._solve_scc_sparse_inequalities_pgs
        self.assertEqual(getattr(kernel._metal_artifact, "coop_block_n", 0), 256)
        self.assertGreater(np.abs(qd_cpu).max(), 1e-3)
        # Lanes accumulate shared updates with atomics: equal within tolerance, not bitwise.
        np.testing.assert_allclose(qd_256, qd_1, rtol=0.0, atol=2e-6)
        np.testing.assert_allclose(qd_256, qd_cpu, rtol=0.0, atol=2e-6)

    def test_sparse_contact_pgs_wide_block_matches_one_lane(self):
        with mock.patch.object(scc_sparse, "_metal_sparse_contact_pgs_threads", lambda: 1):
            imp_1, qd_1 = _sparse_kapla_rollout(self.metal)
        imp_64, qd_64 = _sparse_kapla_rollout(self.metal)
        imp_cpu, qd_cpu = _sparse_kapla_rollout("cpu")
        kernel = scc_sparse._solve_scc_sparse_contacts_pgs
        self.assertEqual(getattr(kernel._metal_artifact, "coop_block_n", 0), 64)
        self.assertGreater(imp_cpu.min(), 0.0)
        # Lanes reorder atomic updates: equal within tolerance, not bitwise.
        np.testing.assert_allclose(imp_64, imp_1, rtol=1e-4)
        np.testing.assert_allclose(imp_64, imp_cpu, rtol=1e-4)
        np.testing.assert_allclose(qd_64, qd_1, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(qd_64, qd_cpu, rtol=0.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
