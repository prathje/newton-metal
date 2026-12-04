# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pin the reference PADMM sources that the hand-written Metal kernel mirrors.

``padmm/metal_fused.py`` re-implements the accelerated PADMM iteration (``_step_accel`` and
the kernels and functions it launches: De Saxce correction and velocity bias, the Cholesky
solve, projection, dual update, residuals, convergence, restart / Nesterov acceleration,
penalty update) in MSL. A change to any of these Python sources would silently diverge on
Metal only. This test hashes them; when it fails, re-verify ``metal_fused.py`` against the
changed function(s) (and run the Metal fused-vs-loop tests in ``test_kamino_metal_lanes``),
then update the pinned hash here.

Runs on any device (pure source inspection).
"""

import hashlib
import inspect
import textwrap
import unittest

from newton._src.solvers.kamino._src.linalg import linear
from newton._src.solvers.kamino._src.solvers.padmm import kernels, math, solver

# (module, qualified name) -> sha256 of the dedented source, recorded when metal_fused.py was
# last verified against them (metal-r15-upstream: delassus dual residual, contact relative tolerance,
# per-row penalty scale and redundant-row shifts ported; r_c removed).
PINNED = {
    ("solver", "PADMMSolver.solve"): "ead0a3b97b7983ebfa4027d2a4ac61de8c8153ccb3f1bd2bc47cbc90db8e29d7",
    ("solver", "PADMMSolver._step_accel"): "a1210530c99bf68f2d3e6e44bd7d31325c11e0e17ae9592ea84486f996efd34a",
    (
        "solver",
        "PADMMSolver._update_desaxce_and_velocity_bias",
    ): "9fa0e29ec13364890678fd70c2e1ee821de9ff002a24b3ac7f57bd1bdd668afd",
    (
        "solver",
        "PADMMSolver._update_unconstrained_solution",
    ): "6722c6702d6d349936a1cea031926ec381f310e96312ae764d7ed7d7f2a271a8",
    (
        "solver",
        "PADMMSolver._update_projection_dual_convergence_accel",
    ): "e980694a233ad8ab72c036535e20c03878a2b620e56d92b9878fd95ca7c792ae",
    (
        "kernels",
        "make_desaxce_correction_and_velocity_bias_kernel",
    ): "abd5c0cedf0368f2aa2ec6b9fe22ffec4acec2f1bccd592ed315c2c9c669e518",
    (
        "kernels",
        "_make_project_dual_convergence_accel_kernel",
    ): "2b89a3d862c223d69a21e2e3af1d228425a64b7717ec312faacfe689fe143217",
    ("kernels", "_update_penalty"): "0827c8d8286682a6dd2e4afa2c7001dc2a592f701771a0d629c6408ff0824e0d",
    ("math", "project_to_coulomb_cone"): "10824f534c9173324137dbf9e6955bc9078804851e84e62d5f3bf353570250f5",
    (
        "math",
        "compute_box_complementarity_residual",
    ): "fbad3954c50f97f1e90015c6c5973fce4643a39e52bd46b1b955a1ab48313372",
    ("math", "compute_desaxce_corrections"): "e6d478f4d89a74e5e06178b7165efbb4571bf9a475b4145f32fde0c4fe0ef6ac",
    ("linear", "LLTBlockedSolver._solve_impl"): "510f0c2749c28810aad10958dfe59b9d0c349dc800e5333e5b7fd1ad568ab18f",
    (
        "linear",
        "LLTBlockedSolver._solve_inplace_impl",
    ): "cfb6e37bd545bd3f499af0041280fb545600f6d0bf6763d347725fd54fc30ac5",
    ("kernels", "_compute_delassus_dual_residual"): "6fa704b20323435fa609963437315e925db86015208de3b4bd662ca41a98c062",
    ("kernels", "_get_delassus_regularization"): "44572c585fe06b7beac93ead637cc559e4073b520902707bf7639a86b4237570",
    ("kernels", "_get_row_shift"): "4702004ad5ea3f1e8f5c4c732e598eae811d5d7134db9880bf079721d7b6c69a",
    ("kernels", "_compute_projection_argument_row"): "6bc6bc86f20d51c236aaaf4be692ae2063e588e45752c67726e5083fe66fbed6",
    ("kernels", "_compute_dual_variable_row"): "b86f01557d4b611845579e1dddfdb63fab2be274c4b0457cca38f0764ab9d8d0",
}

_MODULES = {"solver": solver, "kernels": kernels, "math": math, "linear": linear}


def _source_hash(module_key: str, qualname: str) -> str:
    obj = _MODULES[module_key]
    for part in qualname.split("."):
        obj = getattr(obj, part)
    obj = getattr(obj, "func", obj)  # @wp.func / @wp.kernel -> the Python function
    src = textwrap.dedent(inspect.getsource(obj))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


class TestKaminoMetalFusedPadmmPin(unittest.TestCase):
    def test_reference_sources_unchanged(self):
        changed = []
        for (mod, name), pinned in PINNED.items():
            got = _source_hash(mod, name)
            if got != pinned:
                changed.append(f"  {mod}.{name}: pinned {pinned[:12] or '<none>'}, now {got[:12]} ({got})")
        self.assertFalse(
            changed,
            "The reference PADMM sources mirrored by the hand-written Metal kernel "
            "(newton/_src/solvers/kamino/_src/solvers/padmm/metal_fused.py) changed:\n"
            + "\n".join(changed)
            + "\nRe-verify metal_fused.py against these functions (same iteration arithmetic, restart / "
            "acceleration and penalty rules), run test_kamino_metal_lanes on Metal, then update PINNED in " + __file__,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
