"""Offline API regressions; no simulator, ROS, or vehicle connection."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import casadi as ca
import numpy as np

from optitraj.mpc.optimization import OptimalControlProblem
from optitraj.utils.data_container import MPCParams


class IntegratorProblem(OptimalControlProblem):
    def __init__(self):
        x, u = ca.MX.sym("x"), ca.MX.sym("u")
        model = SimpleNamespace(
            n_states=1,
            n_controls=1,
            state_limits={"x": {"min": -10, "max": 10}},
            control_limits={"u": {"min": -10, "max": 10}},
            function=ca.Function("integrator", [x, u], [u]),
        )
        super().__init__(MPCParams(Q=[1], R=[1], N=1, dt=1.0), model)

    def compute_total_cost(self):
        return ca.sumsqr(self.X[:, -1] - self.P[1]) + ca.sumsqr(self.U)


class ExtendedProblem(IntegratorProblem):
    def _parameter_length(self):
        return 3

    def compute_total_cost(self):
        return self.P[2] * super().compute_total_cost()


class OptimizationApiTests(unittest.TestCase):
    def test_explicit_seed_reaches_solver_in_column_order(self):
        problem = IntegratorProblem()
        problem.solver = Mock()
        problem.solve([1.], [2.], [0.], initial_guess=([[1., 3.]], [[2.]]))
        np.testing.assert_array_equal(problem.solver.call_args.kwargs["x0"], [[1.], [3.], [2.]])
        problem.solve([1.], [2.], [0.])
        np.testing.assert_array_equal(problem.solver.call_args.kwargs["x0"], [[1.], [1.], [0.]])

    def test_invalid_seed_rejected_before_solver(self):
        problem = IntegratorProblem()
        problem.solver = Mock()
        for guess in (([[0.]], [[0.]]), ([[0., float("nan")]], [[0.]]),
                      ([[0., 1.]], [[float("inf")]]), ([],), "bad"):
            with self.subTest(guess=guess), self.assertRaises(ValueError):
                problem.solve([0.], [1.], [0.], initial_guess=guess)
        problem.solver.assert_not_called()

    def test_rollout_and_real_seeded_solve(self):
        problem = IntegratorProblem()
        guess = problem.rollout_initial_guess([2.], [[1.]])
        np.testing.assert_array_equal(guess[0], [[2., 3.]])
        problem.init_optimization({"ipopt.print_level": 0, "print_time": False})
        raw = problem.solve([2.], [4.], [1.], initial_guess=guess)
        states, controls = problem.unpack_solution(raw)
        np.testing.assert_allclose(states, [[2., 3.]], atol=1e-6)
        np.testing.assert_allclose(controls, [[1.]], atol=1e-6)
        with self.assertRaises(ValueError):
            problem.rollout_initial_guess([float("nan")], [[1.]])

    def test_default_parameters_are_initial_and_target(self):
        problem = IntegratorProblem()
        problem.solver = Mock(return_value={"sentinel": True})
        result = problem.solve([1.0], [2.0], [0.0])
        self.assertEqual(result, {"sentinel": True})
        np.testing.assert_array_equal(problem.solver.call_args.kwargs["p"], [[1], [2]])

    def test_explicit_extended_parameters_reach_solver(self):
        problem = ExtendedProblem()
        problem.solver = Mock()
        problem.solve([0.0], [1.0], [0.0], p=[2.0, 3.0, 4.0])
        np.testing.assert_array_equal(
            problem.solver.call_args.kwargs["p"], [[2], [3], [4]]
        )

    def test_bad_parameters_fail_before_solver(self):
        problem = ExtendedProblem()
        problem.solver = Mock()
        for parameters in (None, [1, 2], [1, 2, float("nan")], [1, 2, float("inf")]):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                problem.solve([0.0], [1.0], [0.0], p=parameters)
        problem.solver.assert_not_called()

    def test_reinitialization_retains_dynamics_and_custom_constraints(self):
        problem = IntegratorProblem()
        problem.g = ca.vertcat(problem.g, problem.U[0])
        expected = str(problem.g)
        problem.init_solver = Mock()
        problem.init_optimization()
        problem.init_optimization({"print_time": False})
        self.assertEqual(str(problem.g), expected)
        self.assertEqual(problem.g.numel(), 3)
        self.assertEqual(problem.init_solver.call_count, 2)

    def test_custom_inequality_bounds_reach_real_solver(self):
        class BoundedIntegrator(IntegratorProblem):
            def constraint_bounds(self):
                return [0, 0, -np.inf], [0, 0, 0.25]
        problem = BoundedIntegrator()
        problem.g = ca.vertcat(problem.g, problem.U[0])
        problem.init_optimization({"ipopt.print_level": 0, "print_time": False})
        raw = problem.solve([0.], [2.], [0.])
        states, controls = problem.unpack_solution(raw)
        np.testing.assert_allclose(controls, [[0.25]], atol=1e-6)
        np.testing.assert_allclose(states, [[0., 0.25]], atol=1e-6)

    def test_malformed_constraint_bounds_fail_before_solver(self):
        problem = IntegratorProblem()
        problem.solver = Mock()
        for bounds in (([0], [0]), ([0, float("nan")], [0, 0]), ([1, 0], [0, 0])):
            problem.constraint_bounds = Mock(return_value=bounds)
            with self.assertRaises(ValueError):
                problem.solve([0.], [1.], [0.])
        problem.solver.assert_not_called()

    def test_real_solve_respects_parameters_and_dynamics_after_reinit(self):
        problem = ExtendedProblem()
        options = {"ipopt.print_level": 0, "print_time": False}
        for _ in range(2):
            problem.init_optimization(options)
            result = problem.solve([0.0], [1.0], [0.0], p=[2.0, 4.0, 3.0])
            states, controls = problem.unpack_solution(result)
            # min 3*((x1-4)^2+u^2), x0=2, x1=x0+u: u=1, x1=3.
            np.testing.assert_allclose(states, [[2.0, 3.0]], atol=1e-6)
            np.testing.assert_allclose(controls, [[1.0]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
