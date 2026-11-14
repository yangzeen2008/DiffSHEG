# coding: utf-8
"""All original slacks enter Phase I; coefficient distance is diagnostic only."""
import math


class PhaseI:
    def __init__(self, problem, require):
        self.problem = problem
        self.require = require

    def evaluate(self, z):
        state = self.problem.evaluate(z)
        np = self.problem.np
        slack, jac = state[2:4]
        self.require(slack.shape == (11977,) and jac.shape == (11977, 23),
                     'All11970 original sides and7 full-alternative ORs')
        negative = np.minimum(slack, 0.)
        phi = .5 * float(negative @ negative)
        gradient = negative @ jac
        self.require(math.isfinite(phi) and np.isfinite(gradient).all(),
                     'Finite Phase-I objective and explicit gradient')
        return phi, gradient, state


def solve_once(phase, initial_z, options, budget, record_evaluation, record_iteration):
    """Future execution only: one call, analytic gradient, no restart or fallback."""
    from scipy.optimize import minimize

    def objective(z):
        budget()
        phi, gradient, state = phase.evaluate(z)
        record_evaluation(z, phi, gradient, state)
        return phi, gradient

    def callback(z):
        budget()
        phi, gradient, state = phase.evaluate(z)
        record_iteration(z, phi, gradient, state)

    return minimize(objective, initial_z.copy(), jac=True, method='L-BFGS-B',
                    bounds=None, options=options, callback=callback)
