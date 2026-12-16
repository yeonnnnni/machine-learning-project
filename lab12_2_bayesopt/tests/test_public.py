"""Lab 12-2 public tests. DO NOT MODIFY.

Run: python -m pytest tests/ -q
Grading also runs hidden tests (a different response surface, edge cases,
determinism, and what the loop actually passes to your proposal function).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import lab12_2  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "response_surface.json"

TRACE_KEYS = {"x", "y", "best_so_far", "best_x", "best_y", "n_init", "n_iter"}
METHODS = ("bo", "random", "grid")


@pytest.fixture(scope="module")
def problem():
    return lab12_2.load_data(DATA)


class FixedSurrogate:
    """A stand-in for GPSurrogate: returns the mu and sigma it was built with."""

    def __init__(self, mu, sigma):
        self.mu = np.asarray(mu, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)

    def predict(self, X):
        return self.mu, self.sigma


def test_expected_improvement_follows_the_closed_form():
    mu = np.array([0.80, 0.90, 1.00, 0.60])
    sigma = np.array([0.10, 0.10, 0.05, 0.20])
    best_y, xi = 0.85, 0.01

    imp = mu - best_y - xi
    z = imp / sigma
    expected = imp * norm.cdf(z) + sigma * norm.pdf(z)

    got = lab12_2.expected_improvement(mu, sigma, best_y, xi)
    assert isinstance(got, np.ndarray) and got.shape == mu.shape
    assert got == pytest.approx(expected, abs=1e-12)
    assert np.all(got >= 0.0)

    # scalars in, one number out (a 0-d array or a numpy scalar, either is fine)
    scalar = lab12_2.expected_improvement(0.90, 0.10, best_y, xi)
    assert np.ndim(scalar) == 0
    assert float(scalar) == pytest.approx(expected[1], abs=1e-12)

    # sigma == 0: the value is exactly 0, and getting there must not divide by 0
    with np.errstate(all="raise"):
        zero = lab12_2.expected_improvement(np.array([1.0, 0.85, 0.5]),
                                          np.array([0.0, 0.0, 0.0]), best_y, xi)
    assert list(zero) == [0.0, 0.0, 0.0]
    mixed = lab12_2.expected_improvement(np.array([1.0, 1.0]), np.array([0.0, 0.1]),
                                       best_y, xi)
    assert mixed[0] == 0.0 and mixed[1] > 0.0

    with pytest.raises(ValueError):
        lab12_2.expected_improvement(np.array([0.9]), np.array([-0.1]), best_y, xi)


def test_expected_improvement_moves_with_xi_and_with_the_incumbent():
    """The worked example of the concept note, section 4."""
    mu = np.array([0.92, 0.70])      # a known-good point, and an unknown one
    sigma = np.array([0.02, 0.25])
    best_y = 0.85

    low = lab12_2.expected_improvement(mu, sigma, best_y, 0.0)
    high = lab12_2.expected_improvement(mu, sigma, best_y, 0.10)
    assert low[0] == pytest.approx(0.070001, abs=1e-6)
    assert low[1] == pytest.approx(0.042168, abs=1e-6)
    assert high[0] == pytest.approx(0.000586, abs=1e-6)
    assert high[1] == pytest.approx(0.020829, abs=1e-6)
    # a bigger xi hurts the point that is only slightly above the incumbent much
    # more than the uncertain one, so the winner changes
    assert low[0] > low[1] and high[0] < high[1]

    # raising the incumbent lowers every EI
    raised = lab12_2.expected_improvement(mu, sigma, 0.95, 0.0)
    assert np.all(raised < low)


def test_propose_next_maximises_ei_and_breaks_ties_by_index():
    mu = np.array([0.92, 0.70])
    sigma = np.array([0.02, 0.25])
    candidates = np.zeros((2, 2))         # unused by FixedSurrogate

    assert lab12_2.propose_next(FixedSurrogate(mu, sigma), candidates, 0.85, 0.0) == 0
    assert lab12_2.propose_next(FixedSurrogate(mu, sigma), candidates, 0.85, 0.10) == 1
    assert isinstance(lab12_2.propose_next(FixedSurrogate(mu, sigma), candidates, 0.85), int)

    # all four candidates score exactly the same: the smallest index wins
    flat = FixedSurrogate(np.full(4, 0.7), np.full(4, 0.2))
    assert lab12_2.propose_next(flat, np.zeros((4, 2)), 0.7, 0.01) == 0

    # every EI is 0 (no uncertainty anywhere) — still a decision, still index 0
    dead = FixedSurrogate(np.array([0.9, 0.95, 0.99]), np.zeros(3))
    assert lab12_2.propose_next(dead, np.zeros((3, 2)), 0.99, 0.01) == 0

    with pytest.raises(ValueError):
        lab12_2.propose_next(flat, np.zeros((0, 2)), 0.7, 0.01)


def test_bayes_opt_loop_returns_the_whole_trace(problem):
    objective, space = problem
    trace = lab12_2.bayes_opt_loop(objective, space, 5, 10, lab12_2.make_rng(42))

    assert set(trace) == TRACE_KEYS
    assert trace["x"].shape == (15, 2) and trace["y"].shape == (15,)
    assert (trace["n_init"], trace["n_iter"]) == (5, 10)
    # best_so_far is the running maximum of y, and best_x/best_y agree with it
    assert trace["best_so_far"] == pytest.approx(np.maximum.accumulate(trace["y"]))
    assert trace["best_y"] == pytest.approx(trace["y"].max())
    assert trace["best_y"] == pytest.approx(float(objective(trace["best_x"][None, :])[0]))
    # every y is the objective at the matching x, and no point is spent twice
    assert trace["y"] == pytest.approx(objective(trace["x"]))
    assert len({tuple(row) for row in trace["x"]}) == 15
    # every point comes from the candidate pool
    pool = {tuple(row) for row in lab12_2.candidate_grid(space)}
    assert all(tuple(row) in pool for row in trace["x"])

    # same seed, same search
    again = lab12_2.bayes_opt_loop(objective, space, 5, 10, lab12_2.make_rng(42))
    assert trace["x"] == pytest.approx(again["x"])
    assert trace["y"] == pytest.approx(again["y"])
    # a different seed moves the initial design, and therefore the search
    other = lab12_2.bayes_opt_loop(objective, space, 5, 10, lab12_2.make_rng(43))
    assert not np.allclose(trace["x"][:5], other["x"][:5])

    with pytest.raises(ValueError):
        lab12_2.bayes_opt_loop(objective, space, 0, 5, lab12_2.make_rng(42))
    with pytest.raises(ValueError):
        lab12_2.bayes_opt_loop(objective, space, 3, 4, lab12_2.make_rng(42),
                             candidates=lab12_2.candidate_grid(space)[:6])


def test_run_experiment_reports_the_spread_next_to_the_mean(problem):
    objective, space = problem
    out = lab12_2.run_experiment(objective, space, (42, 43), budget=12, n_init=4)

    assert set(out) == {"budget", "n_init", "seeds", "curves", "final",
                        "mean", "std", "time_to_target", "gap", "beats_spread"}
    assert out["budget"] == 12 and out["seeds"] == [42, 43]
    for block in ("curves", "final", "mean", "std", "time_to_target"):
        assert tuple(out[block]) == METHODS
    for m in METHODS:
        assert out["curves"][m].shape == (2, 12)
        assert out["final"][m] == pytest.approx(out["curves"][m][:, -1])
        assert np.all(np.diff(out["curves"][m], axis=1) >= -1e-12)   # best-so-far
        assert out["mean"][m] == pytest.approx(round(float(out["final"][m].mean()), 4))
        assert out["std"][m] == pytest.approx(
            round(float(out["final"][m].std(ddof=1)), 4))
    # the grid has no seed: identical rows, and therefore no spread at all
    assert out["curves"]["grid"][0] == pytest.approx(out["curves"]["grid"][1])
    assert out["std"]["grid"] == 0.0
    # gap and the claim built on it
    assert out["gap"] == pytest.approx(round(out["mean"]["bo"] - out["mean"]["random"], 4))
    assert out["beats_spread"] is (out["gap"] > max(out["std"]["bo"], out["std"]["random"]))
    # time to target: 1-based, budget + 1 when the target is never reached
    for m in METHODS:
        for row, hit in zip(out["curves"][m], out["time_to_target"][m]):
            if hit <= out["budget"]:
                assert row[hit - 1] >= lab12_2.TARGET
                assert hit == 1 or row[hit - 2] < lab12_2.TARGET
            else:
                assert hit == out["budget"] + 1 and row[-1] < lab12_2.TARGET


def test_the_lab_has_something_to_report(problem):
    """Checks that hold for any correct implementation (D-77), not only the reference draws."""
    objective, space = problem
    pool = lab12_2.candidate_grid(space)
    best_possible = float(objective(pool).max())

    small = lab12_2.run_experiment(objective, space, lab12_2.SEEDS,
                                 lab12_2.SMALL_BUDGET, lab12_2.N_INIT)
    assert small["mean"]["bo"] > small["mean"]["random"]
    assert small["mean"]["bo"] > small["mean"]["grid"]
    assert small["beats_spread"] == (small["gap"] > max(small["std"]["bo"], small["std"]["random"]))
    # BO gets close to the best point of the pool with 20 evaluations
    assert small["mean"]["bo"] > best_possible - 0.03
    # the fixed lattice never moves
    assert small["std"]["grid"] == 0.0

    large = lab12_2.run_experiment(objective, space, lab12_2.SEEDS,
                                 lab12_2.LARGE_BUDGET, lab12_2.N_INIT)
    assert large["mean"]["random"] > small["mean"]["random"]
    assert large["gap"] < small["gap"]
