"""Lab 12-2 — Bayesian optimization for hyperparameter search.

Machine Learning Project (53744-01), Fall 2026.

Grid search and random search treat every trial as independent: nothing learned
from the first twenty trials changes where the twenty-first looks. Bayesian
optimization keeps a model of the objective built from the trials so far, and
uses it to decide where to spend the next one. Two pieces carry the method: the
surrogate says what it believes and how sure it is, and the acquisition function
turns that belief into a decision.

The surrogate (GPSurrogate) is given to you, documented by its interface. The
optional Lab 14 material (not scheduled this semester)
opens that box. What you write here is the acquisition function, the proposal
rule, the loop, and the comparison against the two searches that do not learn.

Fill in every TODO block. Do NOT rename functions or change their
signatures/return types — automated (public + hidden) tests call them directly.
Run:        python src/lab12_2.py
Self-check: python -m pytest tests/ -q
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

# ---- Fill in your information (used in results.json) ----
STUDENT_ID = "00000000"   # TODO: your student id
STUDENT_NAME = "None"     # TODO: your name in Korean or roman letters — "홍길동" / "HongGildong"

SEED = 42  # fixed for the whole course — DO NOT CHANGE
SEEDS = (42, 43, 44, 45, 46)      # every method is repeated over these seeds
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "response_surface.json"

GRID_PER_DIM = 21        # the candidate pool is GRID_PER_DIM ** 2 points
N_INIT = 5               # evaluations spent on the initial design
SMALL_BUDGET = 20        # total evaluations, the regime BO is meant for
LARGE_BUDGET = 160       # total evaluations, the regime where it stops mattering
XI = 0.01                # exploration constant of Expected Improvement
TARGET = 0.94            # "good enough" line, used for time-to-target


def set_seed(seed: int = SEED) -> None:
    """DO NOT MODIFY. Seeds numpy's global RNG.

    Nothing in this lab reads the global RNG: every random choice goes through
    an explicit ``rng`` argument (see make_rng). The call is kept so that a run
    of this file is described by one seed, the same as in every other lab.
    """
    np.random.seed(seed)


def make_rng(seed: int) -> np.random.Generator:
    """DO NOT MODIFY. The only source of randomness in this lab.

    Two calls with the same seed give two generators that produce the same
    numbers, so a search is reproducible from its seed alone. Pass the generator
    down as an argument. Do not create one inside a loop.
    """
    return np.random.default_rng(seed)


def load_data(path: str | Path = DATA_PATH) -> tuple:
    """DO NOT MODIFY. Returns (objective, space).

    ``objective(X)`` takes an ``(m, 2)`` array of hyperparameter settings and
    returns an ``(m,)`` array of validation accuracies. It stands in for "train
    a network with these settings and report validation accuracy", except that
    it costs microseconds instead of minutes.

    ``space`` is ``((low, high), (low, high))``: the box the search may use,
    ``log10(learning rate)`` on axis 0 and ``log10(weight decay)`` on axis 1.
    """
    params = json.loads(Path(path).read_text())
    return make_objective(params)


def make_objective(params: dict) -> tuple:
    """DO NOT MODIFY. Builds (objective, space) from a surface description.

    The objective is a *pure function of its input*: the same setting always
    returns the same accuracy, jitter included. That is what makes a whole
    experiment reproducible from one seed. It is also why re-evaluating a point
    you have already evaluated buys nothing, and why the loop must not do it.
    """
    space = tuple((float(lo), float(hi)) for lo, hi in params["space"])
    floor = float(params["floor"])
    peaks = [(np.asarray(p["center"], dtype=float), float(p["height"]), float(p["width"]))
             for p in params["peaks"]]
    noise = float(params["noise"])

    def objective(X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        U = to_unit(X, space)
        out = np.full(len(U), floor)
        for center, height, width in peaks:
            d2 = np.sum((U - center) ** 2, axis=1)
            out = out + height * np.exp(-d2 / (2.0 * width * width))
        # Deterministic jitter: stands in for run-to-run noise, but the same
        # setting always gives the same number.
        h = np.sin(np.round(X, 6) @ np.array([12.9898, 78.233])) * 43758.5453
        out = out + noise * 2.0 * (h - np.floor(h) - 0.5)
        return np.clip(out, 0.0, 1.0)

    return objective, space


def to_unit(X: np.ndarray, space) -> np.ndarray:
    """DO NOT MODIFY. Rescales raw coordinates into the unit box [0, 1]^d."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    lo = np.array([b[0] for b in space], dtype=float)
    hi = np.array([b[1] for b in space], dtype=float)
    return (X - lo) / (hi - lo)


def candidate_grid(space, per_dim: int = GRID_PER_DIM) -> np.ndarray:
    """DO NOT MODIFY. The candidate pool the acquisition function is maximised over.

    A regular ``per_dim x per_dim`` lattice over ``space``, returned as an
    ``(per_dim ** 2, d)`` array in row-major (axis-0-slowest) order. Bayesian
    optimization and random search draw their points from this same pool, so
    those two are compared on exactly the same set of possible answers. Grid
    search uses its own fixed lattice (grid_search).
    """
    axes = [np.linspace(lo, hi, per_dim) for lo, hi in space]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh])


def grid_shape(budget: int) -> tuple:
    """DO NOT MODIFY. The most square (rows, cols) with rows * cols == budget."""
    best = (1, budget)
    for rows in range(1, budget + 1):
        if budget % rows == 0 and abs(rows - budget // rows) < abs(best[0] - best[1]):
            best = (rows, budget // rows)
    return best


def grid_search(objective, space, budget: int) -> dict:
    """DO NOT MODIFY. Lab 4-2's grid search, scaled to ``budget`` evaluations.

    The lattice is the interior of a ``rows x cols`` split of the box, chosen as
    square as ``budget`` allows (20 -> 4 x 5). It uses no randomness at all, so
    every seed gets the same points and the same answer. Returns the same trace
    dict as bayes_opt_loop.
    """
    rows, cols = grid_shape(budget)
    axes = [np.linspace(lo, hi, n + 2)[1:-1]
            for (lo, hi), n in zip(space, (rows, cols))]
    mesh = np.meshgrid(*axes, indexing="ij")
    X = np.column_stack([m.ravel() for m in mesh])
    return make_trace(X, objective(X), n_init=budget, n_iter=0)


def random_search(objective, space, budget: int, rng) -> dict:
    """DO NOT MODIFY. ``budget`` points drawn from the candidate pool, no repeats.

    Every trial is independent of every other: nothing measured so far changes
    where the next one goes. Returns the same trace dict as bayes_opt_loop.
    """
    pool = candidate_grid(space)
    idx = rng.choice(len(pool), size=budget, replace=False)
    X = pool[idx]
    return make_trace(X, objective(X), n_init=budget, n_iter=0)


def make_trace(X: np.ndarray, y: np.ndarray, n_init: int, n_iter: int) -> dict:
    """DO NOT MODIFY. Packs an evaluated sequence into the trace dict.

    Keys: "x" (n, d) in evaluation order, "y" (n,), "best_so_far" (n,) the
    running maximum of y, "best_x" (d,), "best_y" float, "n_init", "n_iter".
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    best_so_far = np.maximum.accumulate(y)
    best = int(np.argmax(y))
    return {"x": X, "y": y, "best_so_far": best_so_far,
            "best_x": X[best], "best_y": float(y[best]),
            "n_init": int(n_init), "n_iter": int(n_iter)}


class GPSurrogate:
    """DO NOT MODIFY. The surrogate: what the model believes, and how sure it is.

    This is a Gaussian-process posterior with a squared-exponential kernel and a
    small noise term. The optional Lab 14 material opens this box (kernels,
    the posterior, what the uncertainty actually means). Here it is a tool,
    and its interface is all you
    need:

      ``GPSurrogate(space)``   build a surrogate for the given search box.
      ``.fit(X, y)``           condition on everything evaluated so far.
                               ``X`` is (n, d) in the raw coordinates of
                               ``space``, ``y`` is (n,). Returns ``self``.
      ``.predict(X)``          -> ``(mu, sigma)``, two (m,) float arrays in the
                               units of ``y``:
                                 ``mu[i]``    what the surrogate believes the
                                              objective is at row i,
                                 ``sigma[i]`` how unsure it is there, always
                                              >= 0, small near points already
                                              evaluated and large far from them.

    Two properties matter for this lab. Refitting on a longer history is what
    makes the next proposal better than the last, and sigma is the only thing
    that stops the search from polishing the first good point it finds.
    """

    def __init__(self, space, length_scale: float = 0.15,
                 signal_var: float = 1.0, noise_var: float = 1e-3):
        self.space = space
        self.length_scale = float(length_scale)
        self.signal_var = float(signal_var)
        self.noise_var = float(noise_var)
        self._fitted = False

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        d2 = (np.sum(A * A, axis=1)[:, None] + np.sum(B * B, axis=1)[None, :]
              - 2.0 * A @ B.T)
        return self.signal_var * np.exp(-0.5 * np.maximum(d2, 0.0) / self.length_scale ** 2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPSurrogate":
        self._U = to_unit(X, self.space)
        y = np.asarray(y, dtype=float).ravel()
        if len(y) != len(self._U):
            raise ValueError("X and y must have the same length")
        self._y_mean = float(y.mean())
        self._y_scale = float(y.std()) or 1.0
        z = (y - self._y_mean) / self._y_scale
        K = self._kernel(self._U, self._U) + self.noise_var * np.eye(len(self._U))
        self._L = np.linalg.cholesky(K)
        self._alpha = np.linalg.solve(self._L.T, np.linalg.solve(self._L, z))
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> tuple:
        if not self._fitted:
            raise RuntimeError("call fit() before predict()")
        Us = to_unit(X, self.space)
        Ks = self._kernel(self._U, Us)
        mu = Ks.T @ self._alpha
        v = np.linalg.solve(self._L, Ks)
        var = self.signal_var - np.sum(v * v, axis=0)
        sigma = np.sqrt(np.maximum(var, 0.0))
        return mu * self._y_scale + self._y_mean, sigma * self._y_scale


# =============== TODO (Task 1): the acquisition function, in closed form ==============
def expected_improvement(mu, sigma, best_y: float, xi: float = XI) -> np.ndarray:
    """Expected Improvement over ``best_y``, for a MAXIMISATION problem.

    ``mu`` and ``sigma`` come from ``GPSurrogate.predict``: what the surrogate
    believes at a point, and how unsure it is. ``best_y`` is the best objective
    value observed SO FAR. ``xi`` is the exploration constant.

    With ``z = (mu - best_y - xi) / sigma`` and the standard normal CDF and PDF
    (``scipy.stats.norm.cdf`` and ``norm.pdf``):

        EI = (mu - best_y - xi) * CDF(z) + sigma * PDF(z)

    Read it as two terms. The first pays for how far above the current best the
    surrogate expects to land; the second pays for uncertainty alone, so a point
    the surrogate knows nothing about is still worth a look. ``xi`` raises the
    bar the first term has to clear, which shifts the balance toward the second.

    Rules:
      * ``mu`` and ``sigma`` may be scalars or arrays of the same shape. Return a
        numpy array of that shape (use ``np.asarray`` on the inputs); two scalars
        in give one number back.
      * Where ``sigma == 0`` the value is exactly ``0.0``. A point with no
        uncertainty cannot surprise you. Handle this BEFORE dividing: the tests
        turn numpy warnings into errors, so ``0/0`` fails even though it would
        "only" produce a nan.
      * Raise ``ValueError`` if any ``sigma < 0``.
      * The result is never negative. Clip it at 0.0.

    Do not loop over the entries. This is called on the whole candidate pool
    (441 points) at every iteration.
    """
    raise NotImplementedError
# ============================ END TODO (Task 1) ==============================


# ============ TODO (Task 2): turn the belief into the next decision ==========
def propose_next(surrogate: "GPSurrogate", candidates: np.ndarray,
                 best_y: float, xi: float = XI) -> int:
    """Score every candidate and return the INDEX of the one to evaluate next.

    Steps:
      1. ``mu, sigma = surrogate.predict(candidates)``
      2. ``ei = expected_improvement(mu, sigma, best_y, xi)``
      3. return the index of the largest entry, as a plain ``int``.

    Tie-breaking: the SMALLEST index wins. ``np.argmax`` already does this, and
    the rule matters, because early on the surrogate has no data and many
    candidates score exactly the same. Without a fixed rule the same seed would
    give two different searches.

    Raise ``ValueError`` if ``candidates`` is empty.

    ``surrogate`` is only ever used through ``.predict``, so the tests can pass
    anything with that method. The index is relative to the rows of
    ``candidates`` you were given, not to the full pool.
    """
    raise NotImplementedError
# ============================ END TODO (Task 2) ==============================


# ================= TODO (Task 3): the Bayesian optimization loop =============
def bayes_opt_loop(objective, space, n_init: int, n_iter: int, rng,
                   xi: float = XI, candidates=None) -> dict:
    """Initial design, then fit, propose, evaluate, repeat.

    Arguments:
      ``objective``   callable, ``(m, d) array -> (m,) array``
      ``space``       the search box, as returned by ``load_data``
      ``n_init``      evaluations spent on the initial design
      ``n_iter``      evaluations spent on proposals; total budget is
                      ``n_init + n_iter``
      ``rng``         a generator from ``make_rng``. The ONLY randomness here.
                      Do not create your own inside this function.
      ``xi``          passed straight to ``propose_next``
      ``candidates``  the pool to search over. ``None`` means
                      ``candidate_grid(space)``; the tests pass a small pool.

    Steps:
      1. ``pool = candidate_grid(space)`` when ``candidates`` is None, otherwise
         ``np.asarray(candidates, dtype=float)`` (at least 2-d).
      2. Initial design: ``idx = rng.choice(len(pool), size=n_init, replace=False)``.
         Evaluate the objective on ``pool[idx]`` in that order. Call the
         objective ONCE on the whole block, not once per row.
      3. Repeat ``n_iter`` times:
           a. fit a surrogate on EVERYTHING evaluated so far:
              ``GPSurrogate(space).fit(X_seen, y_seen)``. The history grows by
              one row each iteration and the fit must see all of it. Refitting on
              a slice, or fitting once before the loop, throws away exactly the
              thing that makes this method different from random search.
           b. ``remaining`` = the pool rows NOT yet evaluated, in pool order.
           c. ``j = propose_next(surrogate, remaining, best_y, xi)`` where
              ``best_y`` is the largest value evaluated so far. Call the
              module-level ``propose_next``; the tests replace it to check what
              you passed in.
           d. Evaluate the objective at ``remaining[j]`` and append the point and
              its value to the history.
         A point already evaluated is never proposed again: the objective is a
         pure function, so re-evaluating it costs a slot in the budget and
         returns a number you already have.
      4. ``return make_trace(X_seen, y_seen, n_init, n_iter)``.

    Raise ``ValueError`` if ``n_init < 1`` or if ``n_init + n_iter`` is larger
    than the pool.

    The trace, not the best point, is the result: the report needs the
    best-so-far curve, and the curve needs every evaluation in order.
    """
    raise NotImplementedError
# ============================ END TODO (Task 3) ==============================


# ====== TODO (Task 4): the same budget, three methods, several seeds =========
def run_experiment(objective, space, seeds=SEEDS, budget: int = SMALL_BUDGET,
                   n_init: int = N_INIT, xi: float = XI, target: float = TARGET) -> dict:
    """Bayesian optimization against random search and against Lab 4-2's grid.

    Same objective, same budget, several seeds. Lab 8's
    rule applies unchanged: a difference smaller than the seed spread is not a
    result, so the spread has to be in the output next to the means.

    For each seed, in the order given, run the three methods:
      ``"bo"``      ``bayes_opt_loop(objective, space, n_init, budget - n_init,
                    make_rng(seed), xi)``
      ``"random"``  ``random_search(objective, space, budget, make_rng(seed))``
      ``"grid"``    ``grid_search(objective, space, budget)``  (no seed; the
                    lattice is fixed, so every seed gives the same trace)

    Build each method a fresh generator with ``make_rng(seed)``. Sharing one
    generator between two methods makes the second one depend on how many
    numbers the first one happened to draw.

    Returns:

      ================  =====================================================
      "budget"          int(budget)
      "n_init"          int(n_init)
      "seeds"           list(seeds)
      "curves"          {method: (n_seeds, budget) array of best-so-far}
      "final"           {method: (n_seeds,) array, the last column of "curves"}
      "mean"            {method: float}, mean of "final", round(..., 4)
      "std"             {method: float}, SAMPLE std of "final" (ddof=1),
                        round(..., 4)
      "time_to_target"  {method: (n_seeds,) int array}. The 1-based number of
                        evaluations at which best-so-far first reaches
                        ``target``, or ``budget + 1`` for a seed that never
                        reaches it (so "never" sorts after "on the last one").
      "gap"             mean["bo"] - mean["random"], round(..., 4)
      "beats_spread"    bool: "gap" > the larger of std["bo"] and
                        std["random"]. This is the only line in the output that
                        claims anything.
      ================  =====================================================

    Methods appear in the order "bo", "random", "grid" in every sub-dict.
    """
    raise NotImplementedError
# ============================ END TODO (Task 4) ==============================


def main() -> dict:
    """DO NOT MODIFY. Writes results.json with the course-wide schema."""
    set_seed()
    t0 = time.perf_counter()
    objective, space = load_data(DATA_PATH)
    pool = candidate_grid(space)
    pool_y = objective(pool)
    truth = int(np.argmax(pool_y))

    small = run_experiment(objective, space, SEEDS, SMALL_BUDGET, N_INIT, XI, TARGET)
    large = run_experiment(objective, space, SEEDS, LARGE_BUDGET, N_INIT, XI, TARGET)

    trace = bayes_opt_loop(objective, space, N_INIT, SMALL_BUDGET - N_INIT,
                           make_rng(SEED), XI)

    # The worked example of the concept note, section 4: two candidates, one
    # already good and almost certain, one unknown. xi decides which one wins.
    mu = np.array([0.92, 0.70])
    sigma = np.array([0.02, 0.25])
    ei_low = expected_improvement(mu, sigma, 0.85, 0.0)
    ei_high = expected_improvement(mu, sigma, 0.85, 0.10)

    class _Fixed:
        def predict(self, X):
            return mu, sigma

    results = {
        "lab": "lab12_2",
        "student_id": STUDENT_ID,
        "name": STUDENT_NAME,
        "seed": SEED,
        "metrics": {
            "n_candidates": int(len(pool)),
            "n_init": N_INIT,
            "xi": XI,
            "pool_best_y": float(round(float(pool_y[truth]), 4)),
            "pool_best_x": [float(round(v, 4)) for v in pool[truth]],
            "bo_best_y": float(round(trace["best_y"], 4)),
            "bo_best_x": [float(round(v, 4)) for v in trace["best_x"]],
            "bo_found_pool_best": bool(np.allclose(trace["best_x"], pool[truth])),
            "small_budget": int(small["budget"]),
            "small_bo_mean": small["mean"]["bo"], "small_bo_std": small["std"]["bo"],
            "small_random_mean": small["mean"]["random"],
            "small_random_std": small["std"]["random"],
            "small_grid_mean": small["mean"]["grid"], "small_grid_std": small["std"]["grid"],
            "small_gap": small["gap"], "small_beats_spread": small["beats_spread"],
            "small_bo_time_to_target": int(np.median(small["time_to_target"]["bo"])),
            "small_random_time_to_target": int(np.median(small["time_to_target"]["random"])),
            "large_budget": int(large["budget"]),
            "large_bo_mean": large["mean"]["bo"], "large_bo_std": large["std"]["bo"],
            "large_random_mean": large["mean"]["random"],
            "large_random_std": large["std"]["random"],
            "large_grid_mean": large["mean"]["grid"], "large_grid_std": large["std"]["grid"],
            "large_gap": large["gap"], "large_beats_spread": large["beats_spread"],
            "large_bo_time_to_target": int(np.median(large["time_to_target"]["bo"])),
            "large_random_time_to_target": int(np.median(large["time_to_target"]["random"])),
            "ei_exploit": float(round(float(ei_low[0]), 6)),
            "ei_explore": float(round(float(ei_low[1]), 6)),
            "ei_exploit_high_xi": float(round(float(ei_high[0]), 6)),
            "ei_explore_high_xi": float(round(float(ei_high[1]), 6)),
            "choice_low_xi": int(propose_next(_Fixed(), np.zeros((2, 2)), 0.85, 0.0)),
            "choice_high_xi": int(propose_next(_Fixed(), np.zeros((2, 2)), 0.85, 0.10)),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    out = Path(__file__).resolve().parent.parent / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
