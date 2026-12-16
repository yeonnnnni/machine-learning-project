"""Lab 12-1 public tests. DO NOT MODIFY.

Run: python -m pytest tests/ -q
Grading also runs hidden tests (different environments, edge cases, determinism).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import lab12_1  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "warehouse_mdp.npz"


@pytest.fixture(scope="module")
def mdp():
    return lab12_1.load_data(DATA)


def chain_mdp():
    """A three-state chain, small enough to back up by hand.

    state 0 is one step from the goal, state 1 is behind it, state 2 is the
    terminal goal. Action 0 waits, action 1 advances and sometimes slips back.
    """
    P = np.zeros((3, 2, 3))
    P[0, 0] = [1.0, 0.0, 0.0]
    P[0, 1] = [0.3, 0.0, 0.7]
    P[1, 0] = [0.0, 1.0, 0.0]
    P[1, 1] = [0.8, 0.2, 0.0]
    P[2, 0] = P[2, 1] = [0.0, 0.0, 1.0]
    reward_on_entry = np.array([0.0, 0.0, 10.0])
    R = np.zeros((3, 2))
    R[0] = P[0] @ reward_on_entry          # [0.0, 7.0]
    R[1] = P[1] @ reward_on_entry          # [0.0, 0.0]
    terminal = np.array([False, False, True])
    return lab12_1.MDP(P, R, reward_on_entry, terminal, start_state=1)


def corridor_mdp():
    """Two non-terminal states in a line, everything deterministic.

    Action 0 steps forward, action 1 steps back. From state 1, forward enters
    the terminal goal, worth +1.
    """
    P = np.zeros((3, 2, 3))
    P[0, 0] = [0.0, 1.0, 0.0]
    P[0, 1] = [1.0, 0.0, 0.0]
    P[1, 0] = [0.0, 0.0, 1.0]
    P[1, 1] = [1.0, 0.0, 0.0]
    P[2, 0] = P[2, 1] = [0.0, 0.0, 1.0]
    reward_on_entry = np.array([0.0, 0.0, 1.0])
    R = np.zeros((3, 2))
    R[0] = P[0] @ reward_on_entry
    R[1] = P[1] @ reward_on_entry
    return lab12_1.MDP(P, R, reward_on_entry,
                     np.array([False, False, True]), start_state=0)


def test_value_iteration_solves_the_shipped_environment(mdp):
    v, policy, n_iterations = lab12_1.value_iteration(mdp, lab12_1.GAMMA)
    assert np.asarray(v).shape == (mdp.n_states,)
    assert np.asarray(policy).shape == (mdp.n_states,)
    assert 1 <= n_iterations < lab12_1.VI_MAX_ITER          # it converged, it did not run out
    # the returned V satisfies the Bellman optimality equation at every state
    backup = lab12_1.q_from_v(mdp, v, lab12_1.GAMMA).max(axis=1)
    assert np.abs(np.asarray(v) - backup).max() < 1e-6
    # terminal states absorb with reward 0, so their value stays at 0
    assert np.abs(np.asarray(v)[mdp.terminal]).max() < 1e-12
    # the policy is greedy with respect to the returned V
    q = lab12_1.q_from_v(mdp, v, lab12_1.GAMMA)
    assert np.allclose(q[np.arange(mdp.n_states), np.asarray(policy).astype(int)],
                       q.max(axis=1), atol=1e-9)
    # the exact value of the returned policy IS the returned value function
    assert np.abs(lab12_1.policy_value(mdp, np.asarray(policy).astype(int), lab12_1.GAMMA)
                  - np.asarray(v)).max() < 1e-6


def test_value_iteration_sweeps_are_synchronous_and_break_ties_low():
    chain = chain_mdp()
    # one sweep from V = 0 is just the best immediate reward
    v1, _, k1 = lab12_1.value_iteration(chain, 0.9, tol=0.0, max_iterations=1)
    assert k1 == 1
    assert np.allclose(v1, [7.0, 0.0, 0.0])
    # the second sweep must read the FIRST sweep's values, not the ones it is
    # writing. In place, state 1 would see 8.89 and come out at 6.4008.
    v2, _, k2 = lab12_1.value_iteration(chain, 0.9, tol=0.0, max_iterations=2)
    assert k2 == 2
    assert np.allclose(v2, [8.89, 5.04, 0.0])
    # ties go to the smallest action index
    tie = corridor_mdp()
    tie.R[:] = 0.0                       # every action is now equally good
    tie.P[0, 1] = [1.0, 0.0, 0.0]
    _, policy, _ = lab12_1.value_iteration(tie, 0.9)
    assert list(np.asarray(policy).astype(int)) == [0, 0, 0]


def test_epsilon_greedy_explores_and_exploits_reproducibly():
    row = np.array([0.0, 3.0, 1.0, 3.0])
    # epsilon = 0: always the largest value, ties to the smallest index
    assert lab12_1.epsilon_greedy(row, 0.0, np.random.default_rng(1)) == 1
    assert lab12_1.epsilon_greedy(np.zeros(4), 0.0, np.random.default_rng(1)) == 0
    # the same generator state gives the same choices (D-77: how many numbers
    # are drawn per call is not checked)
    first = [lab12_1.epsilon_greedy(row, 0.5, np.random.default_rng(7)) for _ in range(3)]
    assert len(set(first)) == 1
    # epsilon = 1: uniform over all actions, including the greedy one
    rng = np.random.default_rng(0)
    counts = np.bincount([lab12_1.epsilon_greedy(row, 1.0, rng) for _ in range(4000)],
                         minlength=4)
    assert counts.min() > 850 and counts.max() < 1150
    # the same generator gives the same actions
    a = [lab12_1.epsilon_greedy(row, 0.3, np.random.default_rng(5)) for _ in range(3)]
    assert a == [lab12_1.epsilon_greedy(row, 0.3, np.random.default_rng(5)) for _ in range(3)]
    # q_row is a view into the Q table, so it must come back untouched
    before = row.copy()
    lab12_1.epsilon_greedy(row, 0.5, np.random.default_rng(3))
    assert np.array_equal(row, before)


def test_q_learning_update_bootstraps_with_the_max_and_stops_at_terminal():
    q = np.zeros((2, 4))
    q[0, 1] = 2.0
    q[1] = [1.0, 4.0, -2.0, 3.0]          # the max is 4.0, at action 1
    delta = lab12_1.q_learning_update(q, 0, 1, 10.0, 1, False, 0.1, 0.9)
    assert delta == pytest.approx(10.0 + 0.9 * 4.0 - 2.0)     # 11.6
    assert q[0, 1] == pytest.approx(2.0 + 0.1 * 11.6)         # 3.16
    assert np.allclose(q[1], [1.0, 4.0, -2.0, 3.0])           # only q[s, a] moves
    # the same transition, now terminal: nothing is bootstrapped
    q = np.zeros((2, 4))
    q[0, 1] = 2.0
    q[1] = [1.0, 4.0, -2.0, 3.0]
    delta = lab12_1.q_learning_update(q, 0, 1, 10.0, 1, True, 0.1, 0.9)
    assert delta == pytest.approx(8.0)
    assert q[0, 1] == pytest.approx(2.8)
    # gamma multiplies the bootstrap term only, never the reward
    q = np.zeros((2, 2))
    q[1] = [0.0, 10.0]
    assert lab12_1.q_learning_update(q, 0, 0, 1.0, 1, False, 1.0, 0.5) == pytest.approx(6.0)


def test_train_q_learning_follows_the_schedule_and_the_rng():
    env = lab12_1.TabularEnv(corridor_mdp())
    seen = []

    def schedule(episode):
        seen.append(episode)
        return 0.0                        # never explore: the run is forced

    q, returns = lab12_1.train_q_learning(env, 2, alpha=0.5, gamma=0.9,
                                        epsilon_schedule=schedule,
                                        rng=np.random.default_rng(0), max_steps=10)
    assert seen == [0, 1]                 # once per episode, with the episode index
    assert np.asarray(q).shape == (3, 2)
    assert np.asarray(returns).shape == (2,)
    assert list(np.asarray(returns)) == [1.0, 1.0]        # undiscounted sums
    # hand-computed: episode 0 leaves q[0,0] at 0 because q[1] is still 0 when
    # the first step is updated; episode 1 then picks up the discounted value.
    assert q[0, 0] == pytest.approx(0.225)
    assert q[1, 0] == pytest.approx(0.75)
    assert np.count_nonzero(q) == 2
    # the same generator must give the same run
    q2, r2 = lab12_1.train_q_learning(env, 30, 0.2, 0.9, lab12_1.constant_epsilon(0.4),
                                    np.random.default_rng(11), max_steps=10)
    q3, r3 = lab12_1.train_q_learning(env, 30, 0.2, 0.9, lab12_1.constant_epsilon(0.4),
                                    np.random.default_rng(11), max_steps=10)
    assert np.array_equal(q2, q3) and np.array_equal(r2, r3)
    q4, _ = lab12_1.train_q_learning(env, 30, 0.2, 0.9, lab12_1.constant_epsilon(0.4),
                                   np.random.default_rng(12), max_steps=10)
    assert not np.array_equal(q2, q4)     # a different generator is a different run


def test_run_experiment_has_something_to_report(mdp):
    schedules = {"constant_0.30": lab12_1.constant_epsilon(0.30),
                 "decay": lab12_1.linear_decay_epsilon(1.00, 0.05, int(1200 * 0.6))}
    out = lab12_1.run_experiment(mdp, schedules, seeds=(42, 43, 44), episodes=1200)
    assert set(out) == {"gamma", "episodes", "seeds", "v_star_start", "vi_iterations",
                        "optimal_action_start", "v_random_start", "schedules",
                        "best_schedule"}
    assert out["v_star_start"] == pytest.approx(4.1287, abs=1e-4)
    assert out["optimal_action_start"] == "right"          # the shortcut, at gamma 0.90
    assert out["v_random_start"] == pytest.approx(-3.0659, abs=1e-4)
    assert list(out["schedules"]) == ["constant_0.30", "decay"]

    for entry in out["schedules"].values():
        for metric in lab12_1.METRIC_NAMES:
            assert len(entry[f"{metric}_per_seed"]) == 3
            assert entry[f"{metric}_mean"] == pytest.approx(
                np.mean(entry[f"{metric}_per_seed"]), abs=5e-4)
            assert entry[f"{metric}_std"] == pytest.approx(
                np.std(entry[f"{metric}_per_seed"], ddof=1), abs=5e-4)

    assert out["best_schedule"] in out["schedules"]
    best = out["schedules"][out["best_schedule"]]
    assert best["v_start_overlaps_best"] is True           # rank 1 always overlaps itself
    # both schedules learn something far better than chance (-3.07 at the start).
    # D-77: the thresholds hold over many seed triples and draw orders, so a
    # correct implementation does not depend on these three seeds being lucky.
    for entry in out["schedules"].values():
        assert entry["v_start_mean"] > out["v_random_start"] + 3.5
        assert entry["match_rate_mean"] > 0.6
