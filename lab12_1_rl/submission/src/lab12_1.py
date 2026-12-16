"""Lab 12-1 — Reinforcement learning: value iteration and Q-learning.

Machine Learning Project (53744-01), Fall 2026.

Every earlier lab started from a table somebody had already labelled. This one
has no dataset. The agent produces its own data by acting, which breaks two
things you have relied on all semester: the data distribution moves as the
policy changes, and the feedback is delayed, so nothing says which action was
wrong. The environment is small enough that the optimal policy can be computed
exactly, which is what gives the learned policy something to be measured
against.

Fill in every TODO block. Do NOT rename functions or change their
signatures/return types — automated (public + hidden) tests call them directly.
Run:        python src/lab12_1.py
Self-check: python -m pytest tests/ -q
"""
import json
import time
from pathlib import Path

import numpy as np

# ---- Fill in your information (used in results.json) ----
STUDENT_ID = "20231879"   # TODO: your student id
STUDENT_NAME = "LeeJeongyeon"     # TODO: your name in Korean or roman letters — "홍길동" / "HongGildong"

SEED = 42  # fixed for the whole course — DO NOT CHANGE
SEEDS = (42, 43, 44, 45, 46)  # every schedule is repeated over these seeds
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse_mdp.npz"

# Action order is part of the spec. Index 0 is "up", and every tie is broken by
# the SMALLEST index, so an all-zero Q table makes the robot walk upwards.
ACTION_NAMES = ("up", "right", "down", "left")

GAMMA = 0.90        # the discount the lab trains with
GAMMA_FAR = 0.99    # the same environment, a more far-sighted agent
VI_TOL = 1e-10
VI_MAX_ITER = 1000

EPISODES = 3000
ALPHA = 0.1
MAX_STEPS = 100     # an episode is cut off after this many steps
MC_EPISODES = 500   # sampled episodes behind the reported undiscounted returns


def set_seed(seed: int = SEED) -> None:
    """DO NOT MODIFY. Seeds numpy's global generator.

    Only ``mc_return`` reads the global generator. Everything you write takes an
    explicit ``rng`` argument instead, so the tests can hand it a generator of
    their own and demand the same answer twice.
    """
    np.random.seed(seed)


class MDP:
    """DO NOT MODIFY. A finite Markov decision process, held as tables.

    Attributes
      P                (n_states, n_actions, n_states) transition probabilities.
                       ``P[s, a, s2]`` is the probability of landing in ``s2``.
      R                (n_states, n_actions) EXPECTED immediate reward,
                       ``R[s, a] = sum_s2 P[s, a, s2] * reward_on_entry[s2]``
                       for a non-terminal ``s``, and 0 for a terminal one.
      reward_on_entry  (n_states,) the reward for entering a state. This is the
                       number the environment actually hands out.
      terminal         (n_states,) bool. A terminal state absorbs: it loops back
                       to itself with reward 0, so V(terminal) stays 0.
      start_state      int, every episode begins here.
      coords, cell_type, n_rows, n_cols, blocked, slip
                       grid metadata, used only for drawing.
    """

    def __init__(self, P, R, reward_on_entry, terminal, start_state, **meta):
        self.P = np.asarray(P, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.reward_on_entry = np.asarray(reward_on_entry, dtype=float)
        self.terminal = np.asarray(terminal, dtype=bool)
        self.start_state = int(start_state)
        self.n_states, self.n_actions = self.R.shape
        for key, value in meta.items():
            setattr(self, key, value)

    @property
    def nonterminal_states(self) -> np.ndarray:
        """Indices of the states an agent can actually act in."""
        return np.flatnonzero(~self.terminal)


def load_data(path: str | Path = DATA_PATH) -> MDP:
    """DO NOT MODIFY. Reads the shipped environment tables into an MDP."""
    with np.load(path) as f:
        arrays = {k: f[k] for k in f.files}
    return MDP(arrays.pop("P"), arrays.pop("R"), arrays.pop("reward_on_entry"),
               arrays.pop("terminal"), arrays.pop("start_state"), **arrays)


class TabularEnv:
    """DO NOT MODIFY. The MDP seen as something to act in, one step at a time.

    The environment holds no episode state: you pass the current state in and
    get the next one back. That is what lets a test replay a run exactly.
    """

    def __init__(self, mdp: MDP):
        self.mdp = mdp
        self.n_states, self.n_actions = mdp.n_states, mdp.n_actions
        self.start_state = mdp.start_state
        self.cumulative_p = mdp.P.cumsum(axis=2)

    def is_terminal(self, state: int) -> bool:
        return bool(self.mdp.terminal[int(state)])

    def step(self, state: int, action: int, rng: np.random.Generator):
        """One transition. Returns ``(next_state, reward, done)``.

        Draws exactly one number from ``rng``. Calling this on a terminal state
        raises ValueError: an episode has to stop when ``done`` is True.
        """
        state, action = int(state), int(action)
        if self.mdp.terminal[state]:
            raise ValueError(f"step() called on terminal state {state}")
        u = float(rng.random())
        nxt = int(np.searchsorted(self.cumulative_p[state, action], u, side="right"))
        nxt = min(nxt, self.n_states - 1)
        return nxt, float(self.mdp.reward_on_entry[nxt]), bool(self.mdp.terminal[nxt])


def q_from_v(mdp: MDP, v, gamma: float) -> np.ndarray:
    """DO NOT MODIFY. One Bellman backup: ``Q[s, a] = R[s, a] + gamma * P[s, a] . v``."""
    return mdp.R + gamma * (mdp.P @ np.asarray(v, dtype=float))


def policy_value(mdp: MDP, policy, gamma: float) -> np.ndarray:
    """DO NOT MODIFY. The EXACT value function of ``policy``, no sampling.

    Solves ``(I - gamma * P_pi) V = R_pi`` with ``numpy.linalg.solve``.
    ``policy`` is either a 1-D array of action indices (one per state) or a
    2-D (n_states, n_actions) array of action probabilities.
    """
    policy = np.asarray(policy)
    if policy.ndim == 1:
        onehot = np.zeros((mdp.n_states, mdp.n_actions))
        onehot[np.arange(mdp.n_states), policy.astype(int)] = 1.0
        policy = onehot
    p_pi = np.einsum("sa,sat->st", policy, mdp.P)
    r_pi = np.einsum("sa,sa->s", policy, mdp.R)
    return np.linalg.solve(np.eye(mdp.n_states) - gamma * p_pi, r_pi)


def uniform_random_policy(mdp: MDP) -> np.ndarray:
    """DO NOT MODIFY. The (n_states, n_actions) policy that picks uniformly."""
    return np.full((mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions)


def mc_return(env: TabularEnv, policy=None, n_episodes: int = MC_EPISODES,
              max_steps: int = MAX_STEPS) -> float:
    """DO NOT MODIFY. Mean UNDISCOUNTED return of ``policy`` over sampled episodes.

    ``policy=None`` means the uniform-random policy. The generator is seeded
    from numpy's global generator, so ``set_seed()`` is what makes this number
    reproducible. It is the only function in the file that reads global state.
    """
    rng = np.random.default_rng(int(np.random.randint(0, 2 ** 31 - 1)))
    total = 0.0
    for _ in range(n_episodes):
        state, episode_return = env.start_state, 0.0
        for _ in range(max_steps):
            action = (int(rng.integers(env.n_actions)) if policy is None
                      else int(np.asarray(policy)[state]))
            state, reward, done = env.step(state, action, rng)
            episode_return += reward
            if done:
                break
        total += episode_return
    return float(total / n_episodes)


def constant_epsilon(value: float):
    """DO NOT MODIFY. A schedule that explores at the same rate forever."""
    def schedule(episode: int) -> float:
        return float(value)
    return schedule


def linear_decay_epsilon(start: float, end: float, decay_episodes: int):
    """DO NOT MODIFY. ``start`` falls linearly to ``end`` over ``decay_episodes``,
    then stays at ``end``."""
    def schedule(episode: int) -> float:
        if decay_episodes <= 0 or episode >= decay_episodes:
            return float(end)
        return float(start + (end - start) * (episode / decay_episodes))
    return schedule


# The three schedules compared in Task 4. Same agent, same budget, same seeds:
# only how much it explores changes.
# NOTE: the decay schedule's length is fixed from EPISODES at import time. If
# you explore with run_experiment(mdp, episodes=<smaller>), the decay will not
# have finished — rebuild the schedule for that episode count before concluding
# anything about "decay vs constant".
EPSILON_SCHEDULES = {
    "constant_0.30": constant_epsilon(0.30),
    "constant_0.05": constant_epsilon(0.05),
    "decay_1.00_to_0.05": linear_decay_epsilon(1.00, 0.05, int(EPISODES * 0.6)),
}

METRIC_NAMES = ("match_rate", "v_start", "train_return")


# ============ TODO (Task 1): value iteration, the exact ground truth =========
def value_iteration(mdp: MDP, gamma: float = GAMMA, tol: float = VI_TOL,
                    max_iterations: int = VI_MAX_ITER):
    """Bellman optimality backups until the value function stops moving.

    Returns ``(v, policy, n_iterations)``.

    The sweep is SYNCHRONOUS: every state in one sweep is backed up from the
    value function of the PREVIOUS sweep, never from values written earlier in
    the same sweep. Writing into ``v`` as you go is a different algorithm; it
    also converges, but to a different sequence of iterates, and the hidden
    tests compare your iterates against the synchronous ones.

    Steps:
      1. ``v = np.zeros(mdp.n_states)``.
      2. Repeat, for ``iteration`` = 1, 2, ..., ``max_iterations``:
           a. ``q = q_from_v(mdp, v, gamma)``  (all states, from the old ``v``)
           b. ``v_new = q.max(axis=1)``
           c. ``delta = float(np.max(np.abs(v_new - v)))``
           d. ``v = v_new``
           e. stop as soon as ``delta < tol``
      3. ``n_iterations`` is the number of sweeps actually performed. If the
         loop never met the tolerance it is ``max_iterations``.
      4. ``policy`` is the greedy policy of the RETURNED ``v``: recompute
         ``q_from_v(mdp, v, gamma)`` once more and take the argmax of each row.
         TIES GO TO THE SMALLEST ACTION INDEX, which is what ``np.argmax``
         already does. Do not break ties at random: the answer stops being
         reproducible, and several states of this environment do have ties.

    Terminal states need no special case. They loop back to themselves with
    reward 0, so their value stays at 0 on its own.

    Return types: ``v`` a float array of shape (n_states,), ``policy`` an
    integer array of shape (n_states,), ``n_iterations`` an int.
    """
    # raise NotImplementedError

    # 1. 상태 가치 배열과 완료한 sweep 수를 0으로 초기화함.
    v = np.zeros(mdp.n_states, dtype=float)
    n_iterations = 0

    for iteration in range(1, max_iterations + 1):
        # 2. 이전 v로 모든 상태-행동의 Q를 한꺼번에 계산함.
        q = q_from_v(mdp, v, gamma)

        # 3. 각 상태의 Q 행에서 최댓값을 골라 새 배열을 만듦.
        v_new = q.max(axis=1)

        # 4. 이전 배열과 새 배열의 최대 절대 차이를 계산함.
        delta = float(np.max(np.abs(v_new - v)))

        # 5. v를 새 배열로 교체하고 sweep 수를 기록함.
        v = v_new
        n_iterations = iteration

        # 6. 변화량이 tol보다 작으면 반복 종료함.
        if delta < tol:
            break

    # 7. 반환할 최종 v로 Q를 다시 계산함.
    q_final = q_from_v(mdp, v, gamma)

    # 8. 각 행의 argmax로 행동을 고름. 동점이면 가장 작은 인덱스 선택함.
    policy = q_final.argmax(axis=1)

    # 9. 가치 배열, 정책 배열, sweep 수를 반환함.
    return v, policy, n_iterations


# ============================ END TODO (Task 1) ==============================


# ====== TODO (Task 2): how to act, and how to learn from one transition ======
def epsilon_greedy(q_row, epsilon: float, rng: np.random.Generator) -> int:
    """Pick an action for ONE state from its row of Q values.

    The specified order:
      1. Draw ``u = float(rng.random())`` first, on every call, even when
         ``epsilon`` is 0. That keeps your run step-for-step comparable with
         the reference run. Skipping the draw when ``epsilon`` is 0 is still a
         correct epsilon-greedy, just a different run; the tests check what
         the rule does, not how many numbers you draw.
      2. If ``u < epsilon``: EXPLORE, return ``int(rng.integers(len(q_row)))``,
         a uniform action. Note that the greedy action is one of the candidates:
         exploring does not mean avoiding it.
      3. Otherwise: EXPLOIT, return the index of the largest value in
         ``q_row``, TIES GOING TO THE SMALLEST INDEX (``int(np.argmax(q_row))``).

    Do not modify ``q_row``; it is a view into the Q table.
    """
    # raise NotImplementedError

    # 1. epsilon이 0이어도 입력받은 rng에서 난수를 먼저 뽑음.
    u = float(rng.random())

    # 2. 탐색이면 전체 행동에서 하나를 균등하게 뽑아 반환함.
    if u < epsilon:
        return int(rng.integers(len(q_row)))

    # 3. 활용이면 q_row를 읽어서 argmax로 고름. 동점이면 가장 작은 인덱스 선택함.
    return int(np.argmax(q_row))


def q_learning_update(q: np.ndarray, s: int, a: int, r: float, s_next: int,
                      done: bool, alpha: float, gamma: float) -> float:
    """One temporal-difference update of ``q``, IN PLACE. Returns the TD error.

    The target:
      * ``done`` is True:  ``target = r``. The episode is over, there is no
        next state to be worth anything, so nothing is bootstrapped. Adding
        ``gamma * max(q[s_next])`` here credits the agent with a future it
        will never have, and it is the single most common bug in this lab.
      * ``done`` is False: ``target = r + gamma * max(q[s_next])``.

    The MAXIMUM over the next state's row is what makes this off-policy: the
    target assumes the best action from ``s_next``, not the one the behaviour
    policy will actually take. Reading ``q[s_next, a_next]`` for the action the
    agent goes on to take is SARSA, a different algorithm with a different
    answer, and the hidden tests separate the two.

    Then:
      ``delta = target - q[s, a]``   (computed BEFORE q changes)
      ``q[s, a] = q[s, a] + alpha * delta``
      return ``float(delta)``
    """
    # raise NotImplementedError

    # 1. 관측한 보상 r로 TD target을 초기화함.
    target = r

    # 2. 다음 상태에서 계속 진행할 수 있을 때만 할인된 최대 Q를 더함.
    if not done:
        target += gamma * q[s_next].max()

    # 3. 갱신 전 Q를 target에서 빼서 TD error를 구함.
    delta = target - q[s, a]

    # 4. 현재 상태-행동의 Q 원소만 제자리에서 갱신함.
    q[s, a] += alpha * delta

    # 5. 갱신에 사용한 TD error를 float로 반환함.
    return float(delta)

# ============================ END TODO (Task 2) ==============================


# ============== TODO (Task 3): the loop that collects its own data ===========
def train_q_learning(env: TabularEnv, episodes: int, alpha: float, gamma: float,
                     epsilon_schedule, rng: np.random.Generator,
                     max_steps: int = MAX_STEPS):
    """Run Q-learning for ``episodes`` episodes. Returns ``(q, returns)``.

    ``q``       (n_states, n_actions) float array, STARTED FROM ZEROS.
    ``returns`` float array of length ``episodes``. Entry ``i`` is the
                UNDISCOUNTED sum of the rewards collected in episode ``i``.
                Do not discount it: this is what the run actually earned, and
                the learning curve in your report is built from it.

    One episode, for ``episode`` = 0, 1, ..., ``episodes`` - 1:
      1. ``epsilon = float(epsilon_schedule(episode))``. Call the schedule
         EXACTLY ONCE per episode, with the 0-based episode index, before the
         first step, and use that one value for every step of the episode.
      2. ``state = env.start_state``.
      3. Up to ``max_steps`` times:
           a. ``action = epsilon_greedy(q[state], epsilon, rng)``
           b. ``next_state, reward, done = env.step(state, action, rng)``
           c. ``q_learning_update(q, state, action, reward, next_state, done,
              alpha, gamma)``
           d. add ``reward`` to the episode return, then ``state = next_state``
           e. stop the episode if ``done``
      4. An episode that is still running after ``max_steps`` steps is simply
         cut off. Its last transition was not terminal, so it bootstrapped like
         any other.

    Pass ``rng`` down to ``epsilon_greedy`` and ``env.step``. Do not create a
    generator inside this function and do not touch ``np.random``: the same
    generator must give the same run every time.
    """
    # raise NotImplementedError

    # 1. Q 테이블과 에피소드별 보상 기록을 0으로 초기화함.
    q = np.zeros((env.n_states, env.n_actions), dtype=float)
    returns = np.zeros(episodes, dtype=float)

    for episode in range(episodes):
        # 2. 0부터 시작하는 에피소드 인덱스로 epsilon을 한 번 구함.
        epsilon = float(epsilon_schedule(episode))

        # 3. 시작 상태와 현재 에피소드의 보상 합계를 초기화함.
        state = env.start_state
        episode_return = 0.0

        for _ in range(max_steps):
            # 4. 현재 상태의 Q 행으로 실행할 행동을 고름.
            action = epsilon_greedy(q[state], epsilon, rng)

            # 5. 같은 rng를 환경에 넘겨 다음 상태, 보상, done을 받음.
            next_state, reward, done = env.step(state, action, rng)

            # 6. 환경에서 받은 done 그대로 현재 전이를 Q에 반영함.
            q_learning_update(
                q, state, action, reward, next_state, done, alpha, gamma
            )

            # 7. 보상을 할인 없이 더하고 다음 상태로 이동함.
            episode_return += reward
            state = next_state

            # 8. 터미널 상태에 도달하면 스텝 반복 종료함.
            if done:
                break

        # 9. 종료 또는 스텝 제한까지 누적한 보상을 저장함.
        returns[episode] = episode_return

    # 10. 최종 Q 테이블과 에피소드별 보상 합계를 반환함.
    return q, returns


# ============================ END TODO (Task 3) ==============================


# ===== TODO (Task 4): learned against exact, over schedules and seeds ========
def run_experiment(mdp: MDP, schedules=None, seeds=SEEDS, episodes: int = EPISODES,
                   alpha: float = ALPHA, gamma: float = GAMMA,
                   max_steps: int = MAX_STEPS) -> dict:
    """Compare every epsilon schedule against the exact optimum and against chance.

    ``schedules`` maps a name to an epsilon schedule; ``None`` means
    ``EPSILON_SCHEDULES``. Every schedule is run with every seed of ``seeds``,
    each run starting from a fresh ``np.random.default_rng(seed)``.

    Reference quantities, computed once:
      * ``v_star, pi_star, n_iterations = value_iteration(mdp, gamma)``
      * ``q_star = q_from_v(mdp, v_star, gamma)``
      * the uniform-random policy's exact value, ``policy_value(mdp,
        uniform_random_policy(mdp), gamma)``.

    One run, for schedule ``name`` and seed ``seed``:
      1. ``q, returns = train_q_learning(env, episodes, alpha, gamma,
         schedules[name], np.random.default_rng(seed), max_steps)``
      2. ``policy = q.argmax(axis=1)``, ties to the smallest index.
      3. ``"match_rate"``: the fraction of NON-TERMINAL states where the learned
         action is an optimal one, that is ``q_star[s, policy[s]] >=
         q_star[s].max() - 1e-8``. The tolerance matters: several states have
         two equally optimal actions, and picking the other one is not a
         mistake. Terminal states are excluded, because the agent never acts
         in them and never learns anything about them.
      4. ``"v_start"``: ``policy_value(mdp, policy, gamma)[mdp.start_state]``,
         the exact value of the learned policy, not an average of rollouts.
      5. ``"train_return"``: the mean of the LAST ``max(1, episodes // 5)``
         entries of ``returns``. This is what the run earned while it was still
         exploring, so it prices exploration rather than the final policy.

    Aggregation, for each of the three metrics in ``METRIC_NAMES``:
      ``"<metric>_per_seed"``  the per-seed values in the order of ``seeds``,
                               each rounded to 4 decimals
      ``"<metric>_mean"``      mean, rounded to 4 decimals
      ``"<metric>_std"``       SAMPLE standard deviation, ddof=1, rounded to 4
                               decimals. One seed cannot estimate a spread:
                               use ``float("nan")``, not 0.0.
      ``"<metric>_overlaps_best"``
                               True when this schedule's mean +- std interval
                               touches that of the best schedule for the SAME
                               metric — each metric picks its OWN best here;
                               do not reuse the overall "best_schedule" key
                               below — that is ``mean + s >= best_mean -
                               best_s`` with 0.0 used in place of nan, using
                               the rounded numbers above. The best schedule is
                               the one with the highest mean, ties broken by
                               name ascending, and it is always True.

    Returns a dict with EXACTLY these keys:

      ==================  ===================================================
      "gamma"             float(gamma)
      "episodes"          int(episodes)
      "seeds"             list(int) of the seeds used
      "v_star_start"      round(v_star[mdp.start_state], 4)
      "vi_iterations"     int, from value_iteration
      "optimal_action_start"
                          ACTION_NAMES[pi_star[mdp.start_state]]
      "v_random_start"    round(..., 4), the uniform-random policy at the start
      "schedules"         {name: the dict of aggregates above}, one entry per
                          schedule, inserted in the order of ``schedules``
      "best_schedule"     the schedule with the highest "v_start_mean", ties
                          broken by name ascending
      ==================  ===================================================

    A schedule whose ``v_start_overlaps_best`` is True has not been shown to
    differ from the best one at this number of seeds. Reporting it as better or
    worse anyway is the mistake this table exists to prevent.
    """
    # raise NotImplementedError

    # 1. 스케줄, 시드 순서, 환경을 준비함.
    if schedules is None:
        schedules = EPSILON_SCHEDULES
    seed_list = [int(seed) for seed in seeds]
    env = TabularEnv(mdp)
    start = mdp.start_state
    active = mdp.nonterminal_states
    tail = max(1, episodes // 5)

    # 2. 최적 가치, 최적 정책, 최적 Q를 한 번 계산함.
    v_star, pi_star, n_iterations = value_iteration(mdp, gamma)
    q_star = q_from_v(mdp, v_star, gamma)
    optimal_q = q_star[active].max(axis=1)

    # 3. 균등 랜덤 정책의 정확한 시작 가치를 구함.
    v_random = policy_value(mdp, uniform_random_policy(mdp), gamma)
    summary = {}

    for name, schedule in schedules.items():
        per_seed = {metric: [] for metric in METRIC_NAMES}

        for seed in seed_list:
            # 4. 스케줄과 시드 조합마다 새 RNG로 학습함.
            rng = np.random.default_rng(seed)
            q, returns = train_q_learning(
                env, episodes, alpha, gamma, schedule, rng, max_steps
            )

            # 5. 학습된 Q에서 상태별 greedy 행동을 고름.
            policy = q.argmax(axis=1)

            # 6. 행동 가능한 상태에서 선택한 행동의 Q가 최적값과 1e-8 이내인지 확인함.
            chosen_q = q_star[active, policy[active]]
            matches = chosen_q >= optimal_q - 1e-8

            # 7. 최적 행동을 고른 상태의 비율을 기록함.
            per_seed["match_rate"].append(float(np.mean(matches)))

            # 8. 최종 greedy 정책의 정확한 시작 상태 가치를 기록함.
            v = policy_value(mdp, policy, gamma)
            per_seed["v_start"].append(float(v[start]))

            # 9. 마지막 20% 에피소드의 보상 평균을 기록함.
            per_seed["train_return"].append(float(np.mean(returns[-tail:])))

        entry = {}
        for metric, values in per_seed.items():
            # 10. 반올림 전 값으로 평균과 표본 표준편차를 구함.
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")

            # 11. 각 시드 값, 평균, 표준편차를 각각 소수점 4자리로 반올림함.
            entry[f"{metric}_per_seed"] = [round(value, 4) for value in values]
            entry[f"{metric}_mean"] = round(mean, 4)
            entry[f"{metric}_std"] = round(std, 4)

        summary[name] = entry

    best_by_metric = {}
    for metric in METRIC_NAMES:
        # 12. 지표마다 반올림된 평균으로 1위를 고름. 동점이면 이름 오름차순으로 선택함.
        mean_key = f"{metric}_mean"
        std_key = f"{metric}_std"
        best_name = min(summary, key=lambda name: (-summary[name][mean_key], name))
        best_by_metric[metric] = best_name

        # 13. 구간 계산에서 NaN 표준편차를 0으로 보고 1위 구간의 하한을 구함.
        best = summary[best_name]
        best_std = best[std_key]
        best_lower = best[mean_key] - (0.0 if np.isnan(best_std) else best_std)

        for name, entry in summary.items():
            # 14. 각 구간의 상한이 1위 하한에 닿거나 넘으면 겹침으로 기록함.
            std = entry[std_key]
            upper = entry[mean_key] + (0.0 if np.isnan(std) else std)
            entry[f"{metric}_overlaps_best"] = bool(
                name == best_name or upper >= best_lower
            )

    # 15. v_start의 1위를 best_schedule에 담고 명세의 키로 결과를 반환함.
    return {
        "gamma": float(gamma),
        "episodes": int(episodes),
        "seeds": seed_list,
        "v_star_start": round(float(v_star[start]), 4),
        "vi_iterations": int(n_iterations),
        "optimal_action_start": ACTION_NAMES[int(pi_star[start])],
        "v_random_start": round(float(v_random[start]), 4),
        "schedules": summary,
        "best_schedule": best_by_metric["v_start"],
    }

# ============================ END TODO (Task 4) ==============================


def main() -> dict:
    """DO NOT MODIFY. Writes results.json with the course-wide schema."""
    set_seed()
    t0 = time.perf_counter()
    mdp = load_data(DATA_PATH)
    env = TabularEnv(mdp)

    v_far, pi_far, iters_far = value_iteration(mdp, GAMMA_FAR)
    experiment = run_experiment(mdp)
    v_star, pi_star, _ = value_iteration(mdp, GAMMA)

    metrics = {
        "n_states": int(mdp.n_states),
        "n_nonterminal_states": int(len(mdp.nonterminal_states)),
        "n_actions": int(mdp.n_actions),
        "start_state": int(mdp.start_state),
        "gamma": float(GAMMA),
        "gamma_far": float(GAMMA_FAR),
        "v_star_start": float(experiment["v_star_start"]),
        "vi_iterations": int(experiment["vi_iterations"]),
        "optimal_action_start": str(experiment["optimal_action_start"]),
        "v_star_start_far": float(round(v_far[mdp.start_state], 4)),
        "vi_iterations_far": int(iters_far),
        "optimal_action_start_far": str(ACTION_NAMES[int(pi_far[mdp.start_state])]),
        "v_random_start": float(experiment["v_random_start"]),
        "optimal_mc_return": float(round(mc_return(env, pi_star), 4)),
        "random_mc_return": float(round(mc_return(env, None), 4)),
        "episodes": int(EPISODES),
        "alpha": float(ALPHA),
        "max_steps": int(MAX_STEPS),
        "best_schedule": str(experiment["best_schedule"]),
    }
    for name, entry in experiment["schedules"].items():
        for metric in METRIC_NAMES:
            metrics[f"{name}_{metric}_mean"] = float(entry[f"{metric}_mean"])
            metrics[f"{name}_{metric}_std"] = float(entry[f"{metric}_std"])
            metrics[f"{name}_{metric}_overlaps_best"] = bool(
                entry[f"{metric}_overlaps_best"])

    results = {
        "lab": "lab12_1",
        "student_id": STUDENT_ID,
        "name": STUDENT_NAME,
        "seed": SEED,
        "metrics": metrics,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    out = Path(__file__).resolve().parent.parent / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
