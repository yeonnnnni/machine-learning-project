# Lab 12-1 — Reinforcement Learning: Value Iteration and Q-Learning

**Machine Learning Project (53744-01) · Week 13 · Due: Wednesday, 9 December 2026,**
**11:59 PM (KST), via e-Class**
**No late submission is accepted. A submission after the deadline scores 0 points.**

> **Before the lab session, read the concept note in this folder**: `lab12_1_concepts.pdf`.
> It covers everything this lab assumes. Everything else specific to this lab is in this README.
> Course-wide policy — grading and AI use — was given in the policy slides of the first class.

## 1. Goal

Every lab so far started from a table somebody had already labelled. This one has **no dataset**.
The agent produces its own data by acting, and that breaks two habits you have relied on all
semester. The data distribution moves as the policy changes, so the training set at episode 500 is
not the one at episode 5 and there is no held-out split to protect. And the feedback is delayed:
nothing says which action was wrong, only that things went well or badly several steps later.

The environment is deliberately small enough that the **optimal policy can be computed exactly** by
dynamic programming. That is the whole design: the learned policy has a ground truth to be measured
against, which is impossible in real reinforcement learning and is exactly why this is a teaching
environment. Four pieces: value iteration for the exact answer, the two rules that make up
Q-learning, the training loop, and an experiment that compares what was learned against the exact
optimum, against chance, and across exploration schedules.

Environment: `data/warehouse_mdp.npz` — a 4 × 5 grid, 16 states, 4 actions, shipped as a transition
table and a reward table. A transport robot starts at the dock and has to reach the packing
station. The lower aisle is short but runs along the forklift lane; the upper aisle is long and
safe. Movement slips sideways 10% of the time. **No download needed, and no `gym`.**

## 2. Environment

| Item | Value |
|------|-------|
| Python | 3.10.x |
| Install | `pip install -r requirements.txt` |
| Hardware | CPU only |
| Expected runtime | < 1 minute |
| Expected effort | 4.5–5 hours |
| Memory | < 1 GB |
| Seed | 42 (already set in the skeleton) |

`src/lab12_1.py` uses **numpy only**. `matplotlib` and `jupyter` are there for the notebook.

Your code must run top to bottom with a single command on a clean machine that has only
`requirements.txt` installed.

## 3. Tasks

Complete the four TODO blocks in `src/lab12_1.py` (full specs in docstrings):

| Task | Function | Points share |
|------|----------|--------------|
| 1 | `value_iteration` — synchronous Bellman optimality backups, and the greedy policy | ~25% of correctness |
| 2 | `epsilon_greedy` + `q_learning_update` — how to act, and how to learn from one transition | ~25% |
| 3 | `train_q_learning` — the loop that collects its own data, and its return history | ~25% |
| 4 | `run_experiment` — learned against exact and against chance, over schedules and seeds | ~25% |

**Performance target.** This lab has a fixed baseline: the uniformly random policy is worth
**−3.0659** from the start state. The policy your decaying-ε Q-learning learns has to beat that,
and the reference implementation's learned policies are worth **3.9095** on average over the five
seeds (`decay_1.00_to_0.05_v_start_mean`). Both are absolute numbers, the same for everyone. They are
not a ranking against your classmates, and not something to chase by changing the fixed episodes,
step size or schedules.

The helpers around them (`load_data`, `MDP`, `TabularEnv`, `q_from_v`, `policy_value`,
`uniform_random_policy`, `mc_return`, `constant_epsilon`, `linear_decay_epsilon`, `set_seed`,
`main`) are given. Use them; do not reimplement them.

Three details of the spec decide whether your numbers are reproducible, and the hidden tests check
all three:

- **The value-iteration sweep is synchronous.** Every state is backed up from the *previous*
  sweep's values, never from the ones being written in this one.
- **Ties go to the smallest action index.** `np.argmax` already does this. Breaking ties at random
  makes a run unrepeatable.
- **A terminal transition does not bootstrap.** When `done` is True the target is the reward, full
  stop.

Then open `notebooks/lab12_1_rl.ipynb` — a **working tool, not a deliverable**. It imports your
finished functions from `src/lab12_1.py`, so it only runs once your implementation is correct.
Launch Jupyter from inside `notebooks/`; the first cell uses relative paths like `../src`.
Complete the three plot cells and **export the figures into your report**:

| Report figure | Content |
|---------------|---------|
| Figure 1 | the grid with V\* printed in each cell and the optimal action as an arrow, at γ = 0.90 and at γ = 0.99 |
| Figure 2 | learning curves: episode return against episode, one line per exploration schedule, smoothed |
| Figure 3 | per-schedule mean ± 1 std over seeds for the learned policy's value, against V\* and against chance |

You do **not** submit the notebook — only the figures, inside `report.pdf`.

**Skeleton rules** — the automated tests depend on these:

- Write your code **only inside the TODO blocks**. You may add private helper functions.
- **Do not rename functions or change their arguments and return types.** The tests call them
  directly; a renamed function scores 0 on those tests.
- Keys, array shapes, rounding and sort order are part of the spec. The tests compare them
  exactly, so a dict with the right numbers under different key names still fails.
- Do not modify anything marked `# DO NOT MODIFY` (`set_seed()`, `MDP`, `load_data()`,
  `TabularEnv`, `q_from_v()`, `policy_value()`, `uniform_random_policy()`, `mc_return()`,
  `constant_epsilon()`, `linear_decay_epsilon()`, `main()`) or anything in `tests/`.
- **Do not hard-code answers.** Hidden tests run on different environments, so a value copied from
  the shipped one will fail there. Hard-coding is treated as academic dishonesty.
- **Randomness comes from the `rng` you are handed.** Do not call `np.random.random()` and do not
  build a generator inside a training function; the same `rng` must give the same run twice.
- All logic goes in the `.py` file. It is the only code you submit and the only code graded.

## 4. Run & self-check

Fill in `STUDENT_ID` / `STUDENT_NAME` at the top of `src/lab12_1.py`, then:

```bash
pip install -r requirements.txt
python src/lab12_1.py            # writes results.json
python -m pytest tests/ -q     # 6 public tests (hidden tests run at grading)
```

## 5. What to submit

Submit **exactly one zip file**, named:

```
{student_id}_{name}_lab12_1.zip        e.g., 20261234_홍길동_lab12_1.zip
                                          20261234_HongGildong_lab12_1.zip
```

Your name in **Korean or roman letters**, written as one word — **no spaces, digits, or symbols**
(`Hong Gildong`, `Hong-Gildong`, `hong2` all fail the checker).

containing **exactly these four items at the top level** — nothing else:

```
20261234_HongGildong_lab12_1.zip
├── src/            # lab12_1.py (your completed .py files ONLY)
├── report.pdf      # analysis + Figures 1-3 (see §3) + AI-usage table
├── results.json    # written by `python src/lab12_1.py` — do not edit by hand
└── README.md       # the exact commands to reproduce your results
```

| # | Item | Where it comes from | What must be true |
|---|------|---------------------|-------------------|
| 1 | `src/` | your edited `src/lab12_1.py` | `.py` only. Function names, signatures, and return types unchanged. No notebooks, no data. |
| 2 | `results.json` | generated by `python src/lab12_1.py` | `student_id` matches the zip name, `seed` is 42, not hand-edited |
| 3 | `report.pdf` | fill in `report_template.md`, then export to PDF | ≤ 3 pages, text-based (searchable) — not a photo or scan. Figures 1–3 embedded, each referred to by number in your text. |
| 4 | `README.md` | you write it (a NEW file — not this instruction sheet) | the exact commands a grader runs to reproduce your numbers, plus anything they must know |

The **AI & external-code usage table is inside `report.pdf`** (last section of
`report_template.md`). Leaving it empty means "I used nothing", and you will be held to that.

**Do not include**: notebooks (`.ipynb`), the environment file, virtual environments,
`__pycache__`, `.DS_Store`, or any file over 10 MB. The notebook is a working tool, not a
deliverable — its figures belong in `report.pdf`, where they are graded.

Validate before submitting:

```bash
python check_submission.py 20261234_HongGildong_lab12_1.zip
```

The checker enforces the zip name, the four items, the `results.json` schema, seed, and lab
number, and the 10 MB limit. It does **not** open `report.pdf`; that part is graded by a person.

## 6. The report (`report.pdf`)

Not a diary, an analysis. **0.5–1 page of text plus Figures 1–3, ≤ 3 pages total.** Write it from
`report_template.md`, then export to PDF (VS Code/Typora export, `pandoc report.md -o report.pdf`,
or Word/HWP export — the tool does not matter). The PDF must be **text-based (searchable)**, not a
photo or a scan of handwriting.

Required sections, in this order:

1. **What you did** — 2–3 sentences, only where you deviated from or extended the skeleton.
2. **Results** — the key numbers from `results.json`, in a small table.
3. **Figures** — Figures 1–3 from §3, embedded.
4. **Interpretation** — *why* the numbers and figures look the way they do.
5. **Limitations** — one thing that would change your conclusion.
6. **AI & external-code usage table** — every AI tool and external source you used, in the
   table at the end of `report_template.md`. An empty table means "I used nothing".

## 7. Questions

e-Class Q&A board (preferred, since answers benefit everyone — do not post solution code).
