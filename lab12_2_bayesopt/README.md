# Lab 12-2 — Bayesian Optimization for Hyperparameter Search

**Machine Learning Project (53744-01) · Week 13 · Due: Wednesday, 9 December 2026,**
**11:59 PM (KST), via e-Class**
**No late submission is accepted. A submission after the deadline scores 0 points.**

> **Before the lab session, read the concept note in this folder**: `lab12_2_concepts.pdf`.
> It covers everything this lab assumes. Everything else specific to this lab is in this README.
> Course-wide policy — grading and AI use — was given in the policy slides of the first class.

## 1. Goal

In Lab 4-2 you ran a 2 × 3 grid search. Six settings, six independent runs: what the first five
returned changed nothing about where the sixth looked. This lab replaces that with a search that
**keeps a model of the objective built from the trials so far** and uses it to choose the next one.

Four pieces: the acquisition function in closed form, the proposal rule built on it, the loop that
alternates fitting and proposing, and a comparison against random search and against Lab 4-2's grid
at the **same budget** over several seeds. Lab 8's rule applies unchanged — a difference smaller
than the seed spread is not a result.

The counterweight is part of the lab, not a footnote. Bayesian optimization pays off when each
evaluation is expensive and the budget is small. Task 4 runs the comparison at two budgets so you
can see whether the advantage survives a larger budget.

Objective: `data/response_surface.json` — a fixed 2-D response surface standing in for "train a
network with this learning rate and weight decay, report validation accuracy". It has one narrow
global optimum, one broad deceptive local optimum, and a small reproducible jitter. It costs
microseconds, which is exactly why the honest half of the lesson is visible here. **No download
needed.**

## 2. Environment

| Item | Value |
|------|-------|
| Python | 3.10.x |
| Install | `pip install -r requirements.txt` |
| Hardware | CPU only |
| Expected runtime | < 5 seconds |
| Expected effort | about 5 hours |
| Memory | < 1 GB |
| Seed | 42 (already set in the skeleton) |

Your code must run top to bottom with a single command on a clean machine that has only
`requirements.txt` installed.

**Install exactly what `requirements.txt` pins.** Two pins are there on purpose:

- `numpy<2` — with NumPy 2 on Apple silicon, the matrix products in the surrogate printed spurious
  floating-point warnings. The numbers were right, but the noise buries real errors.
- `scipy<1.15` — on a macOS 27 (Apple silicon) machine we tested, the SciPy 1.15 wheels for
  Python 3.10 failed to load.

If your environment already has newer versions, `pip install -r requirements.txt` will downgrade
them — let it.

You may use **numpy and scipy only**. `scikit-optimize`, `optuna`, `GPyOpt`, `BoTorch`, `hyperopt`
and `sklearn.gaussian_process` are not allowed: the point of the lab is that you implement the
search. A hidden test parses your file's imports and fails on any of them.

## 3. Tasks

Complete the four TODO blocks in `src/lab12_2.py` (full specs in docstrings):

| Task | Function | Points share |
|------|----------|--------------|
| 1 | `expected_improvement` — the acquisition function, closed form, `sigma == 0` handled | ~30% of correctness |
| 2 | `propose_next` — score the candidates, return the argmax index, fixed tie-break | ~15% |
| 3 | `bayes_opt_loop` — initial design, then fit, propose, evaluate, repeat; returns the whole trace | ~35% |
| 4 | `run_experiment` — BO against random search and the grid, same budget, several seeds | ~20% |

**Performance target.** This lab has a fixed baseline: random search with a budget of 20 evaluations
reaches a best score of **0.8793** on average over the five seeds (`small_random_mean`). Your Bayesian
optimisation loop has to beat that at the same budget, and the reference implementation reaches
**0.9610** (`small_bo_mean`). Both are absolute numbers, the same for everyone. They are not a ranking
against your classmates, and not something to chase by changing the fixed budgets or candidate grid.

The surrogate is **given to you**. `GPSurrogate` is a Gaussian-process posterior with two methods:
`.fit(X, y)` conditions on everything evaluated so far, and `.predict(X)` returns `(mu, sigma)` —
what it believes the objective is at each row, and how unsure it is there. You do not need to know
how it computes them; the optional Lab 14 material (available on request, not scheduled this
semester) opens that box. The rest of the helpers (`load_data`,
`make_objective`, `to_unit`, `candidate_grid`, `grid_shape`, `grid_search`, `random_search`,
`make_trace`, `make_rng`, `set_seed`, `main`) are given. Use them; do not reimplement them.

Then open `notebooks/lab12_2_bayesopt.ipynb` — a **working tool, not a deliverable**. It imports
your finished functions from `src/lab12_2.py`, so it only runs once your implementation is
correct. Launch Jupyter from inside `notebooks/`; the first cell uses relative paths like
`../src`. Complete the three plot cells and **export the figures into your report**:

| Report figure | Content |
|---------------|---------|
| Figure 1 | best-so-far against evaluation number for the three methods, mean over seeds with a ±1 std band |
| Figure 2 | the search path: contours of the objective, with BO's 20 points numbered and random search's 20 points beside them |
| Figure 3 | final best per seed at both budgets, one point per (method, seed) |

You do **not** submit the notebook — only the figures, inside `report.pdf`.

**Skeleton rules** — the automated tests depend on these:

- Write your code **only inside the TODO blocks**. You may add private helper functions.
- **Do not rename functions or change their arguments and return types.** The tests call them
  directly; a renamed function scores 0 on those tests.
- Keys, array shapes, method order and the tie-breaking rule are part of the spec. The tests
  compare them exactly, so the right numbers under a different key still fail.
- Do not modify anything marked `# DO NOT MODIFY` (`set_seed()`, `make_rng()`, `load_data()`,
  `make_objective()`, `to_unit()`, `candidate_grid()`, `grid_shape()`, `grid_search()`,
  `random_search()`, `make_trace()`, `GPSurrogate`, `main()`) or anything in `tests/`.
- **Do not hard-code answers.** Hidden tests run on a different response surface, so a coordinate
  copied from the shipped one will fail there. Hard-coding is treated as academic dishonesty.
- All logic goes in the `.py` file. It is the only code you submit and the only code graded.

## 4. Run & self-check

Fill in `STUDENT_ID` / `STUDENT_NAME` at the top of `src/lab12_2.py`, then:

```bash
pip install -r requirements.txt
python src/lab12_2.py            # writes results.json
python -m pytest tests/ -q     # 6 public tests (hidden tests run at grading)
```

## 5. What to submit

Submit **exactly one zip file**, named:

```
{student_id}_{name}_lab12_2.zip        e.g., 20261234_홍길동_lab12_2.zip
                                          20261234_HongGildong_lab12_2.zip
```

Your name in **Korean or roman letters**, written as one word — **no spaces, digits, or symbols**
(`Hong Gildong`, `Hong-Gildong`, `hong2` all fail the checker).

containing **exactly these four items at the top level** — nothing else:

```
20261234_HongGildong_lab12_2.zip
├── src/            # lab12_2.py (your completed .py files ONLY)
├── report.pdf      # analysis + Figures 1-3 (see §3) + AI-usage table
├── results.json    # written by `python src/lab12_2.py` — do not edit by hand
└── README.md       # the exact commands to reproduce your results
```

| # | Item | Where it comes from | What must be true |
|---|------|---------------------|-------------------|
| 1 | `src/` | your edited `src/lab12_2.py` | `.py` only. Function names, signatures, and return types unchanged. No notebooks, no data. |
| 2 | `results.json` | generated by `python src/lab12_2.py` | `student_id` matches the zip name, `seed` is 42, not hand-edited |
| 3 | `report.pdf` | fill in `report_template.md`, then export to PDF | ≤ 3 pages, text-based (searchable) — not a photo or scan. Figures 1–3 embedded, each referred to by number in your text. |
| 4 | `README.md` | you write it (a NEW file — not this instruction sheet) | the exact commands a grader runs to reproduce your numbers, plus anything they must know |

The **AI & external-code usage table is inside `report.pdf`** (last section of
`report_template.md`). Leaving it empty means "I used nothing", and you will be held to that.

**Do not include**: notebooks (`.ipynb`), the dataset, virtual environments, `__pycache__`,
`.DS_Store`, or any file over 10 MB. The notebook is a working tool, not a deliverable —
its figures belong in `report.pdf`, where they are graded.

Validate before submitting:

```bash
python check_submission.py 20261234_HongGildong_lab12_2.zip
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
