# Lab 11-2 — CI/CD Pipelines and Distributed Execution

**Machine Learning Project (53744-01) · Week 12 · Due: Wednesday, 2 December 2026,**
**11:59 PM (KST), via e-Class**
**No late submission is accepted. A submission after the deadline scores 0 points.**

> **Before the lab session, read the concept note in this folder**: `lab11_2_concepts.pdf`.
> It covers everything this lab assumes. Everything else specific to this lab is in this README.
> Course-wide policy — grading and AI use — was given in the policy slides of the first class.

## 1. Goal

You have just started as a research engineer. Your model runs on your laptop. Next week another
team has to run it, and the week after that a third team will change it. This lab builds the two
things that make that work without a phone call.

**Shipping across teams.** A pipeline that runs the same checks in the same order every time, on
a clean machine, and refuses to ship when a check fails. Plus an artifact that carries its own
proof: a content hash and a manifest listing what went in, so "it works on my machine" becomes a
line you can point at instead of an argument.

**Tying compute nodes together.** One machine is not enough, so the work is split across workers.
The splitting is the easy part. What is hard is making the result identical no matter how many
workers ran it, deciding what happens when one worker dies, and noticing when two workers did the
same work twice.

The job you will run: fingerprint **240 shards** of an evaluation set, about 4.07 million rows in
total, listed in `data/eval_shards.csv`. **No download needed.** The manifest is sorted by shard
size, largest first, which is what a real shard scheduler writes out, and that one detail is
responsible for most of what you will observe in Task 3 and Task 4.

This is a scale model. The "CI server" is the runner you write in Task 1, and the "cluster" is a
pool of processes on your own machine. The concepts transfer; §3.4 of the concept note lists
exactly what the model leaves out.

## 2. Environment

| Item | Value |
|------|-------|
| Python | 3.10.x |
| Install | `pip install -r requirements.txt` |
| Hardware | CPU only |
| Expected runtime | < 1 minute |
| Expected effort | about 5 hours |
| Memory | < 1 GB |
| Seed | 42 (already set in the skeleton) |

**Everything runs locally.** Nothing in this lab reaches the network, and nothing needs a
container runtime, a CI account, or a cloud login: no Docker, no GitHub Actions, no cluster. The
only third-party packages are the ones already pinned in `requirements.txt`; the pipeline and the
workers use the standard library only (`concurrent.futures`, `hashlib`, `json`, `time`).

Your code must run top to bottom with a single command on a clean machine that has only
`requirements.txt` installed. This lab is partly about why.

## 3. Tasks

Complete the four TODO blocks in `src/lab11_2.py` (full specs in docstrings):

| Task | Function | Points share |
|------|----------|--------------|
| 1 | `run_stage` + `run_pipeline` — ordered stages, each pass or fail with a message and a duration; the pipeline stops at the first failure | ~25% of correctness |
| 2 | `build_artifact` + `verify_artifact` — a payload with a content hash and a manifest pinning inputs and environment, and the check that reads it back | ~25% |
| 3 | `map_partitions` — split the work across worker processes and reduce **in partition-index order**, so 1, 2 and 4 workers give the same answer | ~30% |
| 4 | `run_experiment` — the same job at several worker counts: identical results, wall-clock speedup, and a seeded retry check | ~20% |

Then open `notebooks/lab11_2_visualization.ipynb` — a **working tool, not a deliverable**. It
imports your finished functions from `src/lab11_2.py`, so it only runs once your implementation
is correct. Launch Jupyter from inside `notebooks/`; the first cell uses relative paths like
`../src`. Complete the three plot cells and **export all three figures into your report**:

| Report figure | Content | Where it comes from |
|---------------|---------|---------------------|
| Figure 1 | work per shard, with the partition boundaries for 4 workers marked | notebook |
| Figure 2 | measured speedup against the ideal line and against the ceiling set by the biggest partition | notebook |
| Figure 3 | the two pipelines stage by stage, showing where the second one stopped and which stages never ran | notebook |

You do **not** submit the notebook — only the figures, inside `report.pdf`.

**Skeleton rules** — the automated tests depend on these:

- Write your code **only inside the TODO blocks**. You may add private helper functions.
- **Do not rename functions or change their arguments and return types.** The tests call them
  directly; a renamed function scores 0 on those tests.
- **Any function a worker runs must be defined at module level.** Workers are started with
  `spawn`, so they import your module by name to find the function; a closure or a lambda cannot
  be sent that way and raises a pickling error.
- Do not modify anything marked `# DO NOT MODIFY` (`set_seed()`, `load_data()`, `canonical_json()`,
  `sha256_hex()`, `digest_of()`, `current_env()`, `shard_fingerprint()`, `process_partition()`,
  `manifest_path()`, `Stage`, `PartitionError`, the six stage functions, `main()`) or anything
  in `tests/`.
- **Do not hard-code answers.** Hidden tests run on different shards and different workloads, so a
  hash or a count copied from the shipped dataset will fail there. Hard-coding is treated as
  academic dishonesty.
- All logic goes in the `.py` file. It is the only code you submit and the only code graded.

## 4. Run & self-check

Fill in `STUDENT_ID` / `STUDENT_NAME` at the top of `src/lab11_2.py`, then:

```bash
pip install -r requirements.txt
python src/lab11_2.py            # writes artifacts/eval_run.json, its manifest, and results.json
python -m pytest tests/ -q     # 6 public tests (hidden tests run at grading)
```

`python src/lab11_2.py` prints both pipelines stage by stage. The first one ships. The second one is
the same five stages on another team's machine, where one pin has drifted; it stops at
`verify_artifact`, and the two stages after it never run.

Two things worth doing by hand while you work:

```bash
python -c "import json,sys; print(open('artifacts/eval_run.manifest.json').read())"
python -c "import sys; sys.path.insert(0,'src'); import lab11_2; print(lab11_2.map_partitions(lab11_2.process_partition, lab11_2.load_data(lab11_2.DATA_PATH)[:8], 1) == lab11_2.map_partitions(lab11_2.process_partition, lab11_2.load_data(lab11_2.DATA_PATH)[:8], 4))"
```

The second one is the question the whole of Task 3 answers. If it ever prints `False`, stop and
fix that before you measure anything.

## 5. What to submit

Submit **exactly one zip file**, named:

```
{student_id}_{name}_lab11_2.zip        e.g., 20261234_홍길동_lab11_2.zip
                                          20261234_HongGildong_lab11_2.zip
```

Your name in **Korean or roman letters**, written as one word — **no spaces, digits, or symbols**
(`Hong Gildong`, `Hong-Gildong`, `hong2` all fail the checker).

containing **exactly these four items at the top level** — nothing else:

```
20261234_HongGildong_lab11_2.zip
├── src/            # lab11_2.py (your completed .py file ONLY)
├── report.pdf      # analysis + Figures 1-3 (see §3) + AI-usage table
├── results.json    # written by `python src/lab11_2.py` — do not edit by hand
└── README.md       # the exact commands to reproduce your results
```

| # | Item | Where it comes from | What must be true |
|---|------|---------------------|-------------------|
| 1 | `src/` | your edited `src/lab11_2.py` | `.py` only. Function names, signatures, and return types unchanged. No notebooks, no data, **no artifact files**. |
| 2 | `results.json` | generated by `python src/lab11_2.py` | `student_id` matches the zip name, `seed` is 42, not hand-edited |
| 3 | `report.pdf` | fill in `report_template.md`, then export to PDF | ≤ 3 pages, text-based (searchable) — not a photo or scan. Figures 1–3 embedded, each referred to by number in your text. |
| 4 | `README.md` | you write it (a NEW file — not this instruction sheet) | the exact commands a grader runs to reproduce your numbers, plus anything they must know |

**The artifacts are not submitted.** `artifacts/eval_run.json` and its manifest are regenerated in
a few seconds by `python src/lab11_2.py`, and their hashes are already in `results.json`. Leave the
`artifacts/` folder out of the zip entirely.

The **AI & external-code usage table is inside `report.pdf`** (last section of
`report_template.md`). Leaving it empty means "I used nothing", and you will be held to that.

**Do not include**: notebooks (`.ipynb`), the dataset, the `artifacts/` folder, virtual
environments, `__pycache__`, `.DS_Store`, or any file over 10 MB. The notebook is a working tool,
not a deliverable — its figures belong in `report.pdf`, where they are graded.

Validate before submitting:

```bash
python check_submission.py 20261234_HongGildong_lab11_2.zip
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
