> Fill in this template, then export to **report.pdf** for submission
> (e.g., VS Code/Typora export, or `pandoc report.md -o report.pdf`).
>
> **Budget**: 0.5–1 page of text **plus** Figures 1–3, ≤ 3 pages total. Text-based PDF, not a scan.
>
> **Caption format is the same as the concept note**: number, a short title, then one or two
> sentences of explanation. Table captions go **above** the table, figure captions **below** the
> figure. Every figure and table must be referred to by number somewhere in your text — an
> unreferenced figure earns nothing.
>
> Delete these instruction lines before exporting.

# Lab 11-2 Report — {Student ID} {Name}

## 1. What I did

(2–3 sentences. Only what is not obvious from the skeleton.)

## 2. Results

**Table 1. What the pipeline produced and what the extra workers bought.** (One sentence: the
`digests_match` row decides whether the timing rows are worth reading at all, so say what it tells
you before the rest.)

| Quantity | Value | Key in `results.json` |
|----------|-------|-----------------------|
| shards, rows |  | `n_shards`, `total_rows` |
| release pipeline: stages run, all passed |  | `release_stages_run`, `release_ok` |
| downstream pipeline: stage it stopped at, stages skipped |  | `downstream_failed_stage`, `downstream_stages_skipped` |
| payload hash |  | `payload_sha256` |
| tampered copy detected, environment drift reported |  | `tamper_detected`, `env_drift_problems` |
| same answer at 1, 2 and 4 workers |  | `digests_match`, `combined_digest` |
| retry check |  | `idempotent`, `probe_shard_ids` |
| wall clock at 1, 2, 4 workers (s) |  | `seconds_1`, `seconds_2`, `seconds_4` |
| speedup and efficiency at 4 workers |  | `speedup_4`, `efficiency_4` |

## 3. Figures

(All three come from `notebooks/lab11_2_visualization.ipynb`. Axis labels and tick labels must be
legible at the size you paste them in.)

{image}

**Figure 1. Work per shard and the partition boundaries.** (One or two sentences: which partition
holds the most work at 4 workers, and what that predicts about which one finishes last.)

{image}

**Figure 2. Measured speedup against the ideal line.** (One or two sentences: where the measured
curve leaves the ideal line, and how close it sits to the ceiling implied by the biggest
partition.)

{image}

**Figure 3. The two pipelines, stage by stage.** (One or two sentences: which stage stopped the
second pipeline, and what the stages after it would have cost had they run.)

## 4. Interpretation

(Refer to the figures and the table by number. Why does the answer stay identical at 1, 2 and 4
workers while the wall clock does not? Where does the speedup curve in Figure 2 leave the ideal
line, and which property of the shard manifest in Figure 1 puts it there? Give partition 0's share
of the work at 4 workers and the ceiling it implies, from your own run. Using the stage times your
release pipeline recorded, how much work did the second pipeline avoid by verifying first? What exactly does the
manifest let the other team check that a bare output file would not?)

## 5. Limitations

(One concrete thing that would change your conclusions — for example, that these timings come from
one laptop with other programs running, that the workload is a stand-in with no I/O in it, or that
the environment check compares three pins and nothing else.)

## AI & external-code usage

(Required. Leave the table empty only if you used nothing — see README §6.)

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
|  |  |  |
