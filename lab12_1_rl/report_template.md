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

# Lab 12-1 Report — {Student ID} {Name}

## 1. What I did

(2–3 sentences. Only what is not obvious from the skeleton.)

## 2. Results

**Table 1. The exact answer, and the same environment at two discounts.** (One sentence: what
changes between the two rows, and what does not.)

| Discount gamma | V*(start) | Optimal action at the start | Value-iteration sweeps |
|---|---|---|---|
| 0.90 |  |  |  |
| 0.99 |  |  |  |

**Table 2. Three exploration schedules, five seeds each.** (One sentence: which column you read
first, and why the std column is there at all.)

| Schedule | Match rate (mean ± std) | Learned V(start) (mean ± std) | Training return (mean ± std) | Overlaps the best on V(start)? |
|---|---|---|---|---|
| constant_0.30 |  |  |  |  |
| constant_0.05 |  |  |  |  |
| decay_1.00_to_0.05 |  |  |  |  |
| *reference: V\*(start)* |  |  | — | — |
| *baseline: uniform random* |  |  | — | — |

## 3. Figures

(Export from `notebooks/lab12_1_rl.ipynb` and paste the images here. Axis labels must be legible.)

{image}

**Figure 1. The optimal value function and policy at gamma = 0.90 and gamma = 0.99.** (One or two
sentences: which cells change their arrow, and what the discount is buying or refusing to buy.)

{image}

**Figure 2. Episode return while learning, one line per exploration schedule.** (One or two
sentences: which curve rises first, which one settles lower, and why that is not a contradiction.)

{image}

**Figure 3. Learned policy value per schedule, mean ±1 std over five seeds.** (One or two
sentences: which intervals overlap, and what that stops you from claiming.)

## 4. Interpretation

(Refer to the tables and figures by number. Why does the optimal first action change between
gamma = 0.90 and gamma = 0.99 when nothing about the environment changed? Which states does the
learned greedy policy get wrong, and what do those states have in common? A constant epsilon = 0.30
keeps paying for exploration forever: where does that show up, and where does it *not*? Which schedule
has the largest spread across seeds, and what does that spread by itself already tell you?
Which of the three metrics in Table 2 separates the schedules by more than the seed spread, and
which does not?)

## 5. Limitations

(One concrete thing that would change your conclusions — for example, five seeds against a
16-state environment, a fixed learning rate, or an episode budget chosen before you saw the curves.)

## AI & external-code usage

(Required. Leave the table empty only if you used nothing — see README §6.)

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
|  |  |  |
