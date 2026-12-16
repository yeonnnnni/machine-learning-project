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

# Lab 12-2 Report — {Student ID} {Name}

## 1. What I did

(2–3 sentences. Only what is not obvious from the skeleton.)

## 2. Results

**Table 1. Three searches, the same budget of 20 evaluations, five seeds each.** (One sentence:
which column decides whether the difference between the first two rows is a finding.)

| Method | Mean best accuracy | Std over seeds | Difference from BO | Median evaluations to reach 0.94 |
|--------|--------------------|----------------|--------------------|----------------------------------|
| Bayesian optimization |  |  | 0.0000 |  |
| Random search |  |  |  |  |
| Grid search (Lab 4-2's, scaled) |  |  |  |  |

**Table 2. The same three searches at a budget of 160.** (One sentence: what changed between
Table 1 and Table 2, and what that says about when this method is worth its complexity.)

| Method | Mean best accuracy | Std over seeds | Difference from BO | `beats_spread` |
|--------|--------------------|----------------|--------------------|----------------|
| Bayesian optimization |  |  | 0.0000 | — |
| Random search |  |  |  |  |
| Grid search |  |  |  |  |

## 3. Figures

(Export from `notebooks/lab12_2_bayesopt.ipynb` and paste the images here. Axis labels must be
legible.)

{image}

**Figure 1. Best-so-far against evaluation number, three methods, five seeds.** (One or two
sentences: at roughly which evaluation do the curves separate, and does the band around
random search overlap the BO curve, and where?)

{image}

**Figure 2. Where each method spent its 20 evaluations.** (One or two sentences: which points are
the initial design, and which ones show the search going somewhere it had no information about
rather than polishing what it already had?)

{image}

**Figure 3. Final best per seed, at both budgets.** (One or two sentences: do the two clouds of
points separate at both budgets?)

## 4. Interpretation

(Refer to the tables and figures by number. Why does the grid, which spends the same budget, land
where it does, and would a different placement of the same lattice have changed its number? Point
at one evaluation in Figure 2 that only the uncertainty term can explain, and say how you know.
Compare how much each method gains from 20 to 160 evaluations in your Tables 1 and 2: what does
that say about which regime each method belongs to? Finally, using your Table 2 `beats_spread`,
write the sentence you would put in a paper about the difference at that budget.)

## 5. Limitations

(One concrete thing that would change your conclusions — for example, the surrogate's length scale
is fixed rather than fitted, or the objective is a pure function while a real training run returns
a different number every time, or the global optimum happens to sit off the coarse lattice.)

## AI & external-code usage

(Required. Leave the table empty only if you used nothing — see README §6.)

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
|  |  |  |
