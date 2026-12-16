# Lab 12-2 Report — 20231879 LeeJeongyeon

## 1. What I did

I tracked evaluated candidates with a Boolean `visited` mask indexed by the original candidate pool. This preserved the order of the remaining candidates for the EI tie-break. For the analysis of Figure 2, I compared the two Expected Improvement terms at evaluation 10 using the GP fitted to the first nine observations.

## 2. Results

**Table 1. Three searches, the same budget of 20 evaluations, five seeds each.** The BO–random gap of 0.0817 exceeds 0.0352, the larger of the two values in the Std over seeds column.


| Method | Mean best accuracy | Std over seeds | Difference from BO | Median evaluations to reach 0.94 |
|--------|--------------------|----------------|--------------------|----------------------------------|
| Bayesian optimization | 0.9610 | 0.0000 | 0.0000 | 19 |
| Random search | 0.8793 | 0.0352 | -0.0817 | 21 (not reached) |
| Grid search (Lab 4-2's, scaled) | 0.8595 | 0.0000 | -0.1015 | 21 (not reached) |


**Table 2. The same three searches at a budget of 160.** Random search narrowed the mean gap at 160 evaluations, leaving the smaller budget as the setting where BO's lead exceeded the across-seed spread.


| Method | Mean best accuracy | Std over seeds | Difference from BO | `beats_spread` |
|--------|--------------------|----------------|--------------------|----------------|
| Bayesian optimization | 0.9610 | 0.0000 | 0.0000 | — |
| Random search | 0.9479 | 0.0182 | -0.0131 | False |
| Grid search | 0.9376 | 0.0000 | -0.0234 | — |


## 3. Figures

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig1.png" width="60%" alt="Figure 1. Best-so-far validation accuracy over five seeds.">
</p>

**Figure 1. Best-so-far against evaluation number, three methods, five seeds.** The BO mean pulls ahead of the random-search mean at evaluation 6 and first rises above its mean ±1 sample standard deviation band at evaluation 7. It is inside the band at evaluations 1–6 and again at 16, then stays above it from 17 through 20.

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig2.png" width="70%" alt="Figure 2. Bayesian optimization and random search evaluation locations.">
</p>

**Figure 2. Where each method spent its 20 evaluations.** Squares 1–5 mark the BO initial design. Evaluations 10–13 explored regions away from earlier points, and evaluation 20 reached the candidate-pool best marked by the star.

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig3.png" width="60%" alt="Figure 3. Final best validation accuracy per seed at budgets 20 and 160.">
</p>

**Figure 3. Final best per seed, at both budgets.** At 20 evaluations, every BO run finishes above every random-search run. At 160 evaluations, three of the five random-search runs reach the same candidate-pool best as BO.


## 4. Interpretation

At 20 evaluations, the fixed 4 × 5 interior lattice misses the candidate-pool best at (−2, −3), and its best point is on the broader peak at 0.8595 (Table 1). Translating the same lattice by (+0.4, −1/3) along the log10 axes would include the candidate-pool best and yield 0.9610 at the same budget.

In Figure 2, BO chose (0, −1) at evaluation 10. The GP's predicted mean was 0.7045, below the current `best_y` of 0.8655. With `xi = 0.01`, the exploitation term was −0.0150 and ranked last among the remaining candidates, while the uncertainty term of +0.0201 made the full EI positive at 0.0051 and ranked the point first overall.

BO reached the candidate-pool best by evaluation 20 (Figure 1) and had the same final accuracy at both budgets (Figure 3). From Table 1 to Table 2, increasing the budget raised mean best accuracy by 0.0000 for BO, 0.0686 for random search, and 0.0781 for grid search. At 160 evaluations, BO's mean best validation accuracy exceeded random search's by 0.0131, below the larger across-seed sample standard deviation of 0.0182 (`beats_spread = False`).

## 5. Limitations

The response surface returns the same validation accuracy for a given setting, including its deterministic jitter. If repeated training runs at the same setting produced different validation accuracies, the added evaluation noise could change `best_y`, subsequent EI proposals, and the measured BO–random gap.

## AI & external-code usage

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
| ChatGPT | Explanation of NumPy, and Matplotlib syntax needed for the TODOs and plots; debugging syntax errors; interpretation of the report requirements; English rewriting of report sentences that I first wrote in Korean; and help drafting the submission README. | I read each TODO and developed the implementation logic myself, then implemented the code using the syntax explanations. I reviewed and modified the code after debugging, checked the generated outputs and plots, wrote the report content in Korean before asking ChatGPT to refine it in English, and reviewed the final README before submission. |
