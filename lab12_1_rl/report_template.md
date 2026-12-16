# Lab 12-1 Report — 20231879 LeeJeongyeon

## 1. What I did

I applied a 75-episode moving average to the five-seed mean of the undiscounted episode returns in Figure 2. For the state-level comparison, I checked each final greedy policy against the optimal action values using the same `1e-8` tolerance as `match_rate`.

## 2. Results

**Table 1. The exact answer, and the same environment at two discounts.** Both rows use the same warehouse MDP and report the value, action, and sweep count from `value_iteration` at their respective discounts.


| Discount gamma | V*(start) | Optimal action at the start | Value-iteration sweeps |
|---|---|---|---|
| 0.90 | 4.1287 | `right` | 30 |
| 0.99 | 9.0071 | `up` | 35 |

**Table 2. Three exploration schedules, five seeds each.** Learned V(start) is the primary comparison of final greedy policies, and the sample standard deviation shows how much each metric varied across seeds.


| Schedule | Match rate (mean ± std) | Learned V(start) (mean ± std) | Training return (mean ± std) | Overlaps the best on V(start)? |
|---|---|---|---|---|
| constant_0.30 | 0.8333 ± 0.0589 | 3.7249 ± 0.0992 | 8.1400 ± 0.5134 | Yes |
| constant_0.05 | 0.4500 ± 0.3755 | 2.3182 ± 2.1211 | 5.0800 ± 5.0216 | Yes |
| decay_1.00_to_0.05 | 0.9333 ± 0.0373 | 3.9095 ± 0.1225 | 9.5867 ± 0.1346 | Yes (best mean) |
| *reference: V\*(start)* | 1.0000 | 4.1287 | — | — |
| *baseline: uniform random* | — | −3.0659 | — | — |

## 3. Figures

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig1.png" width="80%" alt="Figure 1. Optimal value and policy at two discounts.">
</p>

**Figure 1. The optimal value function and policy at gamma = 0.90 and gamma = 0.99.** As γ increases, the arrow at the start cell (2, 0) changes from `right` to `up`, and the arrow at (2, 1) changes from `right` to `left`. The larger discount factor gives more weight to the delayed goal reward along the upper aisle.

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig2.png" width="50%" alt="Figure 2. Smoothed episode returns by exploration schedule.">
</p>

**Figure 2. Episode return while learning, one line per exploration schedule.** `constant_0.30` rises first, while `constant_0.05` finishes lowest, at about 5. The decaying schedule begins with ε = 1.00 and finishes highest after ε falls to 0.05 and action selection becomes mostly greedy.

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig3.png" width="80%" alt="Figure 3. Learned policy value and sample standard deviation by schedule.">
</p>

**Figure 3. Learned policy value per schedule, mean ±1 std over five seeds.** All three means exceed the uniform-random baseline. Both constant schedules overlap the decay schedule's interval, so the measured spread leaves the ranking on V(start) unresolved.

## 4. Interpretation

Table 1 and Figure 1 show that γ = 0.90 favors the shorter lower aisle, which passes alongside the forklift lane. At γ = 0.99, the delayed +10 goal reward retains more value, so the longer upper aisle that avoids the forklift lane becomes optimal in the same MDP.

At γ = 0.90, the decay schedule's only suboptimal state was the start cell (2, 0), where four of five seeds chose `up`. For `constant_0.30`, the suboptimal actions occurred at (2, 0), (2, 1), and (2, 3), all along the lower aisle. `constant_0.05` had the largest standard deviation on all three metrics in Table 2. Two of its seeds matched the optimal policy at only one of the 12 nonterminal states and had V(start) = 0.

The fixed ε = 0.30 continues to affect the actions taken throughout Figure 2. Its `train_return`, which includes exploration over the last 600 episodes, averages 8.1400 versus 9.5867 for the decay schedule. The `v_start` metric evaluates the final greedy policy with `policy_value`, so those exploratory actions are excluded from its evaluation.

Under the mean ± 1 std rule in Table 2, the decay schedule separates from both constant schedules on `match_rate` and from `constant_0.30` on `train_return`. Its `train_return` interval overlaps `constant_0.05`, and its `v_start` interval overlaps both constant schedules, as shown in Figure 3.

## 5. Limitations

The schedule comparison uses only five seeds. The two zero-value runs for `constant_0.05` contribute to its wide V(start) interval, so repeating the comparison with more seeds could change the estimated spread and the overlap decisions.

## AI & external-code usage

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
| ChatGPT | Explanation of NumPy, and Matplotlib syntax needed for the TODOs and plots; debugging syntax errors; interpretation of the report requirements; English rewriting of report sentences that I first wrote in Korean; and help drafting the submission README. | I read each TODO and developed the implementation logic myself, then implemented the code using the syntax explanations. I reviewed and modified the code after debugging, checked the generated outputs and plots, wrote the report content in Korean before asking ChatGPT to refine it in English, and reviewed the final README before submission. |
