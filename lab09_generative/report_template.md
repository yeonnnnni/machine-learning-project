# Lab 9 Report — 20231879 LeeJeongyeon

## 1. What I did

I completed the four TODO blocks without changing the supplied networks, function interfaces, or fixed experiment settings. I added shape assertions in `make_schedule` to check that `beta`, `alpha`, and `alphabar` each have shape `(T,)`.

## 2. Results

**Table 1. Both generative models under identical data, seed, and evaluation.** The GAN has a higher high-quality fraction, while the DDPM covers two more modes.

| Metric | GAN | DDPM |
|--------|-----|------|
| Mode coverage (of 8) | 6 | 8 |
| High-quality fraction | 0.9520 | 0.8540 |
| Sampling wall-clock for 2,000 samples (s) | 0.0014 | 0.0463 |
| Final training loss(es) | D: 1.3055 / G: 1.1270 | 0.2479 |

## 3. Figures

<p align="center">
  <img src="figures/figure1_samples.png" width="80%" alt="Figure 1. Real data vs GAN samples vs DDPM samples.">
</p>

**Figure 1. Real data vs GAN samples vs DDPM samples.** The GAN forms tight concentrations around six centers and underrepresents modes 1 and 5. The DDPM produces concentrations around all eight centers, with visibly wider spreads around the centers.

<p align="center">
  <img src="figures/figure2_losses.png" width="80%" alt="Figure 2. Training loss curves.">
</p>

**Figure 2. Training loss curves.** Both GAN losses fluctuate, while the DDPM denoising MSE is generally lower in later updates but also fluctuates. These curves show the training objectives rather than which modes meet the coverage threshold.

<p align="center">
  <img src="figures/figure3_mode_shares.png" width="80%" alt="Figure 3. Per-mode sample share.">
</p>

**Figure 3. Per-mode sample share.** GAN modes 1 and 5 have shares of 0.75% and 0.60%, below the 3% coverage threshold. The other six GAN modes and all eight DDPM modes exceed the threshold, with DDPM shares ranging from 9.7% to 15.4%.


## 4. Interpretation

Table 1 and Figures 1 and 3 show that higher sample quality can coexist with lower coverage. The GAN's high-quality fraction is 9.8 percentage points higher, but two modes fall below `MODE_SHARE_MIN`. In `mode_stats`, quality measures whether a sample lies within `HQ_RADIUS = 0.25` of its nearest center, whereas coverage counts modes receiving at least 3% of all generated samples. A model can therefore achieve a high-quality fraction while concentrating its samples on only part of the distribution.

The GAN learns from discriminator feedback, whereas `ddpm_train_loss` minimizes MSE between the predicted noise and the noise mixed into training samples. Neither loss directly reports per-mode sample shares, so the final losses and Figure 2 alone do not establish mode coverage. The GAN BCE and DDPM MSE also measure different objectives and cannot be compared directly as sample-quality scores.

For the 2,000-sample batch, GAN sampling calls `G(z)` once, while `ddpm_sample` calls the denoiser 100 times through its loop from `t = 99` to `t = 0`. The measured sampling times in Table 1 are 0.0014 s and 0.0463 s, respectively. The DDPM therefore covers more modes in this run but requires iterative sampling.

Doubling `MODE_SHARE_MIN` from 0.03 to 0.06 would leave coverage unchanged at 6 for the GAN and 8 for the DDPM. In Figure 3, the smallest share among the six covered GAN modes is 13.4%, and the smallest DDPM share is 9.7%, both above 6%. This threshold change would not affect the high-quality fractions.


## 5. Limitations

The results come from one seed and the prescribed budgets of 5,000 GAN updates and 6,000 DDPM updates. Repeating the experiment with other seeds could change mode coverage and the high-quality fractions, so this run does not establish a general ranking of GANs and DDPMs.

## AI & external-code usage

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
| ChatGPT | Explanation of NumPy, and Matplotlib syntax needed for the TODOs and plots; debugging syntax errors; interpretation of the report requirements; English rewriting of report sentences that I first wrote in Korean; and help drafting the submission README. | I read each TODO and developed the implementation logic myself, then implemented the code using the syntax explanations. I reviewed and modified the code after debugging, checked the generated outputs and plots, wrote the report content in Korean before asking ChatGPT to refine it in English, and reviewed the final README before submission. |
