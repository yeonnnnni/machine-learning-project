# Lab 11-2 Report — 20231879 LeeJeongyeon

## 1. What I did

In `map_partitions`, I read futures in submission order and used `extend` to combine their results into a single list. In `run_experiment`, I selected `best_n_workers` by comparing pairs of raw elapsed time and worker count, which selects the smaller worker count when timings are equal.

## 2. Results

**Table 1. What the pipeline produced and what the extra workers bought.** `digests_match` was 1, so the wall-clock times in `results.json` compare runs that produced the same output.


| Quantity | Value | Key in `results.json` |
|----------|-------|-----------------------|
| shards, rows | 240 shards, 4,067,454 rows | `n_shards`, `total_rows` |
| release pipeline: stages run, all passed | 5 stages, all passed | `release_stages_run`, `release_ok` |
| downstream pipeline: stage it stopped at, stages skipped | `verify_artifact`, 2 skipped | `downstream_failed_stage`, `downstream_stages_skipped` |
| payload hash | <code>1d4d6af70d1ad47b<wbr>14257188cb66a0f0<wbr>6b5103ff32df0d84<wbr>a3311cfbe24ac110</code> | `payload_sha256` |
| tampered copy detected, environment drift reported | Yes, 1 environment mismatch | `tamper_detected`, `env_drift_problems` |
| same answer at 1, 2 and 4 workers | Yes, <code>3cf1fbbb7b3212c7<wbr>0e4908496d9bcd41<wbr>42fa234d53a710f1<wbr>d6d024dcf1f8d56c</code> | `digests_match`, `combined_digest` |
| retry check | Identical output on replay for shards 6, 28, 70, 163, and 189 | `idempotent`, `probe_shard_ids` |
| wall clock at 1, 2, 4 workers (s) | 2.627813 / 1.850984 / 1.599321 | `seconds_1`, `seconds_2`, `seconds_4` |
| speedup and efficiency at 4 workers | 1.6431× / 0.4108 | `speedup_4`, `efficiency_4` |

## 3. Figures

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig1.png" width="60%" alt="Figure 1. Work per shard and the partition boundaries.">
</p>

**Figure 1. Work per shard and the partition boundaries.** With four workers, partition 0 contains 1,532,504 rows, the largest workload of the four partitions. It is therefore expected to finish last.

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig2.png" width="60%" alt="Figure 2. Measured speedup against the ideal line and the heaviest-partition ceiling.">
</p>

**Figure 2. Measured speedup against the ideal line.** In a separate notebook run, measured speedup first falls below the ideal line at two workers, reaching about 1.44× against a ceiling of 1.50×. At four workers, it reaches about 2.04× against a ceiling of 2.65×.

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig3.png" width="60%" alt="Figure 3. Release and downstream pipelines with stage durations and skipped stages.">
</p>

**Figure 3. The two pipelines, stage by stage.** The downstream verify_artifact stage failed in 0.132 ms because of a pandas version mismatch. The two skipped stages, `run_job` and `smoke_test`, took 1,370.689 ms and 0.180 ms in the release pipeline.

## 4. Interpretation

Table 1 shows that all three worker counts produced the same `combined_digest`. Each `shard_fingerprint` depends only on its shard, and `map_partitions` combines results in partition-index order, preserving the input order. Wall-clock time changes with parallel execution, workload per partition, and the time spent starting and shutting down the process pool.

The shard manifest is sorted by descending `n_rows`, so the contiguous split gives the first partition the largest shards (Figure 1). At four workers, partition 0 holds 37.7% of the rows, giving a workload-based ceiling of 2.6541×. The difference between that ceiling and the ideal 4× accounts for about 69% of the gap between ideal and measured speedup in Figure 2.

Using the release stage times in Figure 3, verifying first avoided an estimated 1.371 s of downstream work. The manifest records the dataset name, its SHA-256, the shard and row counts, and the build environment. The downstream team can check the artifact version, payload byte count and SHA-256, and manifest hash, and compare its Python, pandas, and platform values with the build environment.

## 5. Limitations

The benchmark represents per-row work with repeated SHA-256 operations. A workload that reads shard contents from disk could show different speedups if multiple workers compete for disk bandwidth.

## AI & external-code usage

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
| ChatGPT | Explanation of NumPy, and Matplotlib syntax needed for the TODOs and plots; debugging syntax errors; interpretation of the report requirements; English rewriting of report sentences that I first wrote in Korean; and help drafting the submission README. | I read each TODO and developed the implementation logic myself, then implemented the code using the syntax explanations. I reviewed and modified the code after debugging, checked the generated outputs and plots, wrote the report content in Korean before asking ChatGPT to refine it in English, and reviewed the final README before submission. |
