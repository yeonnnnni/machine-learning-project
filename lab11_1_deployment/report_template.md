# Lab 11-1 Report — 20231879 LeeJeongyeon

## 1. What I did

I selected the class 1 probability column using `artifact["classes"].index(1)`. In `validate_record`, I checked Python and NumPy booleans before checking numeric types and included the offending feature in each `SchemaError` message.

## 2. Results

**Table 1. What the service costs and whether it agrees with the notebook.** The served path matched the offline pipeline's labels on all 200 replayed validation records.


| Quantity | Value | Key in `results.json` |
|----------|-------|-----------------------|
| validation accuracy (offline) | 0.8071 | `val_accuracy` |
| served vs. offline label mismatches | 0 | `skew_mismatches` |
| labels that flip when raw values skip the scaler | 165 | `raw_input_label_changes` |
| latency p50 / p95 / mean (ms) | 2.3871 / 2.9341 / 2.5175 | `latency_p50_ms`, `latency_p95_ms`, `latency_mean_ms` |
| throughput, single-row / batched (records per second) | 397.2139 / 15058.1433 | `single_row_rps`, `batched_rps` |
| artifact size (MiB) | 0.0020 | `artifact_mb` |

## 3. Figures

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig1.png" width="60%" alt="Figure 1. Single-row request latency.">
</p>

**Figure 1. Single-row request latency.** The mean (2.3978 ms) was 0.3412 ms below p95 (2.7390 ms). About 1 in 20 single-row requests took longer than p95.

<p align="center" style="break-after: avoid;">
  <img src="notebooks/fig2.png" width="50%" alt="Figure 2. Shipped preprocessing against raw input.">
</p>

**Figure 2. Shipped preprocessing against raw input.** Skipping the scaler raised the mean late probability from 0.2714 to 0.999997. All 200 probabilities increased, and 165 labels changed from 0 to 1.

<p align="center" style="break-after: avoid;">
  <img src="notebooks/predict.png" width="50%" alt="Figure 3(a). Successful prediction.">
</p>
<p align="center" style="break-after: avoid;">
  <img src="notebooks/send-an-invalid-value.png" width="50%" alt="Figure 3(b). HTTP 400 response.">
</p>

**Figure 3. The running service.** The record `(12.5, 3.2, 4, 12, 0)` in the form's field order returned `ON TIME` with a late probability of 0.110414 and an 11.0 ms round trip. The browser displayed HTTP 400 with `not a number: weight_kg`.


## 4. Interpretation

Figure 1 had a p50 of 2.3146 ms. Of the 1,000 single-row requests, 314 (31.4%) exceeded the mean.

For the second validation record in Figure 2, `distance_km` produced the largest change in the logit. Its raw value was 11.6, its standardized value was -0.04414, and its logistic regression weight was 1.30564, so skipping the scaler added 15.2031 logit units from that feature alone.

The throughputs in Table 1 imply 2.5175 ms per single-row request and 13.2819 ms per 200-record request. Under `T(n) = F + n × c`, the estimated fixed cost `F = (200 × T(1) - T(200)) / 199` is 2.4634 ms per request.

In Figure 3, the invalid-value button sent `weight_kg="heavy"` to `POST /predict`. A generic HTTP 500 would have hidden the field and the type error the caller needed to correct.

## 5. Limitations

The benchmark sent requests sequentially through an in-process `TestClient`. Network round trips and concurrent requests could change p95 and the throughput gap in Table 1.

## AI & external-code usage

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
| ChatGPT | Explanation of NumPy, and Matplotlib syntax needed for the TODOs and plots; debugging syntax errors; interpretation of the report requirements; English rewriting of report sentences that I first wrote in Korean; and help drafting the submission README. | I read each TODO and developed the implementation logic myself, then implemented the code using the syntax explanations. I reviewed and modified the code after debugging, checked the generated outputs and plots, wrote the report content in Korean before asking ChatGPT to refine it in English, and reviewed the final README before submission. |
