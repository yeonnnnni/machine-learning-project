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

# Lab 11-1 Report — {Student ID} {Name}

## 1. What I did

(2–3 sentences. Only what is not obvious from the skeleton.)

## 2. Results

**Table 1. What the service costs and whether it agrees with the notebook.** (One sentence: the
skew row is the one that decides whether anything else in this table means anything, so say what
it tells you before reading the rest.)

| Quantity | Value | Key in `results.json` |
|----------|-------|-----------------------|
| validation accuracy (offline) |  | `val_accuracy` |
| served vs. offline label mismatches |  | `skew_mismatches` |
| labels that flip when raw values skip the scaler |  | `raw_input_label_changes` |
| latency p50 / p95 / mean (ms) |  | `latency_p50_ms`, `latency_p95_ms`, `latency_mean_ms` |
| throughput, single-row / batched (records per second) |  | `single_row_rps`, `batched_rps` |
| artifact size (MiB) |  | `artifact_mb` |

## 3. Figures

(Figures 1 and 2 come from `notebooks/lab11_1_visualization.ipynb`. Figure 3 is a screenshot you
take yourself. Axis labels and screenshot text must be legible.)

{image}

**Figure 1. Single-row request latency.** (One or two sentences: where the mean sits relative to
p95, and what a caller would actually experience.)

{image}

**Figure 2. Shipped preprocessing against raw input.** (One or two sentences: how far apart the
two probabilities are for the same records, and in which direction the broken path is wrong.)

{image}

**Figure 3. The running service.** (One or two sentences: which record you sent and what came
back. The screenshot must show a real prediction, not the empty form.)

## 4. Interpretation

(Refer to the figures and the table by number. Using your own p50, p95 and mean, what share of
your requests in Figure 1 is slower than the mean suggests, and what would a caller see? Pick one
record from Figure 2 and, from your artifact's scaler and weights, name the feature whose raw
value moves its logit the most, with the number. From your two throughputs, what fixed cost per
request do they imply? Show one request your service answered with a 400 and say what a 500 would
have hidden from the caller.)

## 5. Limitations

(One concrete thing that would change your conclusions — for example, that these latencies were
measured in one process on an idle laptop, or that the schema only rejects values outside the
range seen in the data the model was built on.)

## Optional bonus (not required)

(If you deployed the service to a free host, put the URL here. Do not put any token, key, or
password anywhere in this report or in your code.)

## AI & external-code usage

(Required. Leave the table empty only if you used nothing — see README §6.)

| Tool / Source | Part used for | What I modified & verified myself |
|---------------|---------------|-----------------------------------|
|  |  |  |
