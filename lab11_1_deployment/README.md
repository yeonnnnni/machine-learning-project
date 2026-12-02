# Lab 11-1 — Model Deployment and Inference

**Machine Learning Project (53744-01) · Week 12 · Due: Wednesday, 2 December 2026,**
**11:59 PM (KST), via e-Class**
**No late submission is accepted. A submission after the deadline scores 0 points.**

> **Before the lab session, read the concept note in this folder**: `lab11_1_concepts.pdf`.
> It covers everything this lab assumes. Everything else specific to this lab is in this README.
> Course-wide policy — grading and AI use — was given in the policy slides of the first class.

## 1. Goal

Take a model that already works offline and **ship it**: bundle it with its preprocessing into
one artifact, put a validated inference path in front of it, serve it over HTTP with a page a
person can actually use, and measure what serving costs.

The gap this lab is about: the notebook reports 0.81 accuracy, and the service returns nonsense,
because the notebook standardised its inputs and the service did not. Three failures you will
build defences against:

1. **Training/serving skew** — the served model preprocesses inputs differently from training.
2. **The artifact is not the model file** — it is the model *plus* preprocessing, feature order,
   schema, and a version.
3. **Serving has costs the notebook never shows** — tail latency, cold start, malformed input.

Dataset: `data/delivery_orders.csv` — 1,400 (synthetic) parcel deliveries, 5 numeric features,
binary target `late` (~27.5% positive). **No download needed.** Nothing in this lab touches the
network: the model is trained from that CSV, the page is a string inside `src/lab11_1.py`, and the
tests drive the app in-process.

## 2. Environment

| Item | Value |
|------|-------|
| Python | 3.10.x |
| Install | `pip install -r requirements.txt` |
| Hardware | CPU only |
| Expected runtime | < 1 minute |
| Expected effort | 4–5 hours |
| Memory | < 1 GB |
| Seed | 42 (already set in the skeleton) |

Your code must run top to bottom with a single command on a clean machine that has only
`requirements.txt` installed.

**Install exactly what `requirements.txt` pins.** Three pins are there on purpose:

- `numpy<2` — with NumPy 2 on Apple silicon, scikit-learn printed hundreds of spurious
  floating-point warnings in a sister lab. The numbers were right, but the noise buries real errors.
- `scipy<1.15` — on a macOS 27 (Apple silicon) machine we tested, the SciPy 1.15 wheels for
  Python 3.10 failed to load, so `import sklearn` crashed before any lab code ran.
- `anyio<4.11` — newer anyio releases make FastAPI's `TestClient` print a deprecation warning on
  every test run. Harmless, but noise that hides real messages.

If your environment already has newer versions, `pip install -r requirements.txt` will downgrade
them — let it.

New this lab: `fastapi` (the web framework), `uvicorn` (the server you run locally), `httpx`
(what `fastapi.testclient.TestClient` uses under the hood), and `joblib` (writes the artifact).

## 3. Tasks

Complete the four TODO blocks in `src/lab11_1.py` (full specs in docstrings):

| Task | Function | Points share |
|------|----------|--------------|
| 1 | `save_artifact` + `load_artifact` — one file carrying model, preprocessing, feature order, schema, version | ~25% of correctness |
| 2 | `validate_record` + `predict_batch` — the inference path: validate, order, preprocess, predict | ~30% |
| 3 | `create_app` — FastAPI app with `GET /`, `GET /health`, `POST /predict`; bad input returns 4xx | ~25% |
| 4 | `benchmark` — p50/p95 latency, single-row vs batched throughput, artifact size | ~20% |

Then open `notebooks/lab11_1_visualization.ipynb` — a **working tool, not a deliverable**. It
imports your finished functions from `src/lab11_1.py`, so it only runs once your implementation
is correct. Launch Jupyter from inside `notebooks/`; the first cell uses relative paths like
`../src`. Complete the two plot cells, take one screenshot of the running page, and **export all
three figures into your report**:

| Report figure | Content | Where it comes from |
|---------------|---------|---------------------|
| Figure 1 | single-row request latency, with p50, p95, and the mean marked | notebook |
| Figure 2 | predicted probability with the shipped preprocessing vs. raw values fed straight to the model, on the same records | notebook |
| Figure 3 | **screenshot of your running app** in a browser, showing one real prediction | see §4 |

You do **not** submit the notebook — only the figures, inside `report.pdf`.

**Skeleton rules** — the automated tests depend on these:

- Write your code **only inside the TODO blocks**. You may add private helper functions.
- **Do not rename functions or change their arguments and return types.** The tests call them
  directly; a renamed function scores 0 on those tests.
- Take the column order from `artifact["feature_order"]`, never from `record.keys()`. A JSON
  object has no column order, and the hidden tests send records with shuffled keys.
- Do not modify anything marked `# DO NOT MODIFY` (`set_seed()`, `load_data()`, `split_data()`,
  `train_pipeline()`, `build_schema()`, `records_from_frame()`, `SchemaError`, `INDEX_HTML`,
  `main()`, `src/app.py`) or anything in `tests/`.
- **Do not hard-code answers.** Hidden tests run on different data, so a value copied from the
  shipped dataset will fail there. Hard-coding is treated as academic dishonesty.
- All logic goes in the `.py` files. They are the only code you submit and the only code graded.

## 4. Run & self-check

Fill in `STUDENT_ID` / `STUDENT_NAME` at the top of `src/lab11_1.py`, then:

```bash
pip install -r requirements.txt
python src/lab11_1.py            # writes artifacts/delivery_model.joblib and results.json
python -m pytest tests/ -q     # 6 public tests (hidden tests run at grading)
```

Then run the service and open it in a browser:

```bash
uvicorn app:app --app-dir src --port 8000
```

Run this **from the lab folder** (`--app-dir src` is a relative path). If port 8000 is taken,
any other port works — e.g. `--port 8001` — and is fine for the screenshot.

Open **http://127.0.0.1:8000/** — the form is served by your own `create_app`. Fill it in, press
**Predict**, and you should see a label, a probability, the artifact version, and the round-trip
time. Press **Send an invalid value** to see the 400 path. `Ctrl+C` stops the server.

**Figure 3 is a screenshot of this page with a real prediction showing.** Take it while the
server is running.

Two other things worth trying by hand while it runs:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"records":[{"distance_km":12.5,"weight_kg":3.2,"n_items":4,"queue_len":12,"is_peak_hour":0}]}'
```

**Optional bonus, not required and not needed for full marks.** If you want to put the service on
the public internet, deploy it to a free host (Hugging Face Spaces, Render, Fly.io, or similar)
and put the URL in your report. This earns goodwill, not points, and grading is done entirely
from your zip. **Never put a token, key, or password in your code, your repository, or your
report** — deployment secrets belong in the host's environment-variable settings, nowhere else.

## 5. What to submit

Submit **exactly one zip file**, named:

```
{student_id}_{name}_lab11_1.zip        e.g., 20261234_홍길동_lab11_1.zip
                                          20261234_HongGildong_lab11_1.zip
```

Your name in **Korean or roman letters**, written as one word — **no spaces, digits, or symbols**
(`Hong Gildong`, `Hong-Gildong`, `hong2` all fail the checker).

containing **exactly these four items at the top level** — nothing else:

```
20261234_HongGildong_lab11_1.zip
├── src/            # lab11_1.py and app.py (your completed .py files ONLY)
├── report.pdf      # analysis + Figures 1-3 (see §3) + AI-usage table
├── results.json    # written by `python src/lab11_1.py` — do not edit by hand
└── README.md       # the exact commands to reproduce your results
```

| # | Item | Where it comes from | What must be true |
|---|------|---------------------|-------------------|
| 1 | `src/` | your edited `src/lab11_1.py`, plus `src/app.py` unchanged | `.py` only. Function names, signatures, and return types unchanged. No notebooks, no data, **no artifact file**. |
| 2 | `results.json` | generated by `python src/lab11_1.py` | `student_id` matches the zip name, `seed` is 42, not hand-edited |
| 3 | `report.pdf` | fill in `report_template.md`, then export to PDF | ≤ 3 pages, text-based (searchable) — not a photo or scan. Figures 1–3 embedded, each referred to by number in your text. |
| 4 | `README.md` | you write it (a NEW file — not this instruction sheet) | the exact commands a grader runs to reproduce your numbers, plus anything they must know |

**The app lives in `src/` like everything else.** There is no separate web folder: the routes are
in `src/lab11_1.py`, the page is the `INDEX_HTML` string in that same file, and `src/app.py` is the
short entry point `uvicorn` loads. Submit both `.py` files.

**The artifact file is not submitted.** `artifacts/delivery_model.joblib` is regenerated in about
two seconds by `python src/lab11_1.py`, so shipping it would only add a binary the grader cannot
read and cannot diff. Leave the `artifacts/` folder out of the zip entirely.

The **AI & external-code usage table is inside `report.pdf`** (last section of
`report_template.md`). Leaving it empty means "I used nothing", and you will be held to that.

**Do not include**: notebooks (`.ipynb`), the dataset, the `artifacts/` folder, virtual
environments, `__pycache__`, `.DS_Store`, or any file over 10 MB. The notebook is a working tool,
not a deliverable — its figures belong in `report.pdf`, where they are graded.

Validate before submitting:

```bash
python check_submission.py 20261234_HongGildong_lab11_1.zip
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
