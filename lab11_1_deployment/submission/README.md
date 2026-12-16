# Lab 11-1 Reproduction

Student ID: 20231879  
Name: LeeJeongyeon

## Environment

- Python 3.10.x, CPU only, seed 42.
- The author's Conda environment is named `MLP`.
- Install the dependencies from the original lab's `requirements.txt`.

## Reproduce results

Place `20231879_LeeJeongyeon_lab11_1.zip` in a fresh copy of the distributed
`lab11_1_deployment` directory. The original distribution provides
`requirements.txt`, `data/delivery_orders.csv`, `tests/`, and
`check_submission.py`. From that directory, run the following commands with
Python 3.10. If using the author's Conda environment, run `conda activate MLP`
first.

```bash
unzip -o 20231879_LeeJeongyeon_lab11_1.zip
python -m pip install -r requirements.txt
python src/lab11_1.py
python -m pytest tests/ -q
```

The script reads the supplied CSV and generates
`artifacts/delivery_model.joblib` and `results.json` in the lab directory.
The metrics in Table 1 of `report.pdf` refer to the submitted `results.json`.
Latency, throughput, and `runtime_seconds` vary between runs. Figure 1 uses
the latency distribution from a separate notebook run.

## Run the service

From the same lab directory, run:

```bash
python -m uvicorn app:app --app-dir src --port 8000
```

Open `http://127.0.0.1:8000/`. Select **Predict** with the default entries to
see a prediction. **Send an invalid value** exercises the HTTP 400 response.

## Check the submission ZIP

From the original lab directory:

```bash
python check_submission.py 20231879_LeeJeongyeon_lab11_1.zip
```

The submission contains the two Python source files in `src/`,
`report.pdf`, `results.json`, and this README.

