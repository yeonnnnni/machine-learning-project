# Lab 12-2 — Bayesian Optimization for Hyperparameter Search

## Reproduce the results

Use Python 3.10.x on CPU. Place `20231879_LeeJeongyeon_lab12_2.zip` in a fresh copy of the course-provided `lab12_2_bayesopt/` folder and run these commands from that folder. The starter files supply `requirements.txt`, `data/response_surface.json`, `tests/`, and `check_submission.py`.

```bash
unzip -o 20231879_LeeJeongyeon_lab12_2.zip
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -B src/lab12_2.py
OPENBLAS_NUM_THREADS=1 python -B -m pytest -p no:cacheprovider tests/ -q
python -B check_submission.py 20231879_LeeJeongyeon_lab12_2.zip
```

The experiment compares Bayesian optimization, random search, and grid search with budgets of 20 and 160 evaluations over seeds 42–46. Running the script writes `results.json`. The value of `runtime_seconds` depends on the machine.
