# Lab 11-2 Reproduction

Student ID: 20231879  
Name: LeeJeongyeon

## Environment

- Python 3.10.x, CPU only, seed 42.
- If using the author's Conda environment, run `conda activate MLP` first.

## Reproduce results

Place `20231879_LeeJeongyeon_lab11_2.zip` in a fresh copy of the distributed
`lab11_2_cicd_distributed` directory. The distributed lab supplies
`requirements.txt`, `data/eval_shards.csv`, `tests/`, and
`check_submission.py`. From that directory, run:

```bash
unzip -o 20231879_LeeJeongyeon_lab11_2.zip
python -m pip install -r requirements.txt
python src/lab11_2.py
python -m pytest -q tests/
```

The script writes `results.json`, `artifacts/eval_run.json`, and
`artifacts/eval_run.manifest.json`. Table 1 of the report uses the submitted
`results.json`. Figures 2 and 3 use a separate notebook run. Wall-clock
times, speedup, efficiency, and the fastest worker count may vary between
runs. The manifest hash also depends on the build environment.

## Check the submission ZIP

```bash
python check_submission.py 20231879_LeeJeongyeon_lab11_2.zip
```
