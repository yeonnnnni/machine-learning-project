# Lab 12-1 Reproduction

Student ID: 20231879  
Name: LeeJeongyeon

## Environment

Python 3.10.x, CPU only. Verified with Python 3.10.21 and NumPy 1.26.4.
If using the author's Conda environment, run `conda activate MLP` first.

## Reproduce results

Place `20231879_LeeJeongyeon_lab12_1.zip` in a fresh copy of the original `lab12_1_rl` directory,
which supplies `requirements.txt`, `data/warehouse_mdp.npz`, `tests/`, and
`check_submission.py`. Run these commands from that fresh copy. Extraction
replaces the starter `src/lab12_1.py` and the assignment `README.md` in that copy.

```bash
unzip -o 20231879_LeeJeongyeon_lab12_1.zip
python -m pip install -r requirements.txt
python src/lab12_1.py
python -m pytest tests/ -q
```

The script prints the results and writes `results.json`. It uses seed 42 and
trains each exploration schedule for 3,000 episodes on seeds 42 through 46.
`runtime_seconds` measures wall-clock time and may vary. The report's tables
use the submitted `results.json`, and Figures 1–3 are embedded in `report.pdf`.

## Check the submission ZIP

From the original lab directory:

```bash
python check_submission.py 20231879_LeeJeongyeon_lab12_1.zip
```
