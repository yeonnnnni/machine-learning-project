# Lab 9 Reproduction

Student ID: 20231879  
Name: LeeJeongyeon

## Environment

- Python 3.10.x; CPU only.
- The author's Conda environment is named `MLP`.
- Verified with Python 3.10.21, NumPy 1.26.4, and PyTorch 2.14.1.
- Install dependencies from the original assignment's `requirements.txt`.
  In particular, retain `numpy>=1.26,<2` for NumPy/PyTorch compatibility.

## Reproduce results

Use a fresh copy of the original distributed `lab09_generative` directory,
which contains `requirements.txt`, `data/lab09_ring.npz`, `tests/`, and
`check_submission.py`. Place `20231879_LeeJeongyeon_lab09.zip` in that
directory and run the following commands there with Python 3.10:

```bash
unzip -o 20231879_LeeJeongyeon_lab09.zip
python -m pip install -r requirements.txt
python -c "import numpy, torch; print('numpy', numpy.__version__, '/ torch', torch.__version__)"
python src/lab09.py
python -m pytest tests/ -q
```

If using the author's existing Conda environment, run `conda activate MLP`
before these commands.

Extract into the original assignment directory rather than running the code
directly from `submission/`. The submitted `src/lab09.py` locates
`data/lab09_ring.npz` relative to its own location. The supplied dataset,
requirements file, tests, and checker are intentionally excluded from the ZIP.

`python src/lab09.py` prints the results and writes `results.json` in the
assignment directory. The experiment uses seed 42, 5,000 GAN updates,
6,000 DDPM updates, and 2,000 generated samples per model.

The non-timing results are deterministic in the same environment.
`runtime_seconds`, `metrics.gan_sample_seconds`, and
`metrics.ddpm_sample_seconds` are wall-clock measurements and may differ
between executions. The recorded times in `report.pdf` refer to the submitted
`results.json`.

Validation before packaging: all six public tests passed, and a full-budget
run reproduced the submitted results after excluding the three timing fields.

## Check the submission ZIP

From the original assignment directory:

```bash
python check_submission.py 20231879_LeeJeongyeon_lab09.zip
```

The ZIP contains only `src/lab09.py`, `report.pdf`, `results.json`, and this
`README.md`. Figures 1-3 and the AI usage table are embedded in `report.pdf`.
