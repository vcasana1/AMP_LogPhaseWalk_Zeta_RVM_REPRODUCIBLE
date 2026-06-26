# Reproducible computations for the AMP log-phase walk paper

This repository reproduces the numerical computations for the manuscript

**A Logarithmic Phase-Walk Observable for Riemann Zeta Zeros and Riemann-von Mangoldt Backgrounds**.

The Python pipeline is the official reproducibility route. MATLAB is not required.

## Data policy

The scripts use the public Odlyzko zero ordinates and the corresponding Riemann-von Mangoldt background used in the manuscript. By default, the local binary files are expected at:

- `/Users/vcasana/Documents/SN_CN/8_BINS/zeross.bin`
- `/Users/vcasana/Documents/SN_CN/8_BINS/zLamb.bin`

The full archival ZIP includes copies of these two binary files under `data/` so that the exact numerical source can be audited. The data checker records file paths, sizes, SHA-256 hashes, and entry counts.

The default computation uses all paired entries available in both files. In the current local data this is:

```text
N = 2,001,052
active index range k = 3,...,2,001,052
active residual count = 2,001,050
```

## Quick start

```bash
python3 scripts/run_all.py
```

For a faster exploratory run:

```bash
AMP_FAST=1 python3 scripts/run_all.py
```

## Main outputs

- `results/txt/manifest.txt`
- `results/txt/core_summary.txt`
- `results/txt/nulls_summary.txt`
- `results/mat/*.mat`
- `results/csv/*.csv`
- `results/npz/*.npz`
- `figures/*.png`

## Null tests included

The reproducibility pipeline includes:

- order nulls: global permutation, block permutation, reversal, circular shift, sorting by amplitude, sorting by phase;
- clock nulls: constant clock, shuffled clock, circularly shifted clock, smoothed clock;
- phase-randomized null preserving amplitudes;
- sign/conjugation nulls preserving amplitudes;
- RVM plus calibrated residual noise null.
- an all-zero independent-noise figure using the same `N = 2,001,052` data size as the Odlyzko audit.

These nulls are designed to separate marginal distributions from ordered phase geometry.

## Repository contents

- `scripts/`: Python scripts used to generate the numerical audits, null tests, controls, and figures.
- `data/`: binary working copies `zeross.bin` and `zLamb.bin` used in the reported computations.
- `results/`: generated `.mat`, `.csv`, `.npz`, and `.txt` result files.
- `figures/`: generated reproducibility figures.
- `paper_snapshot/`: manuscript TeX/PDF snapshot and the article figures required to compile that snapshot locally.
- `requirements.txt`: minimal Python dependency list.

## Manuscript consistency note

The paper snapshot included here is the current `completed_tests` manuscript version. It includes the all-zero audits, null tests, Odlyzko/GUE controls, Rayleigh planar comparison, Erlang-2 radial control, and the tau-gauge lateral zero detector. Erlang-2 is treated only as a one-dimensional radial control and is not promoted to the abstract.
