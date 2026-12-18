# Synthetic penalty schedule and discrepancy experiments

For Table S9 Part A, Fig. S17a–b and the synthetic experiments in Text S4.4, run `python R3/verification/verify.py` from the repository root. Only NumPy and the files in this directory are needed. The check reconstructs the penalty schedule and model selection, checks 945 summary rows for 765 distinct fits, reaggregates the simulated head results, and verifies the separate post-hoc interval comparison.

## Reading the release

- `test1_physics_surrogate/` contains three 220-epoch histories and their selected weights. The soft-boundary schedules compare immediate joint training with a cosine ramp in epochs 21–100. Starting at epoch 101, the selection score is head RMSE + 0.0005 × PDE loss + 0.2 × boundary loss. The selected ramp checkpoint is epoch 178. The additional hard-boundary schedule is a separate diagnostic. `forward.json` distinguishes historical scores from fresh forward checks.
- `test2_discrepancy_likelihood/` contains 15-case refits, with three fixed seeds and 0, 300 or 900 heads. Suffixes `d00`, `d48` and `d65` indicate the additional discrepancy SD in hundredths of a metre. Baseline `d00` outputs are in test1. Zero-head results are reused within each network. The `file` column in each `fits.csv` identifies the array generated under `runs/` during a full rerun. These large arrays are omitted here.
- `groups.csv`, `by_seed.csv`, `per_case.csv` and `contrasts.csv` summarize equal-weight comparisons. The effective head likelihood SD is hypot(0.30, discrepancy). For noise-free head truth, `head_cov_base` uses the posterior head spread and `head_cov_disc` adds discrepancy variance only. The alternative `head_cov_obs` also adds observation variance. Log-conductivity coverage is in `coverage95`. Rates are fractions.
- `posthoc_300.npz` and `posthoc_900.npz` contain float32 signed head errors and SDs from the original epoch-96 fits, indexed by fit seed. Their arrays are shaped (45, 150, 150). No likelihood refit was used to obtain these intervals. The 0.48 m discrepancy is a sensitivity scale rounded from the same 15-case evaluation RMSE.
- Each `mf6/` folder reports three representative cases, three seeds and 64 common draws per fit. Across both folders there are 153 fits and 9,792 paired draw records. `mf6_rmse` scores the mean of the simulated heads. `mf6_at_mean_lnK` scores a single solve at the posterior mean log conductivity. `disc_rmse` averages within-draw surrogate versus simulator RMSE.

## Full rerun

Use the root dependencies, CUDA-enabled PyTorch and MODFLOW 6 on PATH or set `MF6_EXE`. The scripts use the public `WR_rebuild` dataset and frozen normalization, `R3/exp_ac` inputs and SVI implementation, and `R3/exp_b` model definitions. The schedule experiment deliberately preserves the historical all-case normalization and 15-case selection set. Results characterize these benchmarks.

```sh
python -B R3/verification/test1_physics_surrogate/train.py --resume
python -B R3/verification/test2_discrepancy_likelihood/synthetic.py --resume
python -B R3/verification/test1_physics_surrogate/replay.py
python -B R3/verification/test1_physics_surrogate/replay.py --likelihood
python -B R3/verification/aggregate.py
python -B R3/verification/check_rerun.py
```

Skip the first command to use the distributed checkpoints. The second command prefers a completed local retraining if present. Use a fresh output directory when changing inputs or checkpoints. The replay commands require completed SVI outputs and run five parallel solver workers. The last command checks full rerun arrays against fit and solver records. Intermediate grids and MODFLOW files occupy several GB in the ignored `R3/verification/runs/` directory. Hardware and software versions can affect training, timing and the selected epoch. This directory contains synthetic experiments only.
