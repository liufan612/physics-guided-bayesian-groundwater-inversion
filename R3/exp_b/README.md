# Three synthetic aquifers, posterior comparisons and forward costs

From the repository root, run `python R3/exp_b/verify.py`. This read-only NumPy check scores saved posterior maps against simulation truth, checks the 5,000-draw selections, recalculates latent correlations and mean log conductivity, and checks the paired solver errors and time totals. It uses the existing case 160 files in `WR_rebuild/results/svi_mcmc_benchmark`. No trained model is executed by this check.

## Data guide

- **Table 1 and Fig. 7.** `svi_nuts_3case.csv`, `svi_minus_nuts.csv`, `nuts_diagnostics.csv` and `benchmark/`. Cases 50, 105 and 160 are smooth, mixed-scale and channelized, respectively. The first two folders supply the new inputs and latent draws. All three share the exact basis and eigenvalues in the original case 160 `figure_source_data/benchmark_inputs.npz`. The new input files omit those two repeated arrays. The sample array `z` has shape (5000, 64) for SVI and (4, 2000, 64) for NUTS. Draw indices reference the flattened chain-major array. Spatial files contain means, population SDs and equal-tail 95% interval endpoints. Coverage is a fraction of 22,500 cells. The diagnostic arrays retain per-mode split R-hat and ESS.
- **Fig. S14.** `weights/` stores the frozen data-only (65), soft boundary (199) and hard boundary (208) checkpoints. `hardbc/fit_protocol.json` records their settings. Each guide contains 512 latent draws, location, scale and the simulated head at the analytic mean log conductivity. The saved ensemble comparisons use 64 draws for each of cases 50 and 105, and the 512 earlier paired draws for case 160. For case 160, `physical_z` identifies those earlier samples, separate from the repeated fit in `z`. `hardbc_stripe_archive.csv` contains the earlier fit summaries. `hardbc_per_draw.csv` includes all 1,920 pairs and flags the common 64-draw subset. The common-subset results are in `hardbc_common64.csv`. The mean of simulated heads and the simulation at mean log conductivity differ because the forward map is nonlinear.
- **Fig. S15.** `mf6_all_165.csv` records serial solver calls. `mf6_timing.json` includes the complete dataset build and a separate archived retraining measurement of 116.329 s. `timing_ledger.csv` pools speed as the ratio of total inference times. `direct_mf6_break_even.csv` and `amortization.csv` are projections. The one-time forward cost excludes training the sparse inverse prior. No direct gradient-based MODFLOW inversion was timed.

The two networks have separate sources of selection overlap. Both trained on the 150 training cases. The forward checkpoint was chosen at epoch 96 on the 15 evaluation cases before the physics penalty began. The sparse inverse prior was selected using full-field log-conductivity errors on those same 15 cases. The inputs supplied to this prior include IDW, sparse observations and masks, net sources and both boundary maps. This is a conditional comparison on a shared benchmark. The evaluation cases do not constitute a new external test set.

## Recompute

Use the root dependencies, CUDA-enabled PyTorch and MODFLOW 6 (tested with 6.7.0). Set `MF6_EXE` to the executable or put `mf6` on PATH. Run from the repository root.

```sh
python -B R3/exp_b/run_block_b_3case_svi_nuts.py --resume
python -B R3/exp_b/run_block_b_hardbc_3case.py --resume
```

The first command fits cases 50 and 105 with four sequential NUTS chains each and reuses the supplied case 160 fit, as in the original analysis. Use `WR_rebuild/scripts/run_svi_mcmc_benchmark.py` with `--case-id 160 --scenario stripe --out-dir runs/stripe_refit` for a separate refit. The time stage regenerates the 165-case dataset in a fresh workspace and retains the recorded training cost. The second command runs all nine paired SVI fits and simulates all 1,920 draws, including fresh simulations for case 160. Small numerical differences from archived pairs are possible. The scripts write large grids and solver workspaces under the ignored `R3/exp_b/runs/` directory. Allow substantial free disk space and GPU time. See `--help` for individual stages. Published tables remain unchanged.
