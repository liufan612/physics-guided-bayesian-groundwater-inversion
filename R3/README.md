# WR118289R3 synthetic groundwater inversion

The [v1.1.0 release](https://github.com/liufan612/physics-guided-bayesian-groundwater-inversion/releases/tag/v1.1.0) contains the final zero-leakage synthetic results under `zero_leakage_20261219/`. Open the [results by table and figure](zero_leakage_20261219/exp_clean_full_20261219/summary.md) or the [machine-readable summary](zero_leakage_20261219/exp_clean_full_20261219/summary.json). Real-site industrial-park data remain restricted and are excluded from this repository.

## Final files

The two original experiment directory names are preserved so that links between their results resolve. All paths below are relative to `R3/`.

| Evidence | Where to look |
| --- | --- |
| Selection, normalization and training history | [Frozen split](zero_leakage_20261219/exp_diag_clean_20261219/frozen.json), [forward history](zero_leakage_20261219/exp_diag_clean_20261219/forward120.csv), [prior history](zero_leakage_20261219/exp_diag_clean_20261219/prior120.csv) and [training code](zero_leakage_20261219/exp_diag_clean_20261219/train.py) |
| Selected on 120 fitting and 30 validation cases | [forward120.pt](zero_leakage_20261219/exp_diag_clean_20261219/forward120.pt) and [prior120.pt](zero_leakage_20261219/exp_diag_clean_20261219/prior120.pt) |
| Final refit on all 150 development cases | [forward150.pt](zero_leakage_20261219/exp_diag_clean_20261219/forward150.pt), [prior150.pt](zero_leakage_20261219/exp_diag_clean_20261219/prior150.pt), [prior predictions](zero_leakage_20261219/exp_diag_clean_20261219/prior_predictions150.npz) and [held-out scores](zero_leakage_20261219/exp_diag_clean_20261219/heldout.csv) |
| Synthetic inversions | [Per-fit results](zero_leakage_20261219/exp_diag_clean_20261219/synthetic_all_fits.csv), [means](zero_leakage_20261219/exp_diag_clean_20261219/synthetic_means.csv) and [summary](zero_leakage_20261219/exp_diag_clean_20261219/synthetic.json) |
| SVI–NUTS, guides and physical checks | [Table 1](zero_leakage_20261219/exp_clean_full_20261219/tables/Table1.csv), [chain diagnostics](zero_leakage_20261219/exp_clean_full_20261219/tables/Table1_diagnostics.csv), [Fig. S8](zero_leakage_20261219/exp_clean_full_20261219/tables/FigS8_guides.csv), [Table S9](zero_leakage_20261219/exp_clean_full_20261219/tables/TableS9_mf6_64draws.csv) and [archived checks](zero_leakage_20261219/exp_clean_full_20261219/checks/verification.json) |
| Method comparisons | [Table 2](zero_leakage_20261219/exp_clean_full_20261219/tables/Table2_complete.csv) covers three representative cases. The 15-case modern benchmarks in [Table S6](zero_leakage_20261219/exp_clean_full_20261219/tables/TableS6_15cases.csv) and [per-case rows](zero_leakage_20261219/exp_clean_full_20261219/tables/TableS6_by_case.csv) include SVI with IDW and constant priors, ES-MDA, randomized MAP, VI-DGP, KL-DNN and PICD. |

The suffixes 120 and 150 indicate fitting sample counts. The physics-guided forward U-Net reached its full physics penalty before selection at **epoch 144**. The learned prior was selected at **epoch 13**. The final models used those fixed training durations. Cases 50–54, 105–109 and 160–164 were held out of fitting, normalization, validation and refitting. The internal-validation discrepancy **σ_disc = 0.5622 m** combines with 0.30 m head noise in quadrature to give 0.6372 m for the discrepancy control (`eff`). The main density results use the original 0.30 m likelihood (`base`).

## Online timing and head density

The [warm-start timing record](zero_leakage_20261219/exp_clean_full_20261219/m1/50/svi_warm_timing.json) pools cases 50, 105 and 160. Dividing 3,186.95 s of NUTS inference by 19.46 s of SVI gives **163.8×**. Only case 50 used a warmed repeat of the 500-step SVI fit. The original pooled SVI time was 27.48 s (116.0×). These online timings exclude offline training and MODFLOW replay.

[Fig. 4](zero_leakage_20261219/exp_clean_full_20261219/tables/Fig4_3seed.csv) holds 231 direct ln K measurements fixed and varies the number of observed heads. For each seed, compare mean RMSE over all 15 cases with the zero-head mean, then average the three percentage changes. The [nine-density curve](zero_leakage_20261219/exp_clean_full_20261219/tables/Fig4_density_9pts.csv) uses a single seed.

| Heads added | Quantity | Change in RMSE from zero heads |
| ---: | --- | ---: |
| 300 | Posterior mean surrogate head | −6.43% |
| 300 | Posterior mean ln K | −0.73% |
| 300 | MODFLOW 6 head at exp(mean ln K) | −2.59% |
| 900 | MODFLOW 6 head at exp(mean ln K) | **+11.56%** |

At 900 heads the surrogate error continued to decrease while the simulator error rose above baseline. To check these four signed changes from the [per-seed means](zero_leakage_20261219/exp_clean_full_20261219/tables/Fig4_by_seed.csv), run this Python snippet from the repository root.

```python
import csv
from pathlib import Path
from statistics import mean

tables = Path("R3/zero_leakage_20261219/exp_clean_full_20261219/tables")
with (tables / "Fig4_by_seed.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = {(int(r["n_head_obs"]), r["seed"]): r for r in csv.DictReader(stream)}
seeds = [s for n, s in rows if n == 0]
for n, key in [(300, "head_rmse"), (300, "k_rmse"), (300, "mf6_rmse"), (900, "mf6_rmse")]:
    change = mean(float(rows[n, s][key]) / float(rows[0, s][key]) - 1 for s in seeds)
    print(n, key, f"{change:+.2%}")
```

## Projection floor

Projecting the known synthetic truth onto each 64-mode smooth KLE affine subspace leaves **69.0% / 78.8%** of the pooled squared ln K reconstruction error for the IDW and constant priors, respectively. This lower bound uses knowledge of the truth. For each prior, divide the mean squared [`projection_rmse`](diagnostics/projection_15cases.csv) over 15 cases by the mean squared [`k_rmse` from the final fits](zero_leakage_20261219/exp_clean_full_20261219/tables/TableS6_fits.csv) over 15 cases and three seeds. Use 300 heads, ρ = 0.18 and methods `idw` and `constant_0.18`. The older fitted-error columns in the projection file refer to the earlier networks.

## Scope and limitations

The archive preserves the original synthetic scripts, checkpoint files, tables and lightweight diagnostics. The two full-benchmark summaries retain only the synthetic material. Mixed-purpose verification and reporting scripts are omitted. Large posterior draw caches, map arrays and temporary MODFLOW workspaces are also omitted. Some paths recorded in the tables point to those original working files.

The archived scripts depend on the original directory layout, local path configuration, additional inputs and CUDA environment. A complete rerun from this checkout alone is unavailable. The tables and checks can be read directly. The common IDW and learned-prior layouts use different observation locations. Empirical coverage of the nominal 95% ln K intervals falls well below 95%.

## Earlier R3 archive

The following commands, ZIP downloads and result descriptions refer to the earlier experiments built on the [baseline](https://github.com/liufan612/physics-guided-bayesian-groundwater-inversion/releases/tag/v1.0.1). They remain available at their original paths. The verifier below covers that archive only.

### Check the numbers

From a clean checkout with Python 3.11 and NumPy, run

```sh
python -B R3/verify.py
```

The checks compare observations with synthetic truth, recompute fit and case summaries, compare solver predictions and check synthetic benchmark tables. They require no network connection or GPU. They read saved results. They do not retrain networks or sample fresh NUTS chains.

For a grid-level check of every A, C and direct-density fit, download the three ZIPs from [v1.1.0](https://github.com/liufan612/physics-guided-bayesian-groundwater-inversion/releases/tag/v1.1.0) into a single folder and run

```sh
python -B R3/verify.py --archives /path/to/downloads
```

| Optional synthetic data | Fits | Contents |
| --- | ---: | --- |
| [block_a_fields.zip](https://github.com/liufan612/physics-guided-bayesian-groundwater-inversion/releases/download/v1.1.0/block_a_fields.zip) | 531 | Head density, common and constant priors, one-factor sweeps |
| [block_c_fields.zip](https://github.com/liufan612/physics-guided-bayesian-groundwater-inversion/releases/download/v1.1.0/block_c_fields.zip) | 51 | Joint SVI, ES-MDA and U-Net randomized MAP controls |
| [nk_fields.zip](https://github.com/liufan612/physics-guided-bayesian-groundwater-inversion/releases/download/v1.1.0/nk_fields.zip) | 540 | Nested direct conductivity observations |

The verifier reads the ZIPs in place. To inspect individual files, optionally unpack at the repository root. The `fields` column of each fit CSV is relative to its experiment folder. Each NPZ contains latent draws, posterior ln K and head means and SDs, ln K quantiles and fit metadata. The 1,122 files include overlapping designs. They do not represent 1,122 independent aquifers.

### Locate a result

| Experiment | Data and interpretation |
| --- | --- |
| Fig. 4, Fig. S13 and density controls | [exp_ac/block_a1_groups.csv](exp_ac/block_a1_groups.csv) reports the three-seed estimates. [block_a2_groups.csv](exp_ac/block_a2_groups.csv) covers the constant prior and [block_a3_groups.csv](exp_ac/block_a3_groups.csv) covers sensitivity. The historical [nine-density curve](exp_ac/legacy/common_prior_head_ablation.csv) used 40 posterior draws. |
| Fig. 6 | [Forward results by scenario](exp_ac/legacy/forward_surrogate_4method_scenario_summary.csv) use the combined selection criterion. The separate flow-regularized model is UNet_PDE with zero boundary-loss weight. Residual ratios relative to the data-only U-Net round to 89, 48 and 56 in smooth, mixed and channelized fields. |
| Table 1, Fig. 7 and Figs. S12, S14–S15 | [exp_b](exp_b/README.md) includes the three-case SVI–NUTS comparison, 1,920 paired forward checks, timings and offline cost assumptions. The pooled online speed ratio is 137.9. |
| Table 2, Table S6, Figs. 8, S16 and S18 | [benchmarks](benchmarks/README.md) holds the earlier method comparisons, posterior summaries and grids. Use [comparison_means.csv](benchmarks/results/comparison_means.csv) for the method means. The earlier U-Net randomized MAP results in exp_ac use a different surrogate from PCA–MLP KL-DNN. |
| Table S8 | [exp_nk/nk_sensitivity_table.csv](exp_nk/nk_sensitivity_table.csv) uses nested prefixes of the same 231 ln K locations. [nk_observations.csv](exp_nk/nk_observations.csv) includes the synthetic observation order and zero-based indices. |
| Table S9 Part A and Fig. S17a–b | [verification](verification/README.md) separates training schedules, likelihood changes and post-hoc interval widening. |
| Supplementary combined controls | [C1 and C3](verification_controls/C1_C3.md) and [C2](verification_controls/C2.md) use epoch 178 with discrepancy SD 0.48 m. This learned-prior three-case run has a pooled online speed ratio of 156.3. |
| Additional diagnostics | [diagnostics](diagnostics/README.md) compares surrogate and simulator errors at the same observation densities and examines the prior subspace. These additional analyses have their own estimands. |

### Read the protocols

The synthetic dataset contains 150 training and 15 model-selection/evaluation cases. Both original checkpoints used those 15 cases for selection. Cases 50, 105 and 160 illustrate the three scenarios. The main forward checkpoint at epoch 96 predates the start of physics penalties at epoch 120. The cosine-ramp experiment uses a separate epoch-178 checkpoint. The learned-prior layout differs from the common IDW layout. Comparisons across these layouts conflate changes in the prior and observations.

- The A1 joint fits used 231 direct ln K observations, 0, 300 or 900 heads, 64 basis modes, 500 updates, 200 posterior draws and three seeds. The K-only control omits the head term even at positive nominal head counts. A3 reuses nine A1 centre fits, so the expanded run table has 540 entries from 531 distinct fits.
- Head RMSE in the main density experiment scores the posterior mean of surrogate head predictions. For each seed, percentage reduction is 100 times one minus the ratio of mean case RMSEs. Head MSE skill uses the ratio of mean squared case RMSEs. The reported estimates average the three seed statistics. Observation density and skill use different denominators. A positive reduction means lower error.
- At 300 heads the main joint fit gives a 7.51% head RMSE reduction and about 0.61% ln K reduction. At 900 heads the head reduction is 16.31% and ln K RMSE rises slightly relative to 300. At 40 direct observations and prior amplitude 1.00, 300 heads increase ln K RMSE by 11.44% in the baseline. The combined epoch-178 and discrepancy control yields a 1.78% reduction.
- In the A and direct-density tables, `coverage95` uses mean ± 1.96 population SD and `qcoverage95` uses empirical quantiles. Both are fractions computed over 22,500 cells. Columns ending in `_pct` are percentages. The multi-method tables distinguish per-method head predictions from MODFLOW re-evaluation. Low ln K coverage limits interpretation of nominal intervals.

### Fit again

The root [requirements](../requirements.txt) describe the baseline environment. Several fitting routines use CUDA graphs. The A and direct-density archives used Python 3.14.3, PyTorch 2.11.0 with CUDA 12.8, Pyro 1.9.1 and NumPy 2.5.3. The C controls used Python 3.11.14, PyTorch 2.9.1 with CUDA 12.8 and NumPy 2.3.5. The protocol JSON files record the archived settings. GPU kernels, timing and numerical precision can vary. For solver-dependent experiments set `MF6_EXE` to an absolute MODFLOW 6 executable path or place `mf6` on PATH. The solver used here was 6.7.0.

```sh
python -B R3/exp_ac/run_block_a_coverage_and_sensitivity.py
python -B R3/exp_ac/run_block_c_modern_baselines.py
python -B R3/exp_nk/run_nk_density_sensitivity.py
```

These commands write under the respective ignored `runs/` directories. Add `--resume` to reuse completed fits or `--summarize` to check complete run outputs. The direct-density script reads the archived A1 layout and scores. The C script includes historical comparator arrays for reproducing the U-Net control. See the linked experiment guides for the other fitting commands. Large training workspaces and solver scratch files are regenerated locally.
