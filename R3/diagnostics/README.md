# Additional density and prior diagnostics

These checks use the 15 synthetic evaluation cases at epoch 96, with 231 direct ln K observations and prior amplitude 0.18. Each density has three seeds per case. The CSVs are additional diagnostic results, separate from the main density table and the three-case, 64-draw discrepancy tests.

| Head RMSE in metres, mean across fits | 0 heads | 300 heads | 900 heads |
| --- | ---: | ---: | ---: |
| U-Net, posterior mean head over 200 draws | 0.517606 | 0.478720 | 0.433180 |
| MODFLOW 6 at exp(mean ln K) | 0.423424 | 0.414516 | 0.468024 |
| U-Net, mean head over the first eight draws | 0.517835 | 0.478803 | 0.432948 |
| MODFLOW 6, mean head over the same eight draws | 0.424628 | 0.415533 | 0.469117 |

The point estimate and the mean of nonlinear forward predictions are different quantities. The four- and eight-draw comparisons use matching latent draws, with limited Monte Carlo precision. The first 300-head simulator comparison reproduces all 45 matching Table S6 joint IDW fits. The additional 900-head point calculation increases simulator RMSE by 10.53% relative to zero heads, even as the surrogate decreases its error. A surrogate head gain alone cannot establish a physical head gain.

[summary.csv](summary.csv) reports ratios of the pooled means, leave-one-case-out ranges and counts after averaging seeds within a case. The manuscript's density tables average seed-specific ratios, giving slightly different unrounded values. [by_case.csv](by_case.csv) preserves individual case comparisons. The prior analysis projects the known truth onto a fixed affine subspace with and without an intercept. Its error floor uses the simulated truth and cannot be treated as achievable inference accuracy.

## Recompute

Install the root Python dependencies and MODFLOW 6.7.0, set `MF6_EXE` to the executable or put `mf6` on PATH. Run from the repository root.

```sh
python -B R3/diagnostics/density_mf6.py
python -B R3/diagnostics/paired_replay.py
python -B R3/diagnostics/summary.py
python -B R3/diagnostics/prior_geometry.py
```

The first two commands perform 135 and 1,080 simulator runs. The paired replay also uses the frozen PyTorch network. The summaries are written under `runs/`. The bundled `subset/` contains only the required posterior arrays. `mf6_inputs/` contains synthetic solver input decks and reference heads. No release download is needed for this check.
