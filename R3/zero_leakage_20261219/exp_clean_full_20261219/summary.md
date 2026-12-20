# WR118289R3 · Synthetic results by manuscript table and figure

The headings follow the final manuscript and supporting information (SI). Source filenames and machine-readable keys preserve the original experiment labels. The links lead to numerical results and diagnostics. Full posterior grids and marginal samples are omitted.

**Restricted material.** Table 4 (Section 3.6) compares industrial-park field hindcasts. Table S7 describes the complete industrial-park workflow and monitoring controls. This archive excludes all site data, identifiers and associated files.

## Table 1 · Experimental configuration matrix (Section 2.8)

| Synthetic experiment | Prior and forward model | Scope |
| --- | --- | --- |
| Shared-target posterior comparison | Learned prior, 64 modes, epoch-144 U-Net | Cases 50, 105 and 160 |
| Observation density and discrepancy | IDW or constant prior, epoch-144 U-Net and MODFLOW 6 | 15 held-out cases |
| Inversion methods | Common layout for Table 3 and representative layout for Table S6 | 15 and 3 cases, respectively |
| Forward and boundary controls | Fixed ln K for forward tests, learned prior for boundary tests | 15 forward cases and 3 boundary cases |
| Variational guides | IDW or learned prior, epoch-144 U-Net | 3 cases, 3 seeds, 72 fits |

### [Frozen inputs · 22,500 cells · h (m)](../exp_diag_clean_20261219/frozen.json)

| Parameter | Value | Parameter | Value |
| --- | ---: | ---: | ---: |
| Fit / validation / refit / test | 120 / 30 / 150 / 15 | Test overlap | 0 |
| Forward / prior epochs | 144 / 13 | σh / σlnK | 0.30 / 0.20 |
| σdisc / σeff (m) | 0.5621683 / 0.6372073 | ρ / ℓc / rank | 0.18 / 12 / 64 |
| Common / representative layout seeds | 20260926 / 20261544 | Paired seeds | 20260927–20260929 |
| SVI updates / draws | 500 / 200 | Skill | 1 − Σᵢ RMSEᵢ,ₙ² / Σᵢ RMSEᵢ,₀² |
| G95 / ET95 | μ ± 1.96 SD / P2.5–P97.5 | Reduction (%) | 100 × (1 − Σᵢ RMSEᵢ,₃₀₀ / Σᵢ RMSEᵢ,₀) |
| Fig. S13 · (σlnK, σh) | α × (0.20, 0.30) | Table S9, part A · mean h / mean ln K | 64 / 200 draws |
| MF6 input | exp(mean ln K) | ± SD | 3 seeds, ddof = 1 |

## [Table 2 · Shared-target SVI vs. NUTS (Section 3.3) · 5,000 draws per fit](tables/Table1.csv)

| Case | Method | ln K RMSE | R² | SD | ET95 % | G95 % | h RMSE | h R² | h SD | h ET95 % | MF6 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | SVI | 0.91018 | 0.71310 | 0.08611 | 21.24 | 21.28 | 0.68458 | 0.95705 | 0.02142 | 3.88 | 0.26253 |
| 50 | NUTS | 0.91059 | 0.71284 | 0.08847 | 20.93 | 20.91 | 0.68464 | 0.95704 | 0.02159 | 3.76 | 0.26321 |
| 105 | SVI | 1.10388 | 0.64363 | 0.08460 | 15.24 | 15.24 | 0.74209 | 0.92625 | 0.02844 | 6.15 | 0.34799 |
| 105 | NUTS | 1.10504 | 0.64288 | 0.08774 | 15.14 | 15.11 | 0.74213 | 0.92624 | 0.02893 | 6.28 | 0.35064 |
| 160 | SVI | 0.73538 | 0.57002 | 0.08385 | 27.49 | 27.52 | 0.35983 | 0.98125 | 0.03416 | 13.34 | 0.20750 |
| 160 | NUTS | 0.73451 | 0.57103 | 0.08727 | 27.08 | 27.14 | 0.36056 | 0.98118 | 0.03398 | 13.38 | 0.20792 |

### Fig. 5 · Case 160 reconstruction and marginals

The two Case 160 rows above summarize the channelized reconstruction. Panels a–e show the reference, posterior means and standard deviations. Panel f compares latent marginals. See the [Case 160 fit records](m1/160/) and [coefficient diagnostics](m1/160/figure_source_data/mcmc_diagnostics.csv).

### [NUTS · 4 × (1,000 + 2,000) per case](tables/Table1_diagnostics.csv)

Table 2 uses the warmed Case 50 SVI time (6.69 s). The diagnostics below retain the initial time. The next table gives both pooled comparisons.

| Case | Max R̂ | Min ESS | Divergences | Max abs. r | SVI s | NUTS s | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1.00020 | 6917.61035 | 0 | 0.69288 | 14.70720 | 962.07527 | 65.41527 |
| 105 | 1.00052 | 6802.81641 | 0 | 0.74841 | 5.19456 | 1015.40176 | 195.47388 |
| 160 | 1.00034 | 6497.91162 | 0 | 0.69045 | 7.57400 | 1209.47756 | 159.68812 |

### [Online timing · 3 cases](m1/50/svi_warm_timing.json)

| SVI | SVI s | NUTS s | Speedup |
| --- | ---: | ---: | ---: |
| Original | 27.47576 | 3186.95459 | 115.99150 |
| 50 warmed | 19.46012 | 3186.95459 | 163.76848 |

## Fig. 8 · SVI spread–error and Fig. S19 · NUTS spread–error

Both figures use a 3×3 layout (a–i). Rows show Case 50 (a–c), Case 105 (d–f) and Case 160 (g–i). Columns show posterior SD of ln K, absolute reconstruction error and their scatterplot. Filter the [per-case statistics](tables/Fig5_spread_5000.csv) to `variable=lnK` and select `SVI` for Fig. 8 or `NUTS` for Fig. S19.

### [Three-case means and additional head diagnostics](tables/Fig5_spread_5000_means.csv)

| Method | Field | Pearson r | CV SD | CV error | Jaccard 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVI | lnK | 0.07026 | 0.04654 | 0.94918 | 0.08437 |
| SVI | head | 0.23716 | 0.51543 | 0.79205 | 0.08620 |
| NUTS | lnK | 0.29990 | 0.16625 | 0.94938 | 0.14612 |
| NUTS | head | 0.27746 | 0.49399 | 0.79293 | 0.08953 |

## [Fig. S4 · Case 160 and companion results for Cases 50 and 105 · K ≥ P75](tables/FigS4.csv)

| Case | Method | ln K MAE | h MAE | Jaccard | Median SD | Mean width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | SVI | 0.65591 | 0.53571 | 0.55461 | 0.08617 | 0.33717 |
| 50 | NUTS | 0.65540 | 0.53562 | 0.55306 | 0.08613 | 0.34643 |
| 105 | SVI | 0.83212 | 0.55543 | 0.52742 | 0.08454 | 0.33133 |
| 105 | NUTS | 0.83355 | 0.55573 | 0.52532 | 0.08437 | 0.34393 |
| 160 | SVI | 0.51642 | 0.29554 | 0.52697 | 0.08386 | 0.32832 |
| 160 | NUTS | 0.51594 | 0.29572 | 0.53052 | 0.08446 | 0.34152 |

## [Fig. S7 · Diagonal vs. full-rank Gaussian guides · 72 fits · 1,500 steps · 256 h draws](tables/FigS8_guides.csv)

| Layout | Prior | Nₕ | Guide | ln K RMSE | SD | G95 % | r | h RMSE | MF6 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| common | idw | 0 | diagonal | 1.05019 | 0.08689 | 18.20 | 0.07590 | 0.64445 | 0.47380 |
| common | idw | 0 | fullrank | 1.05021 | 0.08905 | 18.23 | 0.22996 | 0.64447 | 0.47393 |
| common | idw | 300 | diagonal | 1.04119 | 0.08426 | 17.21 | 0.08309 | 0.60645 | 0.45369 |
| common | idw | 300 | fullrank | 1.04121 | 0.08583 | 17.15 | 0.21888 | 0.60642 | 0.45364 |
| representative | idw | 300 | diagonal | 1.04208 | 0.08419 | 17.32 | 0.07251 | 0.60725 | 0.39733 |
| representative | idw | 300 | fullrank | 1.04207 | 0.08657 | 17.27 | 0.24262 | 0.60725 | 0.39759 |
| representative | learned | 300 | diagonal | 0.91674 | 0.08434 | 21.16 | 0.09820 | 0.59591 | 0.27349 |
| representative | learned | 300 | fullrank | 0.91672 | 0.08673 | 20.86 | 0.29472 | 0.59592 | 0.27366 |

## [Table S6 · Nine methods on Cases 50, 105 and 160](tables/Table2_complete_by_case.csv)

The [three-case means](tables/Table2_complete.csv) below use the nine methods in Table S6. Exclude `randomized_map` from the 30 archived case rows to select these 27 rows. The historical nine-method flag uses a different set.

**Fig. 6** compares Joint SVI, ES-MDA, KL-DNN, VI-DGP and PICD with the synthetic truth in the three cases. Fig. S18 shows the classical baselines. The final two columns below use the common MODFLOW 6 solver for all methods.

| Method | h source | ln K RMSE | R² | SD | G95 % | h RMSE | h R² | MF6 RMSE | MF6 R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IDW | forward150 | 1.05821 | 0.52489 | — | — | 0.65390 | 0.94599 | 0.48302 | 0.96627 |
| GP kriging | forward150 | 1.07972 | 0.48440 | — | — | 0.66861 | 0.94398 | 0.51441 | 0.96793 |
| 1-pass ES | forward150 | 1.04320 | 0.53741 | — | — | 0.60802 | 0.95315 | 0.41332 | 0.97683 |
| PINN-MAP | PINN-MAP | 1.06919 | 0.51716 | — | — | 0.62219 | 0.95011 | 0.46421 | 0.97006 |
| ES-MDA | forward150_draw_mean | 0.92137 | 0.63882 | 0.07999 | 19.35 | 0.60114 | 0.95402 | 0.29594 | 0.98847 |
| VI-DGP | forward150_draw_mean | 1.31094 | 0.26711 | 0.11008 | 15.19 | 0.62973 | 0.94999 | 0.57068 | 0.95859 |
| KL-DNN | kldnn | 0.92969 | 0.63288 | 0.08443 | 20.22 | 0.45478 | 0.97287 | 0.30731 | 0.98821 |
| PICD | picd | 1.02548 | 0.55158 | — | — | 0.26994 | 0.99116 | 0.30971 | 0.98788 |
| Joint SVI | forward150_draw_mean | 0.91678 | 0.64210 | 0.08287 | 20.59 | 0.59509 | 0.95486 | 0.27649 | 0.99010 |

## [Table 3 · Modern inversion methods on 15 held-out cases (Section 3.3)](tables/TableS6_15cases.csv)

Each case has 231 direct ln K observations and 300 heads. The seven rows below correspond to Table 3 and Fig. S16. The [per-case file](tables/TableS6_by_case.csv) also contains 15 sensitivity runs with `method=constant_1.00`. Exclude those runs for the 105 reported case rows.

| Method | Fits/case | ln K RMSE | R² | SD | G95 % | h RMSE | h R² | MF6 RMSE | MF6 R² | s | Timing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint SVI · IDW | 3 | 0.91650 | 0.51047 | 0.08414 | 20.00 | 0.49223 | 0.96718 | 0.41247 | 0.97739 | 1.02837 | retimed |
| SVI · constant 0.18 | 3 | 1.20007 | 0.07286 | 0.08386 | 11.06 | 0.50715 | 0.96527 | 0.42661 | 0.97584 | 1.03111 | new |
| ES-MDA | 1 | 0.91716 | 0.50971 | 0.08034 | 18.78 | 0.49436 | 0.96693 | 0.41563 | 0.97689 | 0.90600 | new |
| Randomized MAP | 1 | 0.91693 | 0.50978 | 0.08572 | 19.87 | 0.49229 | 0.96718 | 0.41205 | 0.97742 | 35.89550 | new |
| VI-DGP | 1 | 1.11542 | 0.26997 | 0.10760 | 17.07 | 0.50968 | 0.96514 | 0.49536 | 0.96634 | 5.84563 | new |
| KL-DNN | 1 | 0.91295 | 0.51580 | 0.08599 | 19.72 | 0.37067 | 0.98113 | 0.32346 | 0.98629 | 0.18463 | archived |
| PICD | 1 | 0.90135 | 0.52691 | — | — | 0.21135 | 0.99425 | 0.27120 | 0.99002 | 7.31603 | archived |

## [Fig. 7 · Controlled forward-surrogate ablation](../exp_clean_ablations_20261219/forward_ablation_scenario.csv)

The CNN, Encoder–Decoder, data-only U-Net and PDE-only U-Net were selected at epochs **130, 76, 104 and 128**, respectively. Each used the 120/30 split and a 150-case refit. The [90 case rows](../exp_clean_ablations_20261219/forward_ablation_cases.csv) include the epoch-144 main model and the hard-BC control alongside those four models.

| Scenario | Data-only residual | PDE-only residual | Ratio |
| --- | ---: | ---: | ---: |
| Smooth | 54,288.54 | 378.31 | 143.50× |
| Mixed-scale | 83,064.06 | 494.54 | 167.96× |
| Channelized | 10,153.78 | 117.20 | 86.64× |
| All 15 cases | 49,168.79 | 330.02 | 148.99× |

The ratios divide the data-only mean squared flow-balance residual by the PDE-only mean. The reduction was **87–168×** across scenarios and **149×** pooled. Using the epoch-144 soft-BC model as the denominator (429.19) gives **115×** pooled. See the [unrounded results](../exp_clean_ablations_20261219/forward_ablation_summary.json).

## [Figs. S8 and S14 · Controlled hard-BC ablation](../exp_clean_ablations_20261219/hardbc_clean_3case.csv)

Fig. S8 shows the channelized case (160). Fig. S14 covers Cases 50, 105 and 160. Each case used hard BC (epoch 187), soft BC (epoch 144) and data only (epoch 104). For each fit, the surrogate and MODFLOW 6 used the same 64 draws selected from 512 SVI samples. The [summary](../exp_clean_ablations_20261219/hardbc_clean_summary.json) counts **576** paired draw evaluations (3 × 3 × 64) and 9 runs at posterior mean ln K, for 585 MODFLOW 6 runs.

## [Constant prior · 15 cases × 3 seeds](tables/constant.csv)

| ρ | ln K 0 | ln K 300 | h 0 | h 300 | MF6 0 | MF6 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.18000 | 1.20766 | 1.20007 | 0.54006 | 0.50715 | 0.47156 | 0.42661 |
| 1.00000 | 1.38753 | 1.34401 | 0.57478 | 0.51519 | 5.12450 | 1.76852 |

## [Fig. 4 · IDW · 15 cases · seed 20260927](tables/Fig4_density_9pts.csv)

| Nₕ | ln K RMSE | R² | SD | G95 % | h RMSE | h R² | h skill | MF6 RMSE | MF6 R² | MF6 skill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.92332 | 0.50264 | 0.08658 | 20.85511 | 0.52573 | 0.96290 | 0.00000 | 0.42278 | 0.97565 | 0.00000 |
| 10 | 0.92277 | 0.50346 | 0.08584 | 20.71496 | 0.52425 | 0.96307 | 0.00561 | 0.41859 | 0.97602 | 0.01810 |
| 25 | 0.92157 | 0.50476 | 0.08684 | 20.92978 | 0.52230 | 0.96336 | 0.01330 | 0.41946 | 0.97599 | 0.01209 |
| 50 | 0.92058 | 0.50563 | 0.08675 | 20.89422 | 0.51895 | 0.96377 | 0.02482 | 0.41708 | 0.97638 | 0.02695 |
| 100 | 0.91881 | 0.50762 | 0.08615 | 20.73185 | 0.51322 | 0.96453 | 0.04519 | 0.40560 | 0.97768 | 0.07800 |
| 200 | 0.91676 | 0.50995 | 0.08492 | 20.29304 | 0.50214 | 0.96595 | 0.08449 | 0.40556 | 0.97796 | 0.08136 |
| 300 | 0.91609 | 0.51088 | 0.08411 | 19.99111 | 0.49219 | 0.96719 | 0.11833 | 0.41056 | 0.97756 | 0.05976 |
| 500 | 0.91649 | 0.51082 | 0.08248 | 19.22430 | 0.47480 | 0.96943 | 0.17834 | 0.42468 | 0.97605 | -0.00635 |
| 900 | 0.92391 | 0.50367 | 0.07959 | 17.77422 | 0.44588 | 0.97300 | 0.27356 | 0.47109 | 0.96935 | -0.28330 |

## [Fig. 4 · 15 cases × 3 seeds](tables/Fig4_3seed.csv)

| Nₕ | ln K RMSE | SD | G95 % | h RMSE | h skill | MF6 RMSE | MF6 skill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.92324 ± 0.00025 | 0.08652 ± 0.00015 | 20.845 ± 0.014 | 0.52604 ± 0.00029 | 0.00000 ± 0.00000 | 0.42342 ± 0.00092 | 0.00000 ± 0.00000 |
| 300 | 0.91650 ± 0.00035 | 0.08414 ± 0.00017 | 20.002 ± 0.032 | 0.49223 ± 0.00004 | 0.11914 ± 0.00072 | 0.41247 ± 0.00204 | 0.05586 ± 0.00366 |
| 900 | 0.92396 ± 0.00019 | 0.07927 ± 0.00047 | 17.680 ± 0.125 | 0.44567 ± 0.00023 | 0.27491 ± 0.00142 | 0.47236 ± 0.00125 | -0.28457 ± 0.01011 |

## [Table S8 · 15 cases × 3 seeds · 0 → 300 h](tables/TableS8_nk.csv)

| Mode | Nₖ | ρ | ln K 0 | ln K 300 | Reduction % | ln K improved /15 | h 0 | h 300 | h skill | MF6 0 | MF6 300 | MF6 skill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 40 | 0.18000 | 1.28987 | 1.23429 | 4.309 ± 0.030 | 14 | 0.59989 | 0.50275 | 0.29153 | 0.86537 | 0.76480 | 0.22865 |
| base | 100 | 0.18000 | 1.13700 | 1.10644 | 2.688 ± 0.068 | 14 | 0.56356 | 0.49923 | 0.20694 | 0.68329 | 0.62876 | 0.14923 |
| base | 231 | 0.18000 | 0.92324 | 0.91650 | 0.730 ± 0.050 | 13 | 0.52604 | 0.49223 | 0.11914 | 0.42342 | 0.41247 | 0.05586 |
| base | 40 | 1.00000 | 1.29310 | 1.41099 | -9.116 ± 0.176 | 5 | 0.60181 | 0.40226 | 0.54435 | 0.87310 | 1.01710 | -0.37263 |
| base | 100 | 1.00000 | 1.13868 | 1.12437 | 1.257 ± 0.081 | 9 | 0.56435 | 0.45703 | 0.33091 | 0.68566 | 0.64209 | 0.08946 |
| base | 231 | 1.00000 | 0.92418 | 0.91796 | 0.672 ± 0.106 | 11 | 0.52618 | 0.48118 | 0.15486 | 0.42490 | 0.40335 | 0.10845 |
| eff | 40 | 1.00000 | 1.29310 | 1.26508 | 2.167 ± 0.059 | 11 | 0.60181 | 0.46821 | 0.38987 | 0.87310 | 0.79481 | 0.20529 |

## [Table S8 · Nₖ 40 · ρ 1.00 · paired reductions](tables/TableS8_sparse_paired.csv)

| RMSE | Base % | Eff % | Eff − base (pp) | Seed SD (pp) | Base improved /15 | Eff improved /15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k | -9.11634 | 2.16693 | 11.28327 | 0.18177 | 5 | 11 |
| head | 33.15801 | 22.19879 | -10.95922 | 0.09285 | 15 | 15 |
| mf6 | -16.49821 | 8.96656 | 25.46477 | 1.56756 | 7 | 9 |

## [Table S8 · Nₖ 40 · ρ 1.00 · reductions by seed (%)](tables/TableS8_by_seed.csv)

| Seed | ln K base | ln K eff | h base | h eff | MF6 base | MF6 eff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20260927 | -9.23450 | 2.21930 | 33.47618 | 22.42718 | -18.25388 | 7.31139 |
| 20260928 | -8.91384 | 2.17819 | 33.13826 | 22.27467 | -14.64846 | 9.20093 |
| 20260929 | -9.20067 | 2.10331 | 32.85960 | 21.89453 | -16.59229 | 10.38737 |

## [Fig. S13 · 3 cases × 3 seeds · 300 h](tables/FigS13_sensitivity.csv)

| ρ | ℓc | α | ln K RMSE | R² | SD | G95 % | h RMSE | h R² | MF6 RMSE | MF6 R² | h G95 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.18000 | 12 | 1.00000 | 1.04181 | 0.53426 | 0.08431 | 17.20 | 0.60586 | 0.95200 | 0.45839 | 0.97308 | 6.91 |
| 0.50000 | 12 | 1.00000 | 1.04018 | 0.53499 | 0.09846 | 19.68 | 0.59919 | 0.95280 | 0.46538 | 0.97210 | 8.24 |
| 1.00000 | 12 | 1.00000 | 1.04033 | 0.53458 | 0.10074 | 20.09 | 0.59859 | 0.95287 | 0.46770 | 0.97162 | 8.75 |
| 1.50000 | 12 | 1.00000 | 1.04023 | 0.53468 | 0.10106 | 20.07 | 0.59854 | 0.95289 | 0.46843 | 0.97154 | 8.83 |
| 0.18000 | 6 | 1.00000 | 1.04005 | 0.53525 | 0.08512 | 17.55 | 0.60946 | 0.95143 | 0.45297 | 0.97377 | 6.92 |
| 0.18000 | 24 | 1.00000 | 1.04488 | 0.53129 | 0.06442 | 13.25 | 0.60679 | 0.95196 | 0.44954 | 0.97436 | 5.43 |
| 1.00000 | 6 | 1.00000 | 1.04083 | 0.53183 | 0.09831 | 19.56 | 0.59950 | 0.95277 | 0.46866 | 0.97202 | 9.04 |
| 1.00000 | 24 | 1.00000 | 1.03742 | 0.53734 | 0.09162 | 18.28 | 0.60084 | 0.95276 | 0.44434 | 0.97473 | 7.90 |
| 0.18000 | 12 | 0.50000 | 1.03959 | 0.53575 | 0.04793 | 10.10 | 0.60076 | 0.95265 | 0.46169 | 0.97263 | 3.95 |
| 0.18000 | 12 | 2.00000 | 1.04468 | 0.53221 | 0.12716 | 25.38 | 0.61683 | 0.95042 | 0.45643 | 0.97316 | 10.35 |

## [Table S9, part A · Fig. S17a · 3 cases × 3 seeds × 64 draws · RMSE (m)](tables/TableS9_mf6_64draws.csv)

| Mode | Nₕ | Surrogate RMSE(mean h) | MF6 RMSE(mean h) | MF6 at mean ln K | Draw discrepancy | Pooled discrepancy | MF6 ET95 % | Surrogate mean(draw RMSE) | MF6 mean(draw RMSE) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0 | 0.64467 | 0.47612 | 0.47511 | 0.58054 | 0.58116 | 18.39358 | 0.64565 | 0.48057 |
| base | 300 | 0.60542 | 0.45838 | 0.45839 | 0.68713 | 0.68776 | 23.56296 | 0.60645 | 0.46330 |
| base | 900 | 0.54273 | 0.51306 | 0.51611 | 0.86239 | 0.86297 | 18.07605 | 0.54381 | 0.51606 |
| eff | 0 | 0.64467 | 0.47612 | 0.47511 | 0.58054 | 0.58116 | 18.39358 | 0.64565 | 0.48057 |
| eff | 300 | 0.63395 | 0.46522 | 0.46565 | 0.60857 | 0.60918 | 20.06963 | 0.63496 | 0.47013 |
| eff | 900 | 0.61566 | 0.43067 | 0.43199 | 0.64897 | 0.64970 | 22.64840 | 0.61669 | 0.43604 |

## [MF6 · all chunks](checks/mf6_by_group.csv)

| Group | Attempts | Initial failures | Final | Normal | Max abs. budget % | Min h | Max h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| truth | 15 | 0 | 15 | 15 | 0.01000 | -1.68881 | 11.86009 |
| frozen | 318 | 0 | 318 | 318 | 0.02000 | -0.06255 | 11.86009 |
| benchmark | 78 | 0 | 78 | 78 | 0.01000 | 1.00000 | 11.67470 |
| classical | 15 | 0 | 15 | 15 | 0.02000 | 1.00000 | 11.67470 |
| constant | 180 | 0 | 180 | 180 | 0.03000 | -5.03940 | 1938.59781 |
| modern | 45 | 0 | 45 | 45 | 0.02000 | -1.13139 | 11.86009 |
| draws | 2880 | 0 | 2880 | 2880 | 0.03000 | 1.00000 | 11.67470 |
| sweep | 660 | 3 | 657 | 657 | 0.02000 | -65.29335 | 11.86009 |
| All | 4191 | 3 | 4188 | 4188 | 0.03000 | -65.29335 | 1938.59781 |

## [MF6 · Table S8 · base · Nₖ 40 · ρ 1 · 300 h · outer/inner 25/50 → 250/500 · DVCLOSE 10⁻⁵](checks/mf6_retries.csv)

| Case | Seed | Min h | Max h | RMSE | Max abs. Δ vs direct (m) | RMSE vs direct (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 107 | 20260927 | -57.04196 | 11.80497 | 1.27582 | 6.6e-06 | 6.51e-07 |
| 107 | 20260928 | -49.58375 | 11.80497 | 1.17651 | 5.74e-06 | 5.8e-07 |
| 107 | 20260929 | -65.29335 | 11.80497 | 1.34630 | 6.03e-06 | 5.43e-07 |

## [MF6 · Additional constant-prior sensitivity check · Case 54 · ρ = 1](tables/TableS6_case54_direct.csv)

| Nₕ | Seed | Max h | h RMSE | MF6 RMSE | Max abs. Δ vs direct (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 20260927 | 1278.65155 | 0.56990 | 54.20397 | 1.12e-05 |
| 0 | 20260928 | 1938.59781 | 0.57232 | 80.62506 | 1.04e-05 |
| 0 | 20260929 | 1712.57847 | 0.57033 | 71.49221 | 8.25e-06 |
| 300 | 20260927 | 373.42132 | 0.52773 | 16.62636 | 8.12e-06 |
| 300 | 20260928 | 476.54879 | 0.52743 | 20.91177 | 9.87e-06 |
| 300 | 20260929 | 473.37292 | 0.52892 | 20.78290 | 8.48e-06 |

## [Verification of the original benchmark runs](checks/verification.json)

The counts below describe the full synthetic runs before exclusion of large caches. They exclude the separate controlled ablations.

| Check | Value | Check | Value |
| --- | ---: | ---: | ---: |
| [Truth exact](physical/truth.csv) | 15/15 | [Final convergence](checks/mf6_runs.csv) | 100% |
| [MF6 binary matches](checks/chunk3b_frozen.csv) | 270/270 | Fig. 4 reused / max abs. Δ | 45 / 0 |
| [Nested fits](m3/nested_fits.csv) / reused | 540 / 90 | Eff new / K-only shared | 45 / 45 |
| [Fig. S13 fits](tables/FigS13_fits.csv) / shared | 90 / 18 | New fits / new MF6 | 657 / 3537 |
| [Table S9, part A draw rows](physical/draws.csv) / unique / shared | 3456 / 2880 / 576 | Max posterior replay Δ | 0.00000 |
| [Grid score Δ](m3/sweep.json) | 0 | [Table S8 aggregation Δ](m3/nk_s8.csv) | 9.63e-15 |
| [Fig. S7 fits](tables/FigS8_all.csv) | 72 | [Fig. S16 fields](tables/FigS16_fields.csv) | 210 |
| [Three-case archive rows, including randomized MAP](tables/Table2_complete_by_case.csv) | 30 | [Dependency rows](tables/Table2_classical_dependency.csv) | 12 |
| [15-case archive rows, including the ρ = 1 control](tables/TableS6_by_case.csv) | 120 | [IDW retimed](m2/idw_timing.csv) | 45 |
| Retiming max ln K RMSE Δ | 1.31e-06 | Retiming max h RMSE Δ | 1.64e-06 |
| NUTS chains / retained | 12 / 24000 | [Matched draws](m1/replay.csv) | 30000 |
| NPZ / numeric arrays | 2459 / 29773 | Array elements | 553867550 |
| HDS cells | 94230000 | Nonfinite · arrays / HDS / tables | 0 / 0 / 0 |

## [Synthetic diagnostics](../exp_diag_clean_20261219/synthetic.json)

| Source | N | Metric | Value |
| --- | ---: | ---: | ---: |
| [Forward 150](../exp_diag_clean_20261219/heldout.csv) | 15 | h RMSE | 0.49598 |
| [Prior 150](../exp_diag_clean_20261219/heldout.csv) | 15 | ln K RMSE | 0.80779 |
| [IDW · base / eff](../exp_diag_clean_20261219/synthetic_means.csv) | 15 | Paired seeds | 3 |
