# Synthetic inversion benchmarks

This directory contains the full synthetic prediction grids and the method implementations behind Table 2, Table S6 and the spatial comparisons in Figs. 8, S16 and S18. All commands below run from the repository root.

## Verify the published results

Use Python 3.10 or later with NumPy. The verifier loads the synthetic reference dataset from `WR_rebuild/outputs/mf6_highcontrast_physics_surrogate/data/mf6_pilot_dataset.npz`. It works on CPU without MODFLOW or PyTorch.

```sh
python R3/benchmarks/verify.py
```

The script checks 177 fits, 117 case rows, 15 layout–method summaries and 15 pairs of forward predictions. It recomputes RMSE, R², mean ln K SD, interval coverage and the discrepancy between method and simulator heads where available. It checks case counts, ranking statements and paired wins. Timing checks only aggregate recorded times. The command reads existing predictions without retraining or rerunning the flow solver.

| File | Contents |
| --- | --- |
| [results/fits.csv](results/fits.csv) | Individual runs. The zero-based `index` selects a grid in the NPZ for `method_id`. |
| [results/comparison_by_case.csv](results/comparison_by_case.csv) | Case-level scores for the 15-case, six-method comparison and the three-case, nine-method comparison. |
| [results/comparison_means.csv](results/comparison_means.csv) | Unweighted means of case scores within each layout. |
| [exp_kldnn/forward_15cases.csv](exp_kldnn/forward_15cases.csv) | Forward predictions using true conductivity as input. |
| [exp_kldnn/comparison_by_case.csv](exp_kldnn/comparison_by_case.csv) and [comparison_means.csv](exp_kldnn/comparison_means.csv) | Extended modern-method diagnostics, including a separate randomized MAP run with the U-Net. |
| [exp_vidgp_picd/verified_fits.csv](exp_vidgp_picd/verified_fits.csv) | Earlier per-fit diagnostic ledger for the shared U-Net, VI-DGP and PICD. This includes single-seed controls and U-Net randomized MAP. Use `results/` for the final tables, which include PCA–MLP KL-DNN. |

Each method NPZ stores lossless byte planes for compact distribution. The helper below restores the original floating-point precision. The stacks have shape `(fits, 150, 150)`. Blank cells indicate unavailable values.

```python
from R3.benchmarks.verify import RESULTS, grids, read_csv

row = next(r for r in read_csv(RESULTS / "fits.csv")
           if r["layout"] == "figure8_learned" and r["case_id"] == "160"
           and r["method_id"] == "kldnn")
fields = grids(row["method_id"])
logk = fields["logk_mean"][int(row["index"])]
```

## Interpretation

Each observation layout provides 231 direct ln K and 300 head values. Method-specific outputs are `head_mean`. The independent `mf6_head` grid comes from one MODFLOW 6 simulation at exp(mean ln K) or the deterministic point estimate. Table S9 uses a separate draw-averaged protocol. Scores include all 22,500 grid cells, including observations and prescribed-head boundaries. Coverage is the percentage of cells where true ln K lies within the estimated mean ± 1.96 marginal SDs of the posterior or ensemble. The additional `qcoverage95_pct` column in the extended diagnostics uses the 2.5th and 97.5th sample percentiles.

* **Table S6** uses `common_idw` for cases 50–54, 105–109 and 160–164. IDW-SVI (`a1`), ES-MDA, KL-DNN and PICD use the same IDW prior and 64-mode basis. Constant-prior SVI (`a2`) uses the training mean and VI-DGP uses a training-only generative prior. Each SVI row averages three scores per case before averaging cases. Each modern comparator has one run per case.
* **Table 2** uses `figure8_learned` for cases 50, 105 and 160. Joint SVI (`learned`), ES-MDA and KL-DNN share the learned prior. PICD uses IDW and VI-DGP retains the generative prior. The classical rows are IDW, GP kriging, one-pass ES and PINN-MAP. Their predictions are included for comparison. The three-case Joint SVI estimate uses 20 draws.
* **Comparability** is limited by the prior, observation layout and Nyström basis. The common and representative layouts use basis seeds 20260926 and 20260625, respectively. The learned prior reuses sparse conductivity and head measurements. Its inverse U-Net used evaluation-set ln K RMSE for checkpoint selection. The shared forward U-Net used all 165 cases for normalization and the same 15 evaluation cases to select epoch 96. These are within-benchmark comparisons. Differences between whole workflows cannot identify the effect of the solver alone.

## Rerun the four modern comparators

The optional fits require the dependencies in the repository requirements, a CUDA-enabled PyTorch build supporting fused Adam and CUDA graphs, the original synthetic dataset and checkpoint, and the `R3/exp_ac/block_a_inputs` and `block_c_inputs` observation archives. Place the MODFLOW 6 executable on PATH as `mf6` or set `MF6_EXE` to its absolute path. The recorded runs used MODFLOW 6.7.0 and an RTX 5060 with 8 GB. Hardware, PyTorch versions and numerical kernels can change timings and fitted scores. The recorded KL-DNN training environment appears in [training.json](exp_kldnn/training.json).

Scripts write under the corresponding method's ignored `runs/` directory. Repeating a stage replaces its local fit files. The checked-in results remain fixed. Each call to `score_rerun.py` scores fresh outputs and writes a per-case comparison under `runs/`, with changes computed as new minus archived scores.

### KL-DNN

The selected network takes the spatial mean of ln K, 64 training PCA coefficients from 99 low-pass cosine features and 22 boundary or forcing summaries. It predicts 64 PCA coefficients of head residuals after subtracting a deterministic boundary lift. Reconstruction restores the lift and fixes the left and right edges. Selection used a 120/30 internal split, then refitting used all 150 training fields. Inversion uses 40 randomized MAP members with 500 Adam steps per member.

```sh
python R3/benchmarks/exp_kldnn/train.py
python R3/benchmarks/exp_kldnn/forward.py --reference
python R3/benchmarks/exp_kldnn/forward.py
python R3/benchmarks/exp_kldnn/inverse.py
python R3/benchmarks/exp_kldnn/physical.py
python R3/benchmarks/exp_kldnn/physical.py --posterior
python R3/benchmarks/score_rerun.py kldnn
```

### VI-DGP and PICD

The Conv-VAE uses a 64-dimensional latent variable, including one coordinate for the spatial mean. Six pilot configurations used internal validation. The final VAE trained on 150 fields for 300 epochs. With the VAE and shared U-Net frozen, VI-DGP uses 750 SVI updates and 200 draws. The chosen PICD implementation jointly optimizes KLE coefficients and an initially untrained head decoder. Each forward pass applies three blocks of 24 damped local flow-relaxation steps with momentum and fixed edge heads. Selection used training case 104. The selected penalty weight was 100,000, with 200 decoder warm-up steps and 1,300 joint updates.

```sh
python R3/benchmarks/exp_vidgp_picd/run_vidgp_and_picd_benchmarks.py
python R3/benchmarks/score_rerun.py vidgp
python R3/benchmarks/score_rerun.py picd
```

For separate runs use `--stage` in sequence. VI-DGP uses `tune-vae`, `train-vae`, `tune-vi`, `vi`, then `physical-vi`. PICD uses `tune-picd` followed by `picd`. The archived [Conv-VAE weights](exp_vidgp_picd/convvae.pt) also support the [epoch-178 controls](../verification_controls/C2.md).

### ES-MDA

The implementation uses 200 members and four updates with uniform inflation 4. Each update recomputes the observational predictions and perturbs the observations independently. The ensemble-space linear system uses double precision. The archived U-Net supplies the forward map.

```sh
python R3/benchmarks/exp_vidgp_picd/es_mda.py
python R3/benchmarks/score_rerun.py es_mda
```
