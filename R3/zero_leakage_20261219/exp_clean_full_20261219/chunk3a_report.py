"""Publication tables and numerical verification for Chunk 3A."""
from tables import *
import re
def grid(header,items):
    return ['| '+' | '.join(header)+' |','| '+' | '.join(['---']+['---:']*(len(header)-1))+' |',*['| '+' | '.join(row)+' |' for row in items],'']
def val(r,key,dec=5,scale=1):
    if r.get(key) is None:return '—'
    return f'{scale*r[key]:.{dec}f}'
def pm(r,key,dec=5,scale=1):
    if r.get(key) is None:return '—'
    return val(r,key,dec,scale)+' ± '+val(r,key+'_sd',dec,scale)
def label(r):
    return {'constant_0.18':'SVI · constant ρ 0.18','constant_1.00':'SVI · constant ρ 1.00'}.get(r['method'],r['method_name'])
def guides():
    g=js(T/'FigS8_guides.json')
    section=['## Fig. S8 and Section 3.3','',
       'Each row averages nine fits across cases 50, 105 and 160 and seeds 11, 22 and 33. Each fit used 1,500 steps and 256 head draws. The zero-head fits condition on 231 ln K observations. The two Table 2 priors use matching observation locations.','']
    def name(r):return [r['layout'],r['prior'],str(r['heads']),r['guide']]
    head=['Layout','Prior','Heads','Guide']
    section+=grid(head+['ln K RMSE','R²','Mean SD','G95 (%)','Spread–error r','Mean abs. corr.','Max abs. corr.'],
         [name(r)+[val(r,'logk_rmse'),val(r,'logk_r2'),val(r,'sd_mean'),val(r,'coverage95_fraction',2,100),
          val(r,'spread_error_r'),val(r,'latent_abs_corr_offdiag_mean'),val(r,'latent_abs_corr_offdiag_max')] for r in g])
    section+=grid(head+['Head RMSE','Head R²','Mean head SD','Head ET95 (%)','Head G95 (%)','MF6 RMSE','MF6 R²'],
         [name(r)+[val(r,'head_rmse_m'),val(r,'head_r2'),val(r,'head_sd'),val(r,'head_qcoverage',2,100),val(r,'head_gcoverage',2,100),
          val(r,'mf6_rmse'),val(r,'mf6_r2')] for r in g])
    section+=['Correlations summarize the absolute off-diagonal elements of the latent correlation matrix for each fit. On the learned-prior layout, the full-rank guide increased the spread–error correlation from '+val(g[6],'spread_error_r')+' to '+val(g[7],'spread_error_r')+'. Its ln K G95 was '+val(g[7],'coverage95_fraction',2,100)+'%, well below 95%.','',
              '[Summary with SD](tables/FigS8_guides.csv) · [24 case summaries](tables/FigS8_by_case.csv) · [72 final fits](tables/FigS8_all.csv) · [500, 1,000 and 1,500 steps](m1/guide_fits.csv)','']
    return section
def s6():
    g=js(T/'TableS6_15cases_with_controls.json')
    section=['## Table S6 and Fig. S16','',
      'Fifteen common-layout test cases cover smooth (50–54), mixed (105–109) and stripe (160–164) fields. Each has 231 ln K sites. Joint fits use the first 300 of the common head sites. The last two rows use ln K only. Each SVI mean first averages the three paired seeds per case, then the 15 cases equally. The ± values give sample SD across the 15 case scores.','']
    section+=grid(['Method','Heads','Fits/case','Draws or members','ln K RMSE','ln K R²','Native head RMSE','MF6 RMSE'],
        [[label(r),str(r['heads']),str(r['fits_per_case']),str(r['members']) if r['method']!='picd' else 'point']+
         [pm(r,k) for k in ('k_rmse','k_r2','head_rmse','mf6_rmse')] for r in g])
    section+=grid(['Method','Heads','Native R²','MF6 R²','Native vs MF6 RMSE','Online s/fit','MF6 s/run','Online source'],
        [[label(r),str(r['heads']),val(r,'head_r2'),val(r,'mf6_r2'),val(r,'head_to_mf6_rmse'),pm(r,'seconds',4),val(r,'solver_s',4),r['timing']] for r in g])
    section+=grid(['Method','Heads','Mean ln K SD','ln K G95 (%)','ln K ET95 (%)','Mean head SD','Head G95 (%)'],
       [[label(r),str(r['heads']),val(r,'k_sd'),val(r,'coverage95_pct',2),val(r,'qcoverage95_pct',2),val(r,'head_sd'),val(r,'head_cov_pct',2)] for r in g])
    section+=['The 500-step IDW and constant-prior SVI fits use 200 draws per seed (20260927, 20260928 and 20260929). The constant prior is the training-only mean 0.35413646140997856. ES-MDA uses 200 members and four inflations of 4. Randomized MAP uses 40 starts and 500 Adam steps. VI-DGP uses the 300-epoch training-only Conv-VAE and 750 SVI steps with 200 draws. KL-DNN uses its own frozen forward model. PICD fits a decoder independently in each case. The shared layout fixes observations. The constant and Conv-VAE priors retain their own definitions.','',
       'Online time includes one fit and field summaries, with the observation and device buffers prepared. Offline training, file I/O and MODFLOW runs are separate. KL-DNN and PICD use archived online times. New runs used a single RTX 5060 with one timed case at a time. Solver time is elapsed time for the MF6 process and can include concurrent CPU jobs.','',
       '[Joint rows](tables/TableS6_15cases.csv) · [All rows including controls](tables/TableS6_15cases_with_controls.csv) · [120 case rows](tables/TableS6_by_case.csv) · [210 joint fits](tables/TableS6_fits.csv) · [Scenarios](tables/TableS6_by_scenario.csv) · [180 constant fits](tables/constant_fits.csv) · [Paired changes](tables/constant_by_seed.csv)','',
       '### Redrawing Fig. S16','',
       'Use the [field index](tables/FigS16_fields.csv) to select a case, method and seed. Each [case bundle](maps/FigS16/) contains truth_logk, truth_head, k_points, head_points, k_values, head_values and idw_prior. Append _logk_mean, _head_mean or _mf6_head to the prefix in the index. The matching _logk_error, _head_error and _mf6_error arrays are predictions minus truth. Uncertainty fields use _logk_sd, _head_sd, _q025 and _q975 where available. The quantiles describe ln K. The grid has 150 rows and 150 columns. Observation coordinates are zero-based row and column indices. Each method has one field set per fit. Table S6 averages scores across seeds within cases.','']
    return section
def table_two():
    g=js(T/'Table2_complete.json')
    section=['## Table 2','',
     'These averages use cases 50, 105 and 160 on the separate Table 2 layout. The nine methods in full_rerun_c already included Randomized MAP. Adding KL-DNN gives ten distinct methods including Joint SVI. Each method appears once.','']
    section+=grid(['Method','Prior','ln K RMSE','ln K R²','Native head RMSE','Forward150 RMSE','MF6 RMSE'],
       [[label(r),r['prior']]+[val(r,k) for k in ['k_rmse','k_r2','head_rmse','forward150_head_rmse','mf6_rmse']] for r in g])
    section+=grid(['Method','Native R²','Forward150 R²','MF6 R²','Native vs MF6 RMSE','Mean ln K SD','ln K G95 (%)','ln K ET95 (%)','Head G95 (%)'],
       [[label(r)]+[val(r,k) for k in ['head_r2','forward150_head_r2','mf6_r2','head_to_mf6_rmse','k_sd']]+
          [val(r,k,2,100) for k in ['coverage95','qcoverage95','head_cov']] for r in g])
    section+=['Forward150 evaluates the U-Net once at each mean ln K field. The native head for Joint SVI, ES-MDA, Randomized MAP and VI-DGP averages forward predictions over 20, 200, 40 and 200 draws or members respectively. KL-DNN, PICD and PINN-MAP supply their own native heads. IDW, GP kriging and 1-pass ES use the clean forward prediction as their reported head.','',
       'None of the four classical methods uses a learned prior. IDW and GP kriging condition only on the ln K sites. Their historical head postprocessing used the old U-Net. PINN-MAP uses IDW and its own physics objective. Its original fields are retained. An independent PINN-MAP refit differed by up to 0.05079 in a single ln K cell. The archived grid supplied the reported PINN-MAP scores. The 1-pass ES gain depends on the U-Net through the predicted head anomalies, so its 64-member update was recomputed with forward150 and the historical IDW residual scale 0.35. Epoch 96 was used only for the historical audit.','',
       '[Complete table](tables/Table2_complete.csv) · [Historical nine methods](tables/Table2_full_rerun_c_9.csv) · [Nine baselines excluding Joint SVI](tables/Table2_9_baselines.csv) · [30 case rows](tables/Table2_complete_by_case.csv) · [Classical dependencies](tables/Table2_classical_dependency.csv) · [Fields](maps/Table2_Fig3_5_8/)','']
    return section
def notes():
    audit=js('checks/chunk3a_leakage.json')
    t=js('m2/idw_timing.json')
    direct=js(T/'TableS6_case54_direct.json')
    lr=js('checks/chunk3a_vi_training_control.json')
    assert lr['min_last50_lr']==lr['protocol_lr']==.025
    section=['## Checks and limitations','',
       'The 15 evaluation IDs were absent from the 120/30 fitting and validation split and the 150-case refit. Training statistics, the common sites, IDW interpolation and KL-DNN projections were regenerated. The maximum difference in projection magnitudes was '+format(max(audit['kl_projection_abs_max_deltas'].values()),'.3g')+'. PICD used training case 104 for hyperparameters. Each common-case decoder, loss and physical head was checked. These checks apply to the common IDW archive rows. The three-case comparisons use the separate clean fits.','',
       'The historical VI pilot used a legacy forward model. A training-only check on case 104 using forward150 and the 135-case pilot VAE also minimized the last 50 mean losses at 0.025 across the three candidate rates. The test fits used the original 750-step Pyro optimizer. The 20-step CUDA-graph trial failed equivalence and supplied no scores or timings.','',
       'All 45 archived IDW draw sets reproduced the stored prediction summaries exactly. The independent timing refits exceeded the original pointwise tolerance of 0.00005. Their largest absolute changes in ln K and head RMSE were '+format(max(r['logk_rmse_abs_delta'] for r in t),'.4g')+' and '+format(max(r['head_rmse_abs_delta'] for r in t),'.4g')+' m. Scores use the archive and runtime uses the fresh fits.','',
       'Case 54 dominates the constant-prior physical errors for ρ = 1.00. All six runs terminated normally. An independent sparse solve using the actual MF6 files reproduced heads within '+format(max(r['max_abs_diff_m'] for r in direct),'.4g')+' m. Every case remains in the means.','']
    section+=grid(['Heads','Seed','Min K','Max head (m)','Head RMSE (m)','MF6 RMSE (m)','Max solver difference (m)'],
          [[str(r['heads']),str(r['seed']),format(r['min_K'],'.4g'),val(r,'max_head',3),val(r,'head_rmse'),val(r,'mf6_rmse'),format(r['max_abs_diff_m'],'.3g')] for r in direct])
    section+=['[Leakage checks](checks/chunk3a_leakage.json) · [Common layouts](checks/chunk3a_common_layout.csv) · [VI training control](checks/chunk3a_vi_training_control.json) · [IDW timing and deltas](m2/idw_timing.csv) · [Case 54 direct solves](tables/TableS6_case54_direct.csv) · [Completion checks](checks/chunk3a_verified.json)','']
    return section
def report():
    text=['# Chunk 3A · Controlled groundwater inversion benchmarks','',
       'All errors are full-grid case metrics on 22,500 cells. Head errors and head SD are in metres. MF6 uses K = exp(mean ln K) separately for each fit. G95 denotes coverage of the mean ± 1.96 SD interval. ET95 uses the 2.5th and 97.5th percentiles. A dash indicates an unavailable quantity. The likelihood scales are σₕ = 0.30 m and σₗₙK = 0.20. The frozen U-Net was refit on 150 training cases for 144 epochs.','']
    text+=guides()+s6()+table_two()+notes()
    out='\n'.join(text)
    for link in re.findall(r'\]\(([^)]+)\)',out):assert (D/link).exists(),link
    (D/'Chunk3A_results.md').write_text(out,encoding='utf-8')
    note('report written',len(out))
if __name__=='__main__':report()
