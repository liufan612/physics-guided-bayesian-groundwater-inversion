from verify import *
def main():
    results={}
    for name in ['benchmark','table2','table_s6','sweeps','paired']:
        results.update(js(T/f'group_{name}.json'))
    meta=js('checks/design.json');q=js('checks/verification.json')
    paths=dict(python=sys.executable,mf6=MF6,root=D,frozen=OLD/'frozen.json',forward=OLD/'forward150.pt',prior=OLD/'prior150.pt',
         source_idw=OLD/'fits',source_table2=OLD/'summary.json',basis_common=A/'basis_20260926_lc12.npz',
         basis_table2=FIG/f'basis_{SEED}_lc12.npz',source_c1=C/'run_c1.py',source_c3=C/'run_c3.py',
         source_s8=REL/'scripts/run_r1_5_guide_diagnosis.py',source_classical=ARCH/'scripts/make_figure11_method_comparison_fields.py',
         picd=VP/'verified_fits.csv',kldnn=KL/'kldnn_15cases.csv',convvae=VP/'convvae.pt')
    protocol=dict(baseline_sigma_h_m=.30,sigma_lnK=.20,internal_validation_sigma_disc_m=DISC,sigma_eff_m=EFF,rank=64,rho=.18,lc=12,
          svi_steps=500,lr=.035,nuts=dict(chains=4,mass='diagonal',accept=.8,tree_depth=10,warmup=1000,retained_per_chain=2000,sequential=True),
          matched_draws=5000,table2_draws=20,posterior_draws=200,paired_seeds=SEEDS,actual_seed='seed + 37 * case_id + heads',
          guide_check=dict(steps=1500,seeds=[11,22,33],head_draws=256,lr_initial=.035,lr_end=.0035,lnK='analytic Gaussian moments'),
          es_mda=dict(members=200,inflation=[4,4,4,4]),randomized_map=dict(members=40,steps=500,lr=.04),
          vidgp=dict(steps=750,lr=.025,draws=200),s13='sigma_lnK and sigma_h multiplied by alpha',
          domain_cells=22500,coverage_units='fraction',sd='population across draws, spatial mean',
          solver_input='exp(mean lnK)',paired_replay='same 64 of 200 draws per fit from test2 protocol',
          time_table1='online Pyro inference including NUTS warmup, excluding posterior replay',
          time_s6='one fit with field summaries, excluding offline training, graph setup and physical solvers',
          timing_idw='45 retimed fits',timing_kl_picd='archived',
          s8_reduction='average across seeds of 100*(1 - mean RMSE_300 / mean RMSE_0)',
          s9_mf6_mean_rmse='RMSE of the 64-draw physical head mean',
          s9_mf6_draw_rmse='mean of 64 physical head RMSEs',s9_disc_rmse='mean of 64 within-draw surrogate versus solver RMSEs',
          maps=['m1/{case}/{SVI,NUTS,SVI20}_maps.npz','maps/Table2_Fig3_5_8/case_{case}.npz','maps/FigS16/case_{case}.npz',
                'm1/guides','m2/fits','m3/fits','m3/draws','physical/draws','physical/heads'])
    write('summary.json',dict(study='WR118289R3',paths=paths,protocol=protocol,design=meta,verification=q,
          tables=sorted(source(p) for p in T.glob('*.csv')),**results))
    buf=['# WR118289R3 · 2026-12-19', '', 'LN K · h (m) · coverage (%) · time (s) · 22,500 cells per field', '']
    def tab(name,cols,records):
        buf.extend(['## '+name,'','| '+' | '.join(k for k,v in cols)+' |','|'+'|'.join(['---']*len(cols))+'|'])
        for r in records:
            values=[]
            for _,key in cols:
                v=key(r) if callable(key) else r.get(key)
                if v==None:v='—'
                if isinstance(v,float):v=f'{v:.5f}'
                values.append(str(v))
            buf.append('| '+' | '.join(values)+' |')
        buf.append('')
    def pct(key):return lambda x:'—' if x.get(key)==None else f'{100*x[key]:.3f}'
    def pairs(name,dct):
        tab(name,[('Measure','k'),('Value','v')], [dict(k=k,v=v) for k,v in dct.items()])
    pairs('Frozen inputs',{'Forward / prior epochs':'144 / 13','Fit / validation / refit / held out':'120 / 30 / 150 / 15',
        'σh / σlnK':'0.30 / 0.20','σdisc / σeff':f'{DISC:.9f} / {EFF:.9f}','Rank / ρ / ℓc':'64 / 0.18 / 12',
        'Paired seeds':'20260927 / 28 / 29','Table 2 / common observation seed':'20261544 / 20260926'})
    ident=[('Case','case'),('Method','method')]
    tab('Table 1 · 5,000 draws',ident+[('K RMSE','lnK_rmse'),('K R²','lnK_r2'),('K SD','lnK_mean_sd'),('K ET95',pct('lnK_coverage95')),('K G95',pct('lnK_gaussian_coverage95')),('h RMSE','head_rmse'),('h R²','head_r2'),('h SD','head_mean_sd'),('h ET95',pct('head_coverage95')),('h G95',pct('head_gaussian_coverage95')),('MF6 RMSE','mf6_rmse')],results['table1'])
    tab('NUTS · 4 × (1,000 + 2,000) · online',[('Case','case'),('Max split R̂','max_rhat'),('Min ESS','min_ess'),('Divergences','divergences'),('Mean abs r','mean_abs_corr'),('Max abs r','max_abs_corr'),('SVI s','svi_s'),('NUTS s','nuts_s'),('×','speedup')],results['diagnostics']+[dict(case='Pooled',svi_s=results['total_svi_s'],nuts_s=results['total_nuts_s'],speedup=results['pooled_online_speedup'])])
    tab('Fig. 5 · SD and absolute error',ident+[('Field','variable'),('Draws','draws'),('Pearson r','r'),('CV SD','sd_cv'),('CV error','error_cv'),('Jaccard 10%','jaccard')],results['spread'])
    tab('Fig. S4 · high K threshold P75 of truth',ident+[(k,k) for k in list(results['fig_s4'][0])[2:]],results['fig_s4'])
    tab('Fig. S8 · 3 cases × 3 seeds · 1,500 steps · 256 head draws',[('Layout','layout'),('Prior','prior'),('Heads','heads'),('Guide','guide'),('K RMSE','logk_rmse'),('K SD','sd_mean'),('K G95',pct('coverage95_fraction')),('Pearson r','spread_error_r'),('h RMSE','head_rmse_m'),('MF6 RMSE','mf6_rmse')],results['fig_s8'])
    basic=[('K RMSE','k_rmse'),('K R²','k_r2'),('K SD','k_sd'),('K G95',pct('coverage95')),('K ET95',pct('qcoverage95')),('h RMSE','head_rmse'),('h R²','head_r2'),('MF6 RMSE','mf6_rmse'),('MF6 R²','mf6_r2')]
    tab('Table 2 · 3 cases',[('Method','method'),('Head source','head_source')]+basic+[('h150 RMSE at estimated K','forward150_head_rmse')],results['table2'])
    tab('Table 2 · dependency check',ident+[('Learned prior','learned_prior_used'),('U-Net in K update','unet_in_lnK_update'),('Archive h','archived_head_source'),('Archive h RMSE','legacy_head_rmse'),('h150 on archive K','forward150_on_archived_k_rmse'),('h150 on clean K','forward150_head_rmse'),('Archive K MF6','mf6_archive_rmse'),('Clean K MF6','mf6_rmse')],results['classical'])
    tab('Table S6 · 15 cases · 231 K + 300 h',[('Method','method'),('Fits/case','fits_per_case')]+basic+[('Seconds','seconds'),('Timing','timing')],results['table_s6'])
    tab('Fig. 4 · 15 cases · seed 20260927',[('Heads','n_head_obs')]+basic,results['fig4'])
    tab('Fig. 4 · single seed minus 3-seed mean',[('Heads','heads'),('ΔK RMSE','k_rmse_delta'),('Δh RMSE','head_rmse_delta'),('ΔMF6 RMSE','mf6_rmse_delta')],results['fig4_overlap'])
    paired_fields=[('Mode','mode'),('NK','n_k'),('ρ','rho'),('K 0','k_rmse_0'),('K 300','k_rmse_300'),('K reduction %','k_reduction_pct'),('h 0','head_rmse_0'),('h 300','head_rmse_300'),('h reduction %','head_reduction_pct'),('h MSE skill','head_mse_skill'),('MF6 0','mf6_rmse_0'),('MF6 300','mf6_rmse_300')]
    tab('Constant prior · 0.3541364614 · 15 cases × 3 seeds',paired_fields,results['constant'])
    tab('Table S8 · IDW · 0 vs 300 heads · 15 cases × 3 seeds',paired_fields,results['table_s8'])
    tab('Fig. S13 · 300 heads · 3 cases × 3 seeds',[('ρ','rho'),('ℓc','lc'),('α','alpha')]+basic,results['fig_s13'])
    tab('Table S9 · 3 cases × 3 seeds × 64 draws',[('Mode','mode'),('Heads','heads'),('RMSE of mean h','mf6_mean_rmse'),('Mean draw RMSE','mf6_draw_rmse'),('Mean discrepancy','disc_rmse'),('MF6 ET95',pct('mf6_q95')),('MF6 G95',pct('mf6_g95')),('MF6 at exp(mean ln K)','mf6_at_mean_lnK')],results['table_s9'])
    checks={k:q[k] for k in ['solves','normal_terminations','convergence_pct','truth_exact','npf_checks','draws_rechecked','mf6_nonfinite','nonfinite_tables','nonfinite_arrays','npz_files','numeric_arrays','numeric_elements','max_abs_budget_pct','extreme_abs_ge1000_runs','extreme_cells','min_head','max_head','flagged_max_direct_rmse_m','max_mf6_frozen_delta','idw_retimed','max_retimed_delta','baseline_replays','max_baseline_delta','random_map_improved','es_mda_max_gain_delta','modern_max_replay_delta','gpu_process_snapshots','other_python_gpu_pids']}
    checks.update(split_intersection=meta['overlap'],frozen_inputs=meta['idw_checked']+meta['table2_checked'],frozen_metric_max_delta=meta['max_abs_metric_delta'],same_seed_fig4_fits=results['same_seed_overlaps'],same_seed_max_delta=results['max_same_seed_delta'],three_seed_max_delta=results['max_3seed_delta'])
    pairs('Verification',{k:(f'{v:.8g}' if isinstance(v,float) else v) for k,v in checks.items()})
    local('summary.md').write_text('\n'.join(buf)+'\n',encoding='utf8')
    note('tables and JSON checked',text_checks())
if __name__=='__main__':main()
