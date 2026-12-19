from base import *
from collections import defaultdict
rows_all=[]
for f in sorted((D/'m1/guides').glob('*.json')):
    r=js(f)[-1]
    v=npz(D/r['fields'])
    finite(v)
    assert r['step']==1500 and v['z'].shape==(256,64) and v['losses'].shape==(1500,)
    assert v['logk_mean'].shape==v['head_mean'].shape==(150,150)
    assert abs(np.sqrt(np.mean(v['logk_error']**2))-r['logk_rmse'])<2e-6
    assert abs(np.sqrt(np.mean(v['head_error']**2))-r['head_rmse_m'])<2e-6
    assert (r['latent_abs_corr_offdiag_max']==0)==(r['guide']=='diagonal')
    rows_all.append(r)
groups=defaultdict(list)
for r in rows_all:groups[r['layout'],r['prior'],r['heads'],r['case'],r['guide']].append(r)
measures=['logk_rmse','logk_r2','sd_mean','coverage95_fraction','spread_error_r','latent_abs_corr_offdiag_max','head_rmse_m','head_r2','head_sd','head_qcoverage','head_gcoverage']
def group(k,items):
    return dict(zip(('layout','prior','heads','case','guide'),k),n=len(items),seeds=','.join(str(x['seed']) for x in items),
        **{key:float(np.mean([row[key] for row in items])) for key in measures})
agg=[group(k,items) for k,items in sorted(groups.items())]
if agg:
    table('tables/Chunk2_guides_completed.csv',rows_all)
    table('tables/Chunk2_guides_by_case.csv',agg)
    md=['# Guide fits completed at 1,500 steps','',
        'The common layout uses IDW. The matched table2 layout compares IDW and learned priors at fixed observation locations. Head metrics use 256 draws per fit. A zero in the heads column means that fitting used conductivity observations alone. The seed column identifies the contributing fits. A full replication requires seeds 11, 22 and 33 in each group.','',
        '| Layout | Prior | Heads | Case | Guide | Seeds | ln K RMSE | R² | SD | G95 | Spread r | Max abs. ρ | Head RMSE (m) | Head R² | Head SD (m) | ET95 | G95 |',
        '|'+'---|'*17]
    for item in agg:
        fields=[str(item[k]) for k in ('layout','prior','heads','case','guide','seeds')]+[format(item[k],'.2%' if 'coverage' in k else '.5f') for k in measures]
        md.append('| '+' | '.join(fields)+' |')
    md.append('')
    local('Chunk2_guides.md').write_text('\n'.join(md),encoding='utf8')
    print('\n'.join(md))
print('Fits',len(rows_all))
