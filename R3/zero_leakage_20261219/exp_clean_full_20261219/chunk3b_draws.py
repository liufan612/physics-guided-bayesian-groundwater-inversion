"""Same replay as physical.replay64, with shared K-only solves."""
from physical import *
def replay64(workers):
    (P/'runs/draws').mkdir(exist_ok=True,parents=True)
    assert (P/'runs/draws').resolve()==P/'runs/draws'
    fits=[];details=[]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for item in js('m3/paired_sources.json'):
            i=item['case'];f=template(i)[1]
            prefix=Path(item['fields']).stem
            v=npz(item['fields']);k=v['lnK'];s=v['heads'];y=f['head_true']
            assert k.shape==s.shape==(64,150,150)
            np.testing.assert_array_equal(DRAW_IDS,v['ids'])
            fit=npz(item['fit'])
            finite(v);finite(fit)
            assert item['max_delta']==0 and item['fit']==source(original(i,item['heads'],item['seed'],item['mode']))
            np.testing.assert_array_equal(v['z'],fit['z'][DRAW_IDS])
            np.testing.assert_array_equal(v['lnK_mean'],fit['logk_mean'])
            shared=not item['heads'] and item['mode']=='eff'
            if shared:
                assert fits[-1]['mode']=='base' and fits[-1]['case']==i and fits[-1]['seed']==item['seed'] and not fits[-1]['heads']
                base=npz(fits[-1]['fields'])
                for key in ['z','ids','lnK','heads','lnK_mean']:
                    np.testing.assert_array_equal(v[key],base[key])
                fits.append({**fits[-1],**item,'shared_zero':True})
                details.extend([{**x,'mode':'eff','shared_zero':True} for x in details[-64:]])
                note('shared zero',len(fits),prefix)
                continue
            def run(j):return launch(f'{prefix}_{int(DRAW_IDS[j]):03d}',i,k[j],'draws')
            batch=list(pool.map(run,range(64),buffersize=workers*2))
            h=np.stack([b[0] for b in batch])
            for j,(_,r) in enumerate(batch):
                r.update(shared_zero=False,mode=item['mode'],seed=item['seed'],heads=item['heads'],draw=int(DRAW_IDS[j]),
                         discrepancy=metrics(h[j],s[j])[0],surrogate_rmse=metrics(y,s[j])[0])
                details.append(r)
            mu=h.mean(0,dtype=float);sd=h.std(0,dtype=float)
            lo,hi=np.quantile(h,[.025,.975],axis=0)
            sm=s.mean(0,dtype=float);ss=s.std(0,dtype=float);sl,sh=np.quantile(s,[.025,.975],axis=0)
            dest=P/f'draws/{prefix}.npz'
            save(dest,ids=DRAW_IDS,heads=h,head_mean=mu,head_sd=sd,q025=lo,q975=hi,head_error=mu-y,
                 surrogate_mean=sm,surrogate_sd=ss,surrogate_error=sm-y,truth_head=y)
            r=dict(**item,shared_zero=False,surrogate_draw_rmse=np.mean([x['surrogate_rmse'] for x in details[-64:]]),physical=source(dest),draws=64,
                mf6_mean_rmse=metrics(y,mu)[0],mf6_draw_rmse=np.mean([x['mf6_rmse'] for x in details[-64:]]),
                disc_rmse=np.mean([x['discrepancy'] for x in details[-64:]]),disc_pooled_rmse=metrics(h,s)[0],
                mf6_q95=np.mean((lo<=y)&(y<=hi)),mf6_g95=np.mean(abs(mu-y)<=1.96*sd),
                surrogate_mean_rmse=metrics(y,sm)[0],surrogate_q95=np.mean((sl<=y)&(y<=sh)),surrogate_g95=np.mean(abs(sm-y)<=1.96*ss))
            fits.append(r);table(P/'paired.csv',fits)
            note('64 paired',len(fits),prefix,r['mf6_mean_rmse'],r['disc_rmse'],r['mf6_q95'])
    assert len(fits)==54 and len(details)==3456 and len({r['workspace'] for r in details})==2880 and sum(r['shared_zero'] for r in fits)==9
    for r in fits:
        if not r['heads'] and r['mode']=='eff':
            other=next(p for p in fits if p['case']==r['case'] and p['seed']==r['seed'] and not p['heads'] and p['mode']=='base')
            np.testing.assert_array_equal(npz(r['physical'])['heads'],npz(other['physical'])['heads'])
    table(P/'draws.csv',details);write(P/'draws.json',details);write(P/'paired.json',fits)

if __name__=='__main__':
    note('paired MF6',os.getpid());replay64(int(sys.argv[1]));note('paired done')

