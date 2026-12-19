from design import *
import concurrent.futures as cf
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from functools import lru_cache
import struct, re
direct=defs(C/'direct_check.py','solve',globals()).solve
P=D/'physical'
FILES=['mfsim.nam']+['gwf_case.'+k for k in ('nam','dis','ims','ic','tdis','wel','rcha','chd','oc')]
@lru_cache(None)
def template(i):
    t=OLD/f'synthetic_mf6/truth_{i}'
    b={f:(t/f).read_bytes() for f in FILES if (t/f).exists()}
    assert set(FILES)-set(b)<=set(['gwf_case.wel'])
    assert all(b'OPEN/CLOSE' not in v.upper() and b'..' not in v for v in b.values())
    for k in ['mfsim.nam','gwf_case.nam','gwf_case.oc']:
        body=b[k].split(b'\n',1)[1]
        assert b'\\' not in body and b'/' not in body and b':' not in body
    ref=inputs(i)
    def arr(name):
        return np.fromstring(b['gwf_case.'+name].decode('ascii').lower().split('internal  factor  1.0')[1].split('end')[0],sep=' ').reshape(150,150)
    q=arr('rcha')
    if 'gwf_case.wel' in b:
        items=b['gwf_case.wel'].decode('ascii').lower().split('begin period  1')[1].split('end period')[0].strip().splitlines()
        for line in items:
            _,r,c,x=line.split()
            q[int(r)-1,int(c)-1]+=float(x)/1600.
    np.testing.assert_allclose(q,ref['x_other'][0],rtol=1e-6,atol=1e-9)
    return b,ref
def launch(tag,i,k,series):
    assert i in TEST and k.shape==(150,150) and np.isfinite(k).all()
    b,f=template(i)
    path=P/'runs'/series/tag
    assert path.resolve().is_relative_to(P/'runs') and path.parent.name==series
    conduct=np.exp(k)
    assert np.isfinite(conduct).all() and np.min(conduct)>0
    if not (path/'stdout.txt').exists():
        if path.exists():path=path.with_name(path.name+'_'+str(time.time_ns()))
        path.mkdir(parents=True)
        for name,data in b.items():(path/name).write_bytes(data)
        with (path/'gwf_case.npf').open('w',encoding='ascii') as out:
            out.write('BEGIN options\nEND options\nBEGIN griddata\n  icelltype\n    CONSTANT  0\n  k\n    INTERNAL  FACTOR  1.0\n')
            if conduct.min()>=.001 and conduct.max()<100000:
                np.savetxt(out,conduct,fmt='%.8f')
            else:
                for line in conduct:
                    out.write(' '.join(format(x,'.8E' if x<.001 or x>=100000 else '.8f') for x in line)+'\n')
            out.write('END griddata\n')
        start=time.perf_counter()
        p=subprocess.run([str(MF6)],cwd=path,capture_output=True,timeout=150,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        dt=time.perf_counter()-start
        (path/'stdout.txt').write_bytes(p.stdout+p.stderr)
        if p.returncode or b'Normal termination of simulation' not in p.stdout:raise RuntimeError((path,p.returncode,p.stdout[-500:]))
    elif (path/'result.json').exists():dt=js(path/'result.json')['solver_s']
    else:dt=None
    lst=(path/'mfsim.lst').read_bytes().lower()
    assert b'normal termination' in lst and b'failed to converge' not in lst and b'convergence failure' not in lst
    assert b'Normal termination of simulation' in (path/'stdout.txt').read_bytes()
    report=(path/'gwf_case.lst').read_text(encoding='latin-1')
    budget=float(re.search(r'PERCENT DISCREPANCY\s*=\s*([0-9.E+\-]+)',report).group(1))
    a=np.fromstring(read(path/'gwf_case.npf').split('INTERNAL  FACTOR  1.0')[1].split('END')[0],sep=' ').reshape(150,150)
    np.testing.assert_allclose(a,conduct,rtol=1e-6,atol=1e-8)
    data=(path/'gwf_case.hds').read_bytes()
    hdr=struct.unpack('<iidd16siii',data[:52])
    assert hdr[:4]==(1,1,1.,1.) and hdr[4].strip()==b'HEAD' and hdr[5:]==(150,150,1)
    full=np.frombuffer(data,dtype='<f8',offset=52).reshape(150,150)
    assert np.isfinite(full).all() and np.abs(full).max()<1e25
    h=full.astype('f')
    y=f['head_true']
    np.testing.assert_array_equal(h[:,[0,-1]],y[:,[0,-1]])
    if series=='truth':np.testing.assert_array_equal(h,y)
    rm,rr=metrics(y,h)
    extreme=int((np.abs(h)>=1000).sum())
    diag=direct(path) if extreme or series=='truth' else {}
    rec=dict(tag=tag,series=series,case=i,solver_s=dt,normal_termination=True,workspace=source(path),
        mf6_rmse=rm,mf6_r2=rr,budget_pct=budget,min_k=float(a.min()),max_k=float(a.max()),min_h=float(full.min()),max_h=float(full.max()),
        extreme_cells=extreme,**diag)
    if dt is None or ((path/'result.json').exists() and js(path/'result.json').get('time_from_lst')):
        rec['solver_s']=float(re.search(rb'elapsed run time:\s*([0-9.]+) seconds',lst).group(1))
        rec['time_from_lst']=True
    if dt is None or not (path/'result.json').exists():write(path/'result.json',rec)
    return h,rec
def truth():
    note('truth replay',MF6)
    rs=[]
    for i in TEST:
        h,r=launch(f't{i}',i,inputs(i)['true'],'truth')
        rs.append(r);note(i,r['mf6_rmse'],r['max_abs_diff_m'])
    table(P/'truth.csv',rs);write(P/'truth.json',rs)
def jobs(group):
    if group=='frozen':
        for i,nh,seed,mode in product(TEST,[0,300,900],SEEDS,['base','eff']):yield original(i,nh,seed,mode),i
        for i,key in product(REPS,['joint_svi','es_mda','randomized_map','vidgp','kldnn','picd']):yield original_t2(i,key),i
        for i in TEST:
            yield KL/f'fields/common_idw_{i:04d}.npz',i
            yield VP/f'fields/common_idw/picd_{i:04d}.npz',i
    elif group=='benchmark':
        for i,key in product(REPS,['SVI','NUTS']):yield D/f'm1/{i}/{key}_maps.npz',i
        for r in js('m1/guide_fits.json'):
            if r['step']==1500:yield D/r['fields'],r['case']
    elif group=='classical':
        for r in js('m4/classical.json'):yield D/r['fields'],r['case']
        for i in REPS:yield D/f'm4/archive_check/es96_{i}.npz',i
    elif group=='modern':
        for r in js('m2/modern.json'):yield D/r['fields'],r['case']
    elif group=='sweep':
        s=js('m3/sweep.json')
        seen=set()
        for part in ['density','constant','nested','discrepancy','sensitivity']:
            for r in s[part]:
                if r['origin']=='new' and r['fields'] not in seen:
                    yield D/r['fields'],r['case_id']
                    seen.add(r['fields'])
    else:raise ValueError(group)
def mean_group(group,workers):
    tasks=list(jobs(group))
    assert len(tasks)=={'frozen':318,'benchmark':78,'classical':15,'modern':45,'sweep':837}[group]
    ref={r['code']:r for r in rows(OLD/'synthetic_all_fits.csv')}
    def run_one(item):
        p,i=item
        v=npz(p)
        k=v['logk_mean'] if 'logk_mean' in v else v['lnK_mean']
        tag=f'{i}_{p.stem}'
        h,r=launch(tag,i,k,group)
        if p.parent==OLD/'fits':
            r['delta_frozen']=check_metrics(r,ref[p.stem],['mf6_rmse','mf6_r2'])
        if 'mf6_head' in v:np.testing.assert_array_equal(h,v['mf6_head'])
        r['fields']=source(p)
        dest=P/f'heads/{group}/{tag}.npz'
        r['physical']=source(dest)
        r['head_to_mf6_rmse']=metrics(h,v['head_mean'])[0]
        save(dest,mf6_head=h,mf6_error=h-template(i)[1]['head_true'],logk_mean=k)
        return r
    rr=[]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(run_one,tasks,buffersize=workers*2):
            rr.append(r)
            if len(rr)%30==0 or r['extreme_cells']:note(group,len(rr),r['tag'],r['mf6_rmse'],r['extreme_cells'])
    assert len(set(r['workspace'] for r in rr))==len(rr)
    write(P/(group+'.json'),rr);table(P/(group+'.csv'),rr);note(group,'complete',len(rr))
def replay64(workers):
    fits=[];details=[]
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for item in js('m3/paired_sources.json'):
            i=item['case'];f=template(i)[1]
            prefix=Path(item['fields']).stem
            v=npz(item['fields']);k=v['lnK'];s=v['heads'];y=f['head_true']
            assert k.shape==s.shape==(64,150,150)
            np.testing.assert_array_equal(DRAW_IDS,v['ids'])
            def run(j):return launch(f'{prefix}_{int(DRAW_IDS[j]):03d}',i,k[j],'draws')
            batch=list(pool.map(run,range(64),buffersize=workers*2))
            h=np.stack([b[0] for b in batch])
            for j,(_,r) in enumerate(batch):
                r.update(mode=item['mode'],seed=item['seed'],heads=item['heads'],draw=int(DRAW_IDS[j]),
                         discrepancy=metrics(h[j],s[j])[0],surrogate_rmse=metrics(y,s[j])[0])
                details.append(r)
            mu=h.mean(0,dtype=float);sd=h.std(0,dtype=float)
            lo,hi=np.quantile(h,[.025,.975],axis=0)
            sm=s.mean(0,dtype=float);ss=s.std(0,dtype=float);sl,sh=np.quantile(s,[.025,.975],axis=0)
            dest=P/f'draws/{prefix}.npz'
            save(dest,ids=DRAW_IDS,heads=h,head_mean=mu,head_sd=sd,q025=lo,q975=hi,head_error=mu-y,
                 surrogate_mean=sm,surrogate_sd=ss,surrogate_error=sm-y,truth_head=y)
            r=dict(**item,physical=source(dest),draws=64,
                mf6_mean_rmse=metrics(y,mu)[0],mf6_draw_rmse=np.mean([x['mf6_rmse'] for x in details[-64:]]),
                disc_rmse=np.mean([x['discrepancy'] for x in details[-64:]]),disc_pooled_rmse=metrics(h,s)[0],
                mf6_q95=np.mean((lo<=y)&(y<=hi)),mf6_g95=np.mean(abs(mu-y)<=1.96*sd),
                surrogate_mean_rmse=metrics(y,sm)[0],surrogate_q95=np.mean((sl<=y)&(y<=sh)),surrogate_g95=np.mean(abs(sm-y)<=1.96*ss))
            fits.append(r);table(P/'paired.csv',fits)
            note('64 paired',len(fits),prefix,r['mf6_mean_rmse'],r['disc_rmse'],r['mf6_q95'])
    assert len(fits)==54 and len(details)==len({r['workspace'] for r in details})==3456
    for r in fits:
        if not r['heads'] and r['mode']=='eff':
            other=next(p for p in fits if p['case']==r['case'] and p['seed']==r['seed'] and not p['heads'] and p['mode']=='base')
            np.testing.assert_array_equal(npz(r['physical'])['heads'],npz(other['physical'])['heads'])
    table(P/'draws.csv',details);write(P/'draws.json',details);write(P/'paired.json',fits)
if __name__=='__main__':
    mode=sys.argv[1]
    workers=int(sys.argv[2]) if len(sys.argv)>2 else 4
    if mode=='truth':truth()
    elif mode=='draws':replay64(workers)
    else:mean_group(mode,workers)
