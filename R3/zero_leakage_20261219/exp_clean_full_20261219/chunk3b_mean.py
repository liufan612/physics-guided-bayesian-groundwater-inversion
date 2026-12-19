"""Stream only unique, newly fitted Module 3 posterior means to the project MF6 solver."""
from physical import *

def extended_template(i):
    b,f=template(i)
    im=b['gwf_case.ims']
    assert im.count(b'BEGIN nonlinear')==im.count(b'BEGIN linear')==1
    im=im.replace(b'BEGIN nonlinear',b'BEGIN nonlinear\n  OUTER_MAXIMUM  250')
    im=im.replace(b'BEGIN linear',b'BEGIN linear\n  INNER_MAXIMUM  500')
    return {**b,'gwf_case.ims':im},f
retry=defs(D/'physical.py','launch',dict(globals(),template=extended_template)).launch

def run_one(p):
    v=npz(p);finite(v)
    i=int(v['case_id'])
    assert i in TEST and int(v['epoch'])==144 and str(v['prior'])=='idw'
    k=v['logk_mean']
    tag=f'{i}_{p.stem}'
    initial=P/'runs/sweep'/tag
    def failed():
        return (initial/'mfsim.lst').exists() and b'simulation convergence failure' in (initial/'mfsim.lst').read_bytes().lower()
    if not failed():
        try:h,r=launch(tag,i,k,'sweep')
        except RuntimeError:
            if not failed():raise
    if failed():
        h,r=retry(tag,i,k,'sweep_retry')
        final=D/r['workspace']
        for name in [*template(i)[0],'gwf_case.npf']:
            if name!='gwf_case.ims':assert (initial/name).read_bytes()==(final/name).read_bytes()
        assert (initial/'gwf_case.ims').read_bytes()==template(i)[0]['gwf_case.ims']
        assert (final/'gwf_case.ims').read_bytes()==extended_template(i)[0]['gwf_case.ims']
        diag=direct(final)
        r.update(retried=True,first_attempt=source(initial),outer_max=250,inner_max=500,**diag)
        note('MF6 retry',tag,diag)
    else:r['retried']=False
    dest=P/f'heads/sweep/{tag}.npz'
    r.update(fields=source(p),physical=source(dest),head_to_mf6_rmse=metrics(h,v['head_mean'])[0])
    save(dest,mf6_head=h,mf6_error=h-template(i)[1]['head_true'],logk_mean=k)
    return p,r

def main():
    for p in [P/'runs/sweep',P/'runs/sweep_retry',P/'heads/sweep']:
        p.mkdir(parents=True,exist_ok=True)
        assert p.resolve()==p
    for i in TEST:template(i)
    done={}
    note('MF6 posterior means',os.getpid())
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        last=time.monotonic()
        while True:
            ready=(D/'m3/sweep.json').exists()
            tasks=sorted(p for p in (D/'m3/fits').glob('idw_*.npz') if not p.name.endswith('.tmp.npz') and p not in done)
            for path,rec in pool.map(run_one,tasks,buffersize=6):
                done[path]=rec
                if len(done)%30==0 or rec['extreme_cells']:note(len(done),rec['tag'],rec['mf6_rmse'],rec['extreme_cells'])
                last=time.monotonic()
            if ready:break
            if time.monotonic()-last>180:raise TimeoutError('No new GPU fit in 180 s')
            time.sleep(1.5)
    result=[done[p] for p in sorted(done)]
    requested={D/x['fields'] for block in js('m3/sweep.json').values() for x in block if x['origin']=='new'}
    assert set(done)==requested and len(done)==len({r['workspace'] for r in result})==657
    write(P/'sweep_retries.json',[r for r in result if r['retried']])
    write(P/'sweep.json',result);table(P/'sweep.csv',result)
    note('MF6 means done',len(done))
if __name__=='__main__':main()

