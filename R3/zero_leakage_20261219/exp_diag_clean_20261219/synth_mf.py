"""Fresh MF6 workspaces and per-fit direct balance checks. Run alongside or after inversion."""
from paths import *
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import ast
sys.path.insert(0,str(REL/'scripts'))
import run_mf6_pilot_experiments as m
cfg=m.Config(**js(DATA/'config.json'))
folder=D/'synthetic_mf6'
folder.mkdir(exist_ok=True)
def load_direct():
    p=W/'exp_rerun_tests/full_rerun_c/direct_check.py'
    tree=ast.parse(read(p))
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='solve']
    exec(compile(tree,str(p),'exec'),globals())
def stresses():
    g=np.random.default_rng(SEED);out={}
    with np.load(DATA/'data/mf6_pilot_dataset.npz') as z:x=z['x'][TEST];h=z['head'][TEST]
    for i in range(165):
        logk=m.sample_logk(cfg.scenarios[i//55],cfg,g).astype('f')
        left=m.make_left_boundary(cfg,g).astype('f')
        r,w,q=m.sample_source_sink_field(cfg,g)
        if i in TEST:
            pos=TEST.index(i)
            np.testing.assert_array_equal(m.build_input(logk,left,q,cfg),x[pos])
            out[i]=(left,r,w,logk,h[pos])
    return out
def run(code,cid,logk,st):
    l,r,w,k,truth=st[cid];ws=folder/code
    assert ws.parent==folder and ws.resolve().is_relative_to(D) and np.isfinite(logk).all()
    if not ws.exists():
        heads=m.run_mf6_case(logk,l,r,w,cfg,MF6,ws)
    else:
        with m.flopy.utils.HeadFile(str(ws/'gwf_case.hds')) as fp:heads=fp.get_data(kstpkper=(0,0))[0].astype('f')
    assert np.isfinite(heads).all() and np.abs(heads).max()<1e25
    if code.startswith('truth_'):np.testing.assert_array_equal(heads,truth)
    lst=(ws/'mfsim.lst').read_bytes().lower()
    assert b'normal termination' in lst and b'failed to converge' not in lst
    np.testing.assert_array_equal(heads[:,0],l);np.testing.assert_array_equal(heads[:,-1],cfg.right_head)
    kval=np.fromstring((ws/'gwf_case.npf').read_text('ascii').lower().split('internal  factor  1.0')[1].split('end')[0],sep=' ').reshape(150,150)
    np.testing.assert_allclose(kval,np.exp(logk),rtol=1.e-6,atol=1e-8)
    rmse,r2=metrics(truth,heads);diag=solve(ws)
    return dict(code=code,case=cid,mf6_rmse=rmse,mf6_r2=r2,**diag)
def gather(wait):
    assert (D/'frozen.json').exists()
    load_direct();st=stresses();out=[];done=set()
    file=D/'physical.csv'
    if file.exists():
        out=rows(file);done={r['code'] for r in out}
    for i in TEST:
        tag=f'truth_{i}'
        if tag not in done:
            out.append(run(tag,i,st[i][3],st));done.add(tag);table(file,out)
    note('replayed all 15 truths')
    t0=time.monotonic()
    while True:
        paths=sorted(p for p in (D/'fits').glob('*.npz') if not p.name.endswith('.working.npz') and p.stem not in done)
        for path in paths:
            with np.load(path) as z:
                cid=int(z['case_id']);logk=z['logk_mean']
            rec=run(path.stem,cid,logk,st)
            out.append(rec);done.add(path.stem);table(file,out)
            if len(out)%15==0:note(len(out),rec['code'],rec['mf6_rmse'],rec['max_abs_diff_m'])
        if not wait or len([r for r in done if r.startswith(('idw_','table2_'))])>=378:break
        if time.monotonic()-t0>2400:break
        if not paths:time.sleep(3)
    note('solved',len(out))
if __name__=='__main__':gather('--wait' in sys.argv)

