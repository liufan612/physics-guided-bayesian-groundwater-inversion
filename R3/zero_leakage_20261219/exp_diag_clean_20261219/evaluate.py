from train import *
FIG=AC/'block_c_inputs/figure8_learned'
def network(kind,n):
    f=js('frozen.json')
    saved=torch.load(f'{kind}{n}.pt',map_location='cuda',weights_only=True)
    assert saved['fit_ids']==(F if n==120 else TRAIN) and saved['epoch']==f[kind]['selected']['epoch']
    assert saved['stats']==f[kind]['selected' if n==120 else 'refit']['stats']
    net=(m.UNetSmall(base=32) if kind=='forward' else sp.SparseInverseUNet(base=32)).cuda()
    net.load_state_dict(saved['model']);net.eval().requires_grad_(False)
    return net,saved['stats']
def check_ins(data,ins,cid,kp,hp):
    assert int(ins['case_id'])==cid
    x=data['x'][cid];h=data['head'][cid]
    for key,v in [('true',x[0]),('head_true',h),('x_other',x[1:]),('k_points',kp),('head_points',hp),
                  ('k_values',x[0][tuple(kp.T)]),('head_values',h[tuple(hp.T)]),('idw',m.idw_interpolate(kp,x[0][tuple(kp.T)],cfg))]:
        np.testing.assert_array_equal(ins[key],v)
def main():
    f=js('frozen.json');ev=dict(start=now(),models={},archive={})
    for k in ['forward','prior']:
        hist=rows(k+'120.csv')
        assert len(hist)==(220 if k=='forward' else 60)
        best=min(hist[100:] if k=='forward' else hist,key=lambda r:float(r['composite' if k=='forward' else 'rmse']))
        assert f[k]['selected']['epoch']==int(best['epoch'])==len(rows(k+'150.csv'))
        assert f[k]['selected']['rmse']==float(best['rmse']) and not f[k]['refit']['validation_ids']
        for n in (120,150):network(k,n)
    data=subset(TEST)
    rng=np.random.default_rng(SEED+919);layout={}
    for j,cid in enumerate(TEST):
        kp,hp=m.choose_obs(cfg,rng,231),m.choose_obs(cfg,rng,300)
        if cid in REPS:
            orig=npz(FIG/f'input_{cid:04d}.npz')
            check_ins(data,orig,cid,kp,hp)
            layout[cid]=(kp,hp)
        common=npz(AC/f'block_a_inputs/input_{cid:04d}.npz')
        g=np.random.default_rng(20260926+1009*j)
        check_ins(data,common,cid,m.choose_obs(cfg,g,231),m.choose_obs(cfg,g,900))
    for n in (120,150):
        net,s=network('forward',n)
        sc,by_case,pdes,bcs=feval(net,fl(data,TEST,s,False),s)
        ev['models'][f'forward{n}']=dict(**sc,case_rmse=by_case,pde_batch3=pdes,bc_batch3=bcs)
        note(n,'forward',sc)
        net,s=network('prior',n)
        x=[sparse_input(data,i,s) for i in TEST]
        score,rr,pred=peval(net,data,TEST,x,s)
        x2=[sparse_input(data,i,s,*layout[i]) for i in REPS]
        _,r2,mu=peval(net,data,REPS,x2,s)
        np.savez(f'prior_predictions{n}.npz',test_ids=TEST,standard=pred,table2_ids=REPS,table2=mu)
        ev['models'][f'prior{n}']=dict(**score,case_rmse=rr,table2_rmse=r2)
        note(n,'prior',score,r2)
    t1=W/'exp_rerun_tests/test1_physics_surrogate'
    inv=ARCH/'outputs/sparse_head_inverse_highcontrast_k231_h300_e60'
    old=min(rows(inv/'metrics/sparse_inverse_history.csv'),key=lambda r:float(r['eval_rmse']))
    assert int(old['epoch'])==13
    ev['archive']['prior']=dict(epoch=13,rmse=float(old['eval_rmse']),table2_rmse=[metrics(data['logk'][i],npz(FIG/f'input_{i:04d}.npz')['learned'])[0] for i in REPS])
    ev['archive']['epoch96']=js(t1/'forward.json')['references'][0]['archived']
    ev['archive']['epoch178']=js(t1/'dynamic_ramp/best.json')['composite']
    ev.update(ids=TEST,table2_ids=REPS,verified_layouts=True,end=now())
    write('evaluation.json',ev)
    table('heldout.csv',[dict(case=i,**{k:v['case_rmse'][j] for k,v in ev['models'].items()},
        **{f'table2_prior{n}':ev['models'][f'prior{n}']['table2_rmse'][REPS.index(i)] if i in REPS else '' for n in [120,150]}) for j,i in enumerate(TEST)])
if __name__=='__main__':main()

