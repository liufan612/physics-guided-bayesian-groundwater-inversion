from paths import *
sys.path[:0]=[str(REL/'scripts'),str(ARCH/'scripts')]
import run_mf6_pilot_experiments as m
import importlib.util
spec=importlib.util.spec_from_file_location("sparse_orig",ARCH/'scripts/run_sparse_head_inverse_unet_experiment.py')
sp=importlib.util.module_from_spec(spec);spec.loader.exec_module(sp)
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import mse_loss
torch.set_num_threads(2)
cfg=m.Config(**js(DATA/'config.json'))
cfg.pde_warmup_epochs=20
assert (cfg.seed,cfg.lr,cfg.batch_size,cfg.lam_pde,cfg.lam_bc)==(SEED,.0008,3,1e-5,.2)
F,V=split()
def subset(ids):
    with np.load(DATA/'data/mf6_pilot_dataset.npz',allow_pickle=False) as a:
        assert np.array_equal(a['case_id'],np.arange(165))
        assert np.flatnonzero(a['split']=='train').tolist()==TRAIN and np.flatnonzero(a['split']=='eval').tolist()==TEST
        return {k:dict(zip(ids,a[k][ids])) for k in ['x','logk','head','case_id','scenario']}
def arr(data,k,ids):return np.stack([data[k][i] for i in ids])
def stats(data,ids):
    assert ids==F or ids==TRAIN
    x,h,k=[arr(data,s,ids) for s in ('x','head','logk')]
    np.testing.assert_array_equal(x[:,0],k)
    return dict(x_mean=x.mean(axis=(0,2,3)).tolist(),x_std=(x.std(axis=(0,2,3))+1e-6).tolist(),
        head_mean=float(h.mean()),head_std=float(h.std()+1e-6),logk_mean=float(k.mean()),logk_std=float(k.std()+1e-6))
def fl(data,ids,s,shuffle):
    return DataLoader(m.ArrayDataset(arr(data,'x',ids),arr(data,'head',ids),s),batch_size=3,shuffle=shuffle)
@torch.no_grad()
def feval(net,loader,s):
    net.eval();rms=[];pdes=[];bcs=[]
    for x,y in loader:
        x=x.cuda();out=net(x)
        a,b=[z[:,0].cpu().numpy()*s['head_std']+s['head_mean'] for z in (out,y)]
        rms.extend(np.sqrt(np.mean((a-b)**2,axis=(1,2))).tolist())
        pdes.append(m.pde_residual_loss(out,x,s,cfg).item());bcs.append(m.boundary_condition_loss(out,x,s).item())
    r,p,c=map(lambda x:float(np.mean(x)),(rms,pdes,bcs))
    return dict(rmse=r,pde=p,bc=c,composite=r+5e-4*p+.2*c),rms,pdes,bcs
def sparse_input(data,idx,s,kp=None,hp=None):
    x,h,k=(data[q][idx] for q in ['x','head','logk'])
    if kp is None:
        rng=np.random.default_rng(SEED+idx*1009+424242)
        kp=sp.choose_obs(k.shape,rng,231);hp=sp.choose_obs(k.shape,rng,300)
    return torch.from_numpy(sp.make_sparse_inverse_input(x,h,k,kp,hp,s)[0][None])
@torch.no_grad()
def peval(net,data,ids,prepared,s):
    net.eval();rms=[];preds=[]
    for i,x in zip(ids,prepared):
        pred=net(x.cuda())[0,0].cpu().numpy()*s['logk_std']+s['logk_mean']
        preds.append(pred)
        rms.append(float(np.sqrt(np.mean((data['logk'][i]-pred)**2))))
    return dict(rmse=float(np.mean(rms))),rms,np.stack(preds)
def fit(kind,data,ids,epochs):
    sel=ids==F;fw=kind=='forward';name=kind+str(len(ids))
    s=stats(data,ids)
    note(name,epochs,s)
    m.set_seed(SEED)
    net=(m.UNetSmall(base=32) if fw else sp.SparseInverseUNet(base=32)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=cfg.lr,weight_decay=1e-4)
    if fw:
        loader=fl(data,ids,s,True)
        if sel: val=fl(data,V,s,False)
    else:
        original=sp.SparseInverseDataset(dict(data,stats=s),ids,231,300,5,SEED)
        # There is no epoch-dependent augmentation. Cache the exact original examples once.
        cached=[original[i] for i in range(len(original))]
        loader=DataLoader(cached,batch_size=3,shuffle=True,num_workers=0)
        if sel: val=[sparse_input(data,i,s) for i in V]
    best=float('inf');history=[];t=time.perf_counter()
    for e in range(1,epochs+1):
        f=float((0 if e<=20 else (.5*(1-np.cos(np.pi*(e-20)/80)) if e<=100 else 1)) if fw else 0)
        net.train();losses=[]
        for x,y in loader:
            x,y=x.cuda(),y.cuda();pred=net(x)
            loss=mse_loss(pred,y)
            if f:
                loss=loss+(f*cfg.lam_pde)*(m.pde_residual_loss(pred,x,s,cfg)+cfg.lam_bc*m.boundary_condition_loss(pred,x,s))
            opt.zero_grad();loss.backward();opt.step()
            losses.append(loss.item())
        row=dict(epoch=e,factor=f,train_loss=float(np.mean(losses)))
        if sel:
            ev=feval(net,val,s) if fw else peval(net,data,V,val,s)
            row.update(**ev[0])
        assert np.isfinite(list(row.values())).all()
        history.append(row)
        criterion=row.get('composite' if fw else 'rmse',0)
        if (sel and (not fw or e>=101) and criterion<best) or (not sel and e==epochs):
            best=criterion;choice=dict(**row,stats=s,fit_ids=ids,validation_ids=V if sel else [],frozen=now(),seed=SEED)
            if sel:choice['validation_rmse_by_case']=ev[1]
            torch.save(dict(model=net.state_dict(),**choice),D/(name+'.pt'))
        if e in (1,21,101,epochs) or e%10==0:
            note(name,row,'elapsed',round(time.perf_counter()-t,1));table(name+'.csv',history)
    write(name+'.json',choice);note('frozen',name,choice['epoch'])
    return choice
def main():
    assert 'RTX 5060' in torch.cuda.get_device_name()
    note('training',torch.__version__,torch.cuda.get_device_name())
    data=subset(TRAIN)
    result=dict(start=now(),torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),python=sys.version,numpy=np.__version__,split_seed=20261218,T=TRAIN,F=F,V=V,held_out=TEST,config=vars(cfg))
    for kind,n in [('forward',220),('prior',60)]:
        choice=fit(kind,data,F,n)
        refit=fit(kind,data,TRAIN,choice['epoch'])
        result[kind]=dict(selected=choice,refit=refit)
    result['frozen']=now()
    result['sigma_disc_val']=result['forward']['selected']['rmse']
    result['sigma_eff']=float(np.hypot(.3,result['sigma_disc_val']))
    write('frozen.json',result)
if __name__=='__main__':main()

