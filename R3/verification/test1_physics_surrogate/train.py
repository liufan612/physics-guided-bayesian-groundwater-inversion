"""Schedule-only ablation for Eq. 12. Keep legacy normalized tensors fixed for every model."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
sys.path.insert(0,str(REL/'scripts'))
import torch, numpy as np
import run_mf6_pilot_experiments as m
from torch.utils.data import DataLoader
from dataclasses import asdict
from torch.nn.functional import mse_loss
from train_utils import model_for

torch.set_num_threads(2)
assert torch.cuda.is_available(), 'CUDA is required'
data=m.load_dataset_from_dir(DATA)
cfg=m.Config(**read(DATA/'config.json'))
stats=data['stats']
tr,ev=[data['split']==x for x in ('train','eval')]
assert tr.sum()==150 and ev.sum()==15 and tuple(np.flatnonzero(ev))==tuple(b+i for b in [50,105,160] for i in range(5))
assert (cfg.epochs,cfg.lr,cfg.batch_size,cfg.lam_pde,cfg.lam_bc)==(220,.0008,3,1e-5,.2)
def loader(mask,shuffle):
    return DataLoader(m.ArrayDataset(data['x'][mask],data['head'][mask],stats),batch_size=3,shuffle=shuffle)
train,valid=loader(tr,True),loader(ev,False)
@torch.no_grad()
def evaluate(net,valid):
    net.eval()
    rms,pdes,bcs=[],[],[]
    for x,y in valid:
        x=x.cuda()
        out=net(x)
        a,b=[z[:,0].cpu().numpy()*stats['head_std']+stats['head_mean'] for z in (out,y)]
        rms.extend(np.sqrt(np.mean((a-b)**2,axis=(1,2))).tolist())
        pdes.append(m.pde_residual_loss(out,x,stats,cfg).item())
        bcs.append(m.boundary_condition_loss(out,x,stats).item())
    r,p,c=map(lambda x:float(np.mean(x)),(rms,pdes,bcs))
    return dict(eval_rmse=r,eval_pde=p,eval_bc=c,composite=r+5e-4*p+.2*c)
def fit(name):
    hard=name=='hard_dynamic_ramp'
    joint=name=='joint_from_ep1'
    cfg.pde_warmup_epochs=0 if joint else 20
    m.set_seed(cfg.seed)
    model=model_for(hard,stats)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=1e-4)
    dest=T1/name
    dest.mkdir(exist_ok=True)
    history=[]
    start=time.perf_counter()
    best={}
    for ep in range(1,cfg.epochs+1):
        factor=1. if joint or ep>100 else (0. if ep<=20 else (1-np.cos(np.pi*(ep-20)/80))*.5)
        factor=float(factor)
        model.train()
        losses=[]
        for x,y in train:
            x,y=x.cuda(),y.cuda()
            pred=model(x)
            loss=mse_loss(pred,y)
            if factor:
                pl=m.pde_residual_loss(pred,x,stats,cfg)
                bc=m.boundary_condition_loss(pred,x,stats)
                loss=loss+(factor*cfg.lam_pde)*(pl+cfg.lam_bc*bc)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        row=dict(epoch=ep,factor=factor,train_loss=float(np.mean(losses)),**evaluate(model,valid))
        assert np.isfinite(list(row.values())).all()
        history.append(row)
        if ep>=101:
            for key in ('composite','eval_rmse'):
                if key not in best or row[key]<best[key][key]:
                    best[key]=row
                    torch.save(dict(model=(model.core if hard else model).state_dict(),cfg=asdict(cfg),stats=stats,
                                variant=name,hard=hard,**row),dest/f'best_{key}.pt')
        if ep in (1,21,101,121) or ep%20==0:
            table(dest/'history.csv',history)
            note(name,ep,*(round(row[k],6) for k in ('factor','eval_rmse','eval_pde','eval_bc','composite')))
    result=dict(name=name,seconds=time.perf_counter()-start,**best,unrestricted=min(history,key=lambda x:x['composite']))
    write(dest/'best.json',result)
    note(result)
    return result
if __name__=='__main__':
    norm={k:dict(logk_mean=float(data['logk'][mask].mean()),head_mean=float(data['head'][mask].mean())) for k,mask in [('train',tr),('all',tr|ev)]}
    meta=dict(seed=cfg.seed,config=asdict(cfg),archived_stats=stats,normalization_check=norm,device=torch.cuda.get_device_name(),
              torch=torch.__version__,cuda=torch.version.cuda,train_count=int(tr.sum()),eval_cases=np.flatnonzero(ev).tolist())
    write(T1/'config.json',meta)
    note('GPU',meta['device'],norm)
    results=[]
    for name in ('joint_from_ep1','dynamic_ramp','hard_dynamic_ramp'):
        saved=T1/name/'best.json'
        results.append(read(saved) if saved.exists() and '--resume' in sys.argv else fit(name))
        if len(results)==2:
            win=min(results,key=lambda r:r['composite']['composite'])
            write(T1/'selection.json',win)
            note('selected',win['name'])
    refs=[]
    for ref in read(HERE/T1.name/'forward.json')['references']:
        name,epoch,ck = ref['name'],ref['epoch'],ROOT/ref['path']
        pay=torch.load(ck,map_location='cpu',weights_only=True)
        assert pay.get('epoch',epoch)==epoch and pay['stats']==stats
        net=model_for(name=='Hard-BC',stats)
        (net.core if name=='Hard-BC' else net).load_state_dict(pay['model'])
        rr=ref['archived']
        v={k:float(rr[k]) for k in ['eval_rmse','eval_pde','eval_bc']}
        v['composite']=v['eval_rmse']+.0005*v['eval_pde']+.2*v['eval_bc']
        check=evaluate(net,valid)
        refs.append(dict(name=name,epoch=epoch,path=str(ck.relative_to(ROOT)),archived=v,rerun=check))
        note(refs[-1])
    write(T1/'forward.json',dict(runs=results,references=refs))
