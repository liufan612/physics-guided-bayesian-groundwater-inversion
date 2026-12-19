from replay_cpu import *
from guide_batch import finish,details,task
import guides
guides.DEV=torch.device('cpu')
assert kernel.SetProcessAffinityMask(proc,1020)
net,st=forward()
targets=[task(net,st,i,False,'idw') for i in REPS]
prefix=M1/'guide_progress'/'common_idw_konly_cpu.npz'
v=npz(prefix)
labels=[details('common','idw',0,k) for k in range(18)]
casts={'step':int,'batch_fits':int}
stats=[[] for _ in labels]
for step in (500,1000,1500):
    check=rows(M1/f'guide_progress/common_idw_50_h0_11_diagonal_cpu_step{step}.csv')
    for k,row in enumerate(check):
        data={key:(a if key in ('time_scope','device') else casts.get(key,float)(a)) for key,a in row.items() if key not in labels[k]}
        assert all(row[key]==str(value) for key,value in labels[k].items())
        stats[k].append(data)
final=[(k,*[torch.from_numpy(v[name][k]) for name in ('mu','covariance','logk_mean','logk_sd','z')]) for k in range(18)]
note('Start CPU control head draws')
fit=(stats,v['losses'],final)
out=finish(targets,fit,labels,3)
assert len(out)==54 and not torch.cuda.is_initialized()
table(M1/'guide_progress/controls_with_heads.csv',out)
note('CPU control head draws complete')
