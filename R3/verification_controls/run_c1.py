from sandbox import *
import numpy as np,torch,pyro,run_svi_mcmc_benchmark as bm
def main():
    b=setupB()
    dev=torch.device('cuda')
    pyro.enable_validation(True)
    data=bm.load_dataset_from_dir(DATA)
    net,stats=cuda_net()
    inv=bm.load_sparse_inverse_model(bm.DEFAULT_INVERSE,dev)
    seed=b.SEED
    for cid,name in b.CASES.items():
        folder=C1/str(cid)
        for k in ('chain_metrics','figure_source_data'): (folder/k).mkdir(parents=True,exist_ok=True)
        t,x,checks=target1(b,bm,cid,data,net,stats,dev,inv)
        note('Starting',cid,SIG,checks['prior_recomputed_max_abs'])
        save(folder/'protocol.json',dict(case=cid,scenario=name,device=bm.hardware_info(dev),checkpoint=CK,epoch=178,sigma_h=SIG,sigma_k=.2,rank=64,rho=.18,n_k=len(x['k_points']),n_h=len(x['head_points']),same_target=True,diagonal_mass=True,old_input_check=checks,inputs=b.ARCH/'figure_source_data/benchmark_inputs.npz' if cid==160 else B/f'benchmark/{name}_{cid}/inputs.npz'))
        torch.cuda.synchronize()
        if not (folder/'svi_metrics.json').exists():
            z,sm=bm.run_svi(t,500,5000,.035,seed+100,folder)
            assert np.isfinite(z).all()
            note('SVI time',sm['inference_wall_seconds'])
        pairs=[]
        for j in range(4):
            torch.cuda.synchronize()
            z,m=bm.run_nuts_chain(t,j,1000,2000,.8,10,seed+1000+j*101,folder)
            assert z.shape==(2000,64) and np.isfinite(z).all()
            note(cid,j+1,'wall',m['wall_seconds'],'divergences',m['divergence_count'])
            pairs.append((z,m))
        z,m=bm.aggregate_mcmc(*zip(*pairs),folder)
        note('Diagnostics',cid,m['r_hat_max'],m['ess_min'],m['divergence_count'])
    note('C1 inference complete')

if __name__=='__main__':
    main()
