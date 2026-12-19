from base import *
import argparse, zipfile, zlib
import torch,pyro,run_svi_mcmc_benchmark as bm
DEV=torch.device('cuda')
M1=D/'m1'
def gpu_check():
    s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],encoding='utf-8',errors='replace')
    note('GPU processes',s.strip().replace('\n',' | '),'self',os.getpid())
    for l in s.splitlines():
        if 'python' in l.lower() and int(l.split(',')[0])!=os.getpid():raise RuntimeError(l)
def target(i,net,st,prior=None):
    f=inputs(i,True)
    archive=REL/'results/svi_mcmc_benchmark' if i==160 else B/'benchmark'/f'{"smooth" if i==50 else "mixed"}_{i}'
    x=npz(archive/'figure_source_data/benchmark_inputs.npz')
    for k,j in [('truth_logk','true'),('truth_head','head_true'),('k_points','k_points'),('head_points','head_points'),('k_values','k_values'),('head_values','head_values')]:
        np.testing.assert_array_equal(x[k],f[j])
    basis=npz(FIG/f'basis_{SEED}_lc12.npz')
    for k in ['basis','eigenvalues']:np.testing.assert_allclose(x[k],basis[k],atol=2e-7)
    tpl=np.concatenate((x['truth_logk'][None],f['x_other']))
    mu=f['learned']
    if prior:
        inv,stats=prior
        inp=sparse_module().make_sparse_inverse_input(tpl,x['truth_head'],x['truth_logk'],x['k_points'],x['head_points'],stats)[0]
        with torch.no_grad():pred=inv(torch.from_numpy(inp[None]).cuda())[0,0].cpu().numpy()*stats['logk_std']+stats['logk_mean']
        err=float(np.max(abs(pred-mu)))
        np.testing.assert_allclose(pred,mu,atol=2e-5)
        note('case',i,'prior150 max delta',err)
        write(M1/str(i)/'protocol.json',dict(case=i,sigma_h=.30,sigma_k=.20,k=231,heads=300,rho=.18,length=12,rank=64,basis=archive/'figure_source_data/benchmark_inputs.npz',prior=OLD/'prior150.pt',prior_fixed=OLD/'prior_predictions150.npz',recomputed_max_delta=err,forward=OLD/'forward150.pt',torch=str(torch.__version__),device=torch.cuda.get_device_name(),pyro=pyro.__version__,pid=os.getpid()))
    return bm.SharedPosteriorTarget(net,tpl,mu,x['truth_logk'],x['truth_head'],x['k_points'],x['head_points'],st,torch.from_numpy(x['basis']),torch.from_numpy(x['eigenvalues']),64,.18,.2,.3,DEV),f

def _cached(reader, folder, *args):
    try:
        return reader(folder, *args)
    except FileNotFoundError:
        return None
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, EOFError,
            zipfile.BadZipFile, zlib.error, AssertionError) as exc:
        note('Invalid checkpoint', folder.name, reader.__name__, str(exc)[:160])
        return None


def _check(ok, what):
    if not ok:
        raise ValueError(what)


def _read_svi(folder):
    m = js(folder/'svi_metrics.json')
    a = npz(folder/'posterior_samples_svi.npz')
    _check((m['seed'], m['iterations'], m['learning_rate'], m['posterior_latent_samples'],
            m['guide']) == (SEED+100, 500, .035, 5000, 'diagonal Gaussian'), 'SVI settings')
    _check(a['z'].shape == (5000, 64) and np.isfinite(a['z']).all(), 'SVI samples')
    for key in ('loc', 'scale'):
        _check(a[key].shape == (64,) and np.isfinite(a[key]).all() and
               np.array_equal(a[key], m['variational_'+key]), key)
    _check((a['scale'] > 0).all() and 0 < m['inference_wall_seconds'] < math.inf
           and math.isfinite(m['final_elbo']), 'SVI scale, time or ELBO')
    return m


def _read_chain(folder, j):
    m = js(folder/f'chain_metrics/chain_{j+1:02d}.json')
    a = npz(folder/f'posterior_samples_mcmc_chain{j+1:02d}.npz')
    _check((m['chain'], m['seed'], m['warmup_steps'], m['retained_samples'],
            m['target_accept_probability'], m['max_tree_depth']) ==
           (j+1, SEED+1000+j*101, 1000, 2000, .8, 10), f'chain {j+1} settings')
    _check(a['z'].shape == (2000, 64) and a['z'].dtype == np.float32 and
           all(np.isfinite(x).all() for x in a.values()), f'chain {j+1} samples')
    mass, step, div = a['inverse_mass_0'], a['step_size'], a['divergence_indices']
    _check(mass.shape == (64,) and (mass > 0).all() and step.shape == (1,) and
           step[0] == m['final_step_size'] > 0, 'NUTS adaptation')
    _check(div.dtype.kind in 'iu' and div.shape == (m['divergence_count'],) and
           np.array_equal(div, m['divergence_indices']) and ((0 <= div) & (div < 2000)).all(),
           'NUTS divergences')
    _check(0 <= m['acceptance_rate'] <= 1 and m['pi_unet_inference_evaluations'] > 0 and
           m['peak_gpu_memory_bytes'] > 0, 'NUTS counters')
    _check(all(0 < m[key] < math.inf for key in ('wall_seconds','warmup_seconds','sampling_seconds'))
           and math.isclose(m['wall_seconds'], m['warmup_seconds'] + m['sampling_seconds']),
           'NUTS timing')
    return a['z'], m


def _read_mcmc(folder, pairs):
    m = js(folder/'mcmc_metrics.json')
    chains = [c for _, c in pairs]
    _check((m['algorithm'], m['chains'], m['warmup_steps_per_chain'],
            m['retained_samples_per_chain'], m['total_retained_samples']) ==
           ('NUTS', 4, 1000, 2000, 8000) and m['chain_metrics'] == chains, 'NUTS metadata')
    for key, field in [('sequential_chain_wall_seconds','wall_seconds'),
                       ('warmup_seconds_total','warmup_seconds'), ('sampling_seconds_total','sampling_seconds'),
                       ('divergence_count','divergence_count'),
                       ('pi_unet_inference_evaluations','pi_unet_inference_evaluations')]:
        _check(m[key] == sum(c[field] for c in chains), key)
    _check(m['acceptance_rate_by_chain'] == [c['acceptance_rate'] for c in chains] and
           m['peak_gpu_memory_bytes'] == max(c['peak_gpu_memory_bytes'] for c in chains), 'chain summary')
    z = npz(folder/'posterior_samples_mcmc.npz')['z']
    _check(z.shape == (4, 2000, 64) and z.dtype == np.float32 and
           all(np.array_equal(z[j], pair[0]) for j, pair in enumerate(pairs)), 'stacked samples')
    x = torch.from_numpy(z)
    rh = bm.split_gelman_rubin(x, chain_dim=0, sample_dim=1).numpy().astype(float)
    ess = bm.effective_sample_size(x, chain_dim=0, sample_dim=1).numpy().astype(float)
    _check(np.isfinite(rh).all() and np.isfinite(ess).all() and (ess > 0).all(), 'diagnostics')
    for key, value in [('r_hat_max', rh.max()), ('r_hat_median', np.median(rh)),
                       ('ess_min', ess.min()), ('ess_median', np.median(ess))]:
        _check(math.isclose(m[key], value, rel_tol=1e-6), key)
    _check(m['r_hat_fail_ge_1_01_count'] == int((rh >= 1.01).sum()), 'R-hat count')
    diag = rows(folder/'figure_source_data/mcmc_diagnostics.csv')
    _check(len(diag) == 64 and all(int(r['latent_index_zero_based']) == k and
           math.isclose(float(r['r_hat']), rh[k], rel_tol=1e-6) and
           math.isclose(float(r['ess']), ess[k], rel_tol=1e-6) for k, r in enumerate(diag)),
           'diagnostics CSV')
    return m


def _sample_chain(t, folder, j):
    gpu_check()
    # The benchmark trusts existing filenames. Retire the rejected completion
    # marker before retrying so it cannot reuse an invalid or stale pair.
    marker = folder/f'chain_metrics/chain_{j+1:02d}.json'
    if marker.exists():
        marker.rename(marker.with_suffix(f'.invalid-{time.time_ns()}'))
    torch.cuda.synchronize()
    bm.run_nuts_chain(t, j, 1000, 2000, .8, 10, SEED+1000+j*101, folder)
    return _read_chain(folder, j)


def run(cases=REPS):
    pyro.enable_validation(True)
    models = None
    for i in cases:
        folder = M1/str(i)
        pairs = [_cached(_read_chain, folder, j) for j in range(4)]
        complete = all(pairs) and _cached(_read_mcmc, folder, pairs)
        if complete:
            note('Skipping verified case', i)
            continue
        for k in ('chain_metrics', 'figure_source_data'):
            (folder/k).mkdir(parents=True, exist_ok=True)
        sm = _cached(_read_svi, folder)
        if sm is None or not all(pairs):
            gpu_check()
            if models is None:
                models = (*network(), network('prior'))
            t, _ = target(i, *models)
        if sm is None:
            gpu_check()
            torch.cuda.synchronize()
            bm.run_svi(t, 500, 5000, .035, SEED+100, folder)
            sm = _read_svi(folder)
            note('SVI', i, sm['inference_wall_seconds'])
        else:
            note('Reusing SVI', i, sm['inference_wall_seconds'])
        for j, pair in enumerate(pairs):
            if pair is not None:
                note('Reusing verified chain', i, j+1)
                continue
            pairs[j] = _sample_chain(t, folder, j)
            m = pairs[j][1]
            note('NUTS', i, j+1, m['wall_seconds'], m['divergence_count'])
        bm.aggregate_mcmc(*zip(*pairs), folder)
        m = _read_mcmc(folder, pairs)
        note('Diagnostics', i, m['r_hat_max'], m['ess_min'], m['divergence_count'])
    if models is not None:
        gpu_check()
    # queue_gpu.py watches this exact completion marker to start later stages.
    if set(cases) == set(REPS):
        note('M1 inference complete')
    else:
        note('Selected M1 cases complete', *cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', type=int, choices=REPS, default=REPS,
                        help='Run only these case IDs (default: all representatives)')
    run(tuple(dict.fromkeys(parser.parse_args().cases)))
