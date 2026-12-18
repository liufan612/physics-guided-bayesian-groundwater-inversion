"""Validate public inputs and create all three supplementary posterior targets on CPU."""
from sandbox import A, B, CK, C3, DATA, N, T2, load_local, rd, rows, setupB, target1
import run_c1
import replay_c1
import run_c3
import run_svi_mcmc_benchmark as bm
import torch
import numpy as np


def main():
    torch.set_num_threads(2)
    b = setupB()
    n = load_local(N/'run_nk_density_sensitivity.py', run_c3.redirect(C3))
    a = load_local(A/'run_block_a_coverage_and_sensitivity.py', run_c3.redirect(C3))
    assert len(a.GRID) == 10
    cfg = n.pilot.Config(**rd(DATA/'config.json'))
    data = n.pilot.load_dataset_from_dir(DATA)
    payload = torch.load(CK, map_location="cpu", weights_only=True)
    assert payload['epoch'] == 178 and payload['factor'] == 1
    net = n.pilot.UNetSmall(base=32)
    net.load_state_dict(payload["model"])
    net.eval().requires_grad_(False)
    for cid in b.CASES:
        target, ins, checks = target1(b,bm,cid,data,net,payload['stats'],torch.device('cpu'))
        assert checks['matched_inputs'] and target.basis.shape==(64,150,150)
        assert len(ins['head_points'])==300 and len(ins['k_points'])==231
    for cid in n.IDS:
        ins=n.archived_case(cid,cfg,data)
        ref=run_c3.arrays(N/f'nk_inputs/input_{cid:04d}.npz')
        for k in ins:
            np.testing.assert_array_equal(ins[k], ref[k])
    assert len(rows(T2/'dynamic_ramp_d48/fits.csv'))==135
    print("Loaded C1 and C3. Checked the three epoch-178 targets and 15 nested observation sets.")


if __name__=='__main__':
    main()
