"""Score the frozen KL-DNN and the archived reference checkpoint with true inputs."""
from study import (OUT, IDS, TRAIN, ROOT, SOURCE, BENCH, SCENARIOS, dataset, score, avg,
                   write_json, read_json, write_csv, cuda_setup, stamp)
import numpy as np
import torch
from network import build, predict


def frozen():
    ckpt = torch.load(OUT / "kldnn.pt", map_location="cpu", weights_only=True)
    assert tuple(ckpt["ids"]) == TRAIN
    rec = ckpt["record"]
    assert rec == read_json("training.json")["fit"]
    net = build(rec, rec["config"])
    net.load_state_dict(ckpt["weights"])
    net.eval().requires_grad_(False)
    assert not any(m.training for m in net.modules()) and not any(v.requires_grad for v in net.parameters())
    assert all(isinstance(m, (torch.nn.Linear, torch.nn.SiLU, torch.nn.GELU, torch.nn.LayerNorm, torch.nn.Dropout))
               for m in net.modules() if not list(m.children()))
    return net, {k:v.cuda() for k,v in ckpt["projectors"].items()}


@torch.no_grad()
def reference(x, h):
    # A separate, read-only comparator. Neither its weights nor its stats enter the KL model.
    from physical import pilot
    ckpt = torch.load(SOURCE/"checkpoints/mf6_pilot_unet.pt", map_location="cpu", weights_only=True)
    hist = read_json(BENCH/"checkpoint_audit.json")
    stats = ckpt["stats"]
    assert stats == hist["checkpoint_stats"]
    net = pilot.UNetSmall(base=ckpt["cfg"]["base_channels"]).cuda()
    net.load_state_dict(ckpt["model"])
    net.eval().requires_grad_(False)
    ds = pilot.ArrayDataset(x, h, stats)
    out, legacy = [], []
    for u, y in torch.utils.data.DataLoader(ds, batch_size=3, shuffle=False):
        p = net(u.cuda())[:, 0].cpu().numpy()*stats["head_std"] + stats["head_mean"]
        out.append(p)
        y0 = y[:, 0].numpy()*stats["head_std"] + stats["head_mean"]
        legacy.extend(np.sqrt(np.mean((p-y0)**2, axis=(1,2))).tolist())
    np.testing.assert_allclose(legacy, hist["case_rmse"], rtol=1e-4, atol=1e-5)
    info = dict(archived_eval_rmse_m=hist["best"]["eval_rmse"], replay_legacy_rmse_m=float(np.mean(legacy)),
                epoch=hist["best_epoch"], normalization_matches_all_165=hist["normalization_matches_all_165"],
                checkpoint_selected_on_evaluation_cases=True)
    info["torch"] = str(torch.__version__)
    np.savez(OUT/"unet_reference.npz", head=np.concatenate(out), case_id=IDS)
    write_json("unet_reference.json", info)


@torch.no_grad()
def main():
    env = cuda_setup()
    torch.backends.cudnn.deterministic = True
    net, p = frozen()
    x, h = dataset(IDS)
    u = torch.from_numpy(x).cuda()
    pred = predict(net, p, u[:, 0], u[:, 1:]).cpu().numpy()
    singles = torch.cat([predict(net,p,a[:,0],a[:,1:]) for a in u.split(1)]).cpu().numpy()
    np.testing.assert_allclose(pred, singles, atol=1.e-5, rtol=0)
    np.testing.assert_array_equal(pred[:,:,[0,-1]], h[:,:,[0,-1]])
    with np.load(OUT / "unet_reference.npz") as ref:
        np.testing.assert_array_equal(ref["case_id"], IDS)
        old = ref["head"]
    info = read_json("unet_reference.json")
    rows = []
    for i, cid in enumerate(IDS):
        rmse, r2 = score(h[i], pred[i])
        unet, u2 = score(h[i], old[i])
        rows.append(dict(case_id=cid, scenario=SCENARIOS[cid//55], kldnn_rmse_m=rmse, kldnn_r2=r2,
                         unet_rmse_m=unet, unet_r2=u2))
    mean = {k:avg(rows, k) for k in list(rows[0])[2:]}
    print("True-input 15 cases", mean, info, flush=True)
    np.savez_compressed(OUT / "forward_heads.npz", case_id=IDS, kldnn=pred, unet=old, truth=h)
    write_csv("forward_15cases.csv", rows)
    write_json("forward.json", dict(scored_at=stamp(), environment=env, unet_reference=info,
               single_vs_batch_max_m=float(np.max(np.abs(singles-pred))),
               mean=mean, by_case=rows, grid_cells=22500, cases_with_lower_kldnn_rmse=sum(
               r["kldnn_rmse_m"] < r["unet_rmse_m"] for r in rows)))


if __name__ == "__main__":
    import sys
    if "--reference" in sys.argv:
        cuda_setup()
        torch.backends.cudnn.deterministic = False
        reference(*dataset(IDS))
    else:
        main()
