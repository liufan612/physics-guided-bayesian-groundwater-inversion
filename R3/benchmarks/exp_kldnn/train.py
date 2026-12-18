"""Select once on 120/30 training cases. Refit on 150, freeze and serialize before testing."""
from study import TRAIN, DATASET, ROOT, OUT, dataset, cuda_setup, write_json, write_csv, stamp
import math
from time import perf_counter

import numpy as np
import torch
from network import fit_projections, build, features, predict

SEED = 20261218
MAX_EPOCHS = 600
CONFIGS = [
    dict(name="A", width=192, dropout=.15, blocks=2, activation="SiLU", smooth=None, lr=.002, decay=.02),
    dict(name="B", width=192, dropout=.15, blocks=2, activation="SiLU", smooth=0., lr=.002, decay=.02),
    dict(name="C", width=192, dropout=.20, blocks=2, activation="GELU", smooth=.5, lr=.002, decay=.04),
    dict(name="D", width=128, dropout=.25, blocks=2, activation="SiLU", smooth=.75, lr=.003, decay=.06),
]


def sync():
    torch.cuda.synchronize()
    return perf_counter()


def gpu(p):
    return {k: v.to("cuda") for k, v in p.items()}


def examples(x, h, p):
    u, base = features(x[:, 0], x[:, 1:], p)
    return u, (h.flatten(1)-base) @ p["hproj"]


def run_fit(cfg, fit, val=None, epochs=MAX_EPOCHS):
    torch.manual_seed(SEED)
    start = sync()
    cpu_p, info = fit_projections(*fit, cfg["smooth"])
    p = gpu(cpu_p)
    x, h = [v.cuda() for v in fit]
    # Top/bottom no-flow symmetry. Reflect the fitting tuples, never the validation set.
    u, t = examples(torch.cat((x, x.flip(-2))), torch.cat((h, h.flip(-2))), p)
    if val is not None:
        xv, hv = [v.cuda() for v in val]
        uv, basev = features(xv[:, 0], xv[:, 1:], p)
    prepared = sync()
    model = build(info, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"], fused=True)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=cfg["lr"]*.02)
    setup = sync()
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(u)
        loss = (pred-t).square().mean()
        loss.backward()
        opt.step()
        sch.step()
        if val is not None and (epoch == 1 or epoch % 10 == 0):
            model.eval()
            with torch.no_grad():
                vh = basev + model(uv) @ p["hdecode"]
                vr = (vh.double()-hv.flatten(1)).square().mean(1).sqrt()
                history.append(dict(config=cfg["name"], epoch=epoch, train_latent_mse=float(loss.detach()),
                                    validation_rmse_m=float(vr.mean()), validation_case_sd_m=float(vr.std())))
    end = sync()
    model.eval().requires_grad_(False)
    with torch.no_grad():
        hfit = predict(model, p, x[:, 0], x[:, 1:])
        single = predict(model, p, x[:1, 0], x[:1, 1:])
        torch.testing.assert_close(hfit[:1], single, atol=1.e-5, rtol=0.)
        train_error = float((hfit.double()-h).square().mean((1, 2)).sqrt().mean())
    record = dict(config=cfg, epochs=epochs, n_fit=len(h), pca_and_encode_s=prepared-start,
                  network_setup_s=setup-prepared, optimizer_loop_s=end-setup, offline_s=end-start,
                  train_rmse_m=train_error, parameters=sum(a.numel() for a in model.parameters()),
                  single_vs_batch_train_max_m=float((hfit[:1]-single).abs().max()), **info)
    if history:
        best = min(history, key=lambda row: row["validation_rmse_m"])
        record.update(best_epoch=best["epoch"], validation_rmse_m=best["validation_rmse_m"],
                      validation_case_sd_m=best["validation_case_sd_m"])
    return record, history, cpu_p, model


def main():
    env = cuda_setup()
    start = stamp()
    x, h = map(torch.from_numpy, dataset(TRAIN))
    rng = np.random.default_rng(SEED)
    va = np.sort(np.concatenate([rng.choice(50, 10, replace=False) + s*50 for s in range(3)]))
    tr = np.setdiff1d(np.arange(len(TRAIN)), va)
    fit_ids, val_ids = [np.array(TRAIN)[idx].tolist() for idx in (tr, va)]
    assert len(fit_ids) == 120 and len(val_ids) == 30 and not set(fit_ids).intersection(val_ids)
    assert sorted(fit_ids+val_ids) == list(TRAIN)
    tuning, hist = [], []
    split = (x[tr], h[tr]), (x[va], h[va])
    t0 = sync()
    for cfg in CONFIGS:
        rec, rows, _, _model = run_fit(cfg, *split)
        tuning.append(rec)
        hist.extend(rows)
        print("Internal validation", cfg["name"], rec["validation_rmse_m"], rec["best_epoch"], flush=True)
    sweep_s = sync()-t0
    best = min(tuning, key=lambda r: r["validation_rmse_m"])
    write_csv("validation_history.csv", hist)
    choice = dict(fit_ids=fit_ids, validation_ids=val_ids, trials=tuning, selected=best["config"]["name"],
                  selected_epoch=best["best_epoch"], selection_metric="mean full-grid validation case RMSE in m",
                  sweep_s=sweep_s, selection_time=stamp())
    write_json("selection.json", choice)
    torch.cuda.reset_peak_memory_stats()
    rec, _, p, model = run_fit(best["config"], (x, h), epochs=best["best_epoch"])
    assert math.isfinite(rec["train_rmse_m"]) and rec["n_fit"] == len(TRAIN) == 150
    print("Final fit", rec, flush=True)
    checkpoint = dict(record=rec, projectors=p, weights={k:v.cpu() for k,v in model.state_dict().items()},
                      ids=list(TRAIN), seed=SEED)
    torch.save(checkpoint, OUT / "kldnn.pt")
    write_json("training.json", dict(start=start, frozen_at=stamp(), environment=env,
               source=DATASET.relative_to(ROOT).as_posix(), seed=SEED, train_ids=TRAIN, tuning=choice,
               fit=rec, sweep_plus_fit_s=sweep_s+rec["offline_s"],
               optimizer="Full-batch fused AdamW, cosine decay to 2% of peak over 600 epochs, same prefix in refit",
               training_augmentation="Row reflection of fit cases after fitting original-case projections",
               loss="Mean squared error of standardized residual-head KL coefficients",
               peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    main()
