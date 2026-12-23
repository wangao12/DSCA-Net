"""Raw held-out predictions, fused features, and optional Fig. 17 perturbations."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from data import Windows
from models import BASELINES


def perturb(model, a, b, w):
    # Last valid flow pair is 3 -> 4 (zero-based). One cell before attention.
    results = []
    for mode in ("mean", "zero"):
        streams = []
        for stream in range(2):
            out = []
            for i in range(12):
                pair = [a, b]
                pair[stream] = pair[stream].clone()
                x = pair[stream][3::5]
                x[:, :, i // 4, i % 4] = x.mean((2, 3)) if mode == "mean" else 0.0
                out.append(model.decode(*pair, w)[0])
            streams.append(torch.stack(out, dim=1))
        results.append(torch.stack(streams, dim=1))
    return torch.stack(results, dim=1)


@torch.inference_mode()
def replay(name, model, norm, cache, groups, device, dest, batch_size, spatial=False):
    ds = Windows(cache, groups["test"], name, norm)
    dest.mkdir(exist_ok=True, parents=True)
    records = []
    probes = []
    for inputs, _, truth, ep, j in DataLoader(ds, batch_size=batch_size):
        x = [item.to(device) for item in inputs]
        if name in BASELINES:
            pred = model(*x)
            feat = None
        else:
            a, b, w = model.encode(*x)
            pred, feat, att = model.decode(a, b, w)
            if spatial and name == "Full":
                take = torch.where((j - 4) % 5 == 0)[0]
                if len(take):

                    def select(z):
                        return z.reshape(len(j), 5, *z.shape[1:])[
                            take.to(device)
                        ].flatten(0, 1)

                    changes = perturb(model, select(a), select(b), select(w))
                    probes.append(
                        dict(
                            episode=ep[take].numpy(),
                            frame=j[take].numpy(),
                            attention=select(att)[3::5].cpu().numpy(),
                            altered=changes.cpu().numpy() * ds.std + ds.mean,
                        )
                    )
        row = dict(
            episode=ep.numpy(),
            frame=j.numpy(),
            target=truth.numpy(),
            prediction=pred.cpu().numpy() * ds.std + ds.mean,
        )
        if feat is not None:
            row["fused"] = feat.cpu().numpy()
        records.append(row)
    for data, file in [(records, "expert.npz"), (probes, "spatial.npz")]:
        if data:
            np.savez_compressed(
                dest / file,
                **{k: np.concatenate([r[k] for r in data]) for k in data[0]}
            )
