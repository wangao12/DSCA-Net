"""Shared optimization, checkpoint selection and loading for every configuration."""

import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import Windows, normalization, write_json, read_json
from models import build, label, first_frame, window


def implementation(name):
    if name == "CfC":
        from models.cfc import BACKEND

        return BACKEND
    return "paper"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def one_epoch(model, batches, device, clip, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for inputs, target, *_ in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred = model(*(x.to(device) for x in inputs))
            if pred.shape != target.shape:
                raise RuntimeError("Model must return B x 4")
            loss = torch.nn.functional.mse_loss(pred, target.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite MSE")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), clip, error_if_nonfinite=True
                )
                optimizer.step()
            total += loss.detach().item() * len(target)
    return total / len(batches.dataset)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(name, seed, folder, cache, groups, cfg, device):
    spec = dict(
        name=name,
        seed=seed,
        source=cache.name,
        backend=implementation(name),
        recipe=cfg,
        target=label(name),
        window=window(name),
        first_frame=first_frame(name),
        split=groups,
    )
    plan = folder / "plan.json"
    if plan.exists() and read_json(plan) != spec:
        raise ValueError(
            f"Configuration or data changed: choose a new output path ({folder})"
        )
    if (folder / "done.json").exists():
        if not all((folder / f).exists() for f in ("best.pt", "last.pt")):
            raise FileNotFoundError(folder)
        print("Already trained", name, seed)
        return
    write_json(plan, spec)
    seed_all(seed)
    norm = normalization(cache, groups, name)
    loaders = {
        g: DataLoader(
            Windows(cache, groups[g], name, norm),
            batch_size=cfg["batch_size"],
            shuffle=(g == "train"),
            drop_last=False,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed),
        )
        for g in ("train", "val")
    }
    model = build(name).to(device)
    if not all(p.requires_grad for p in model.parameters()):
        raise ValueError("All layers must train")
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=cfg["factor"],
        patience=cfg["patience"],
        min_lr=cfg["min_lr"],
    )
    print(
        name,
        seed,
        "train windows",
        len(loaders["train"].dataset),
        "updates",
        len(loaders["train"]),
        flush=True,
    )
    history = []
    best = float("inf")
    for epoch in range(1, cfg["epochs"] + 1):
        rate = opt.param_groups[0]["lr"]
        loss = one_epoch(model, loaders["train"], device, cfg["clip"], opt)
        val = one_epoch(model, loaders["val"], device, cfg["clip"])
        sched.step(val)
        row = dict(epoch=epoch, lr=rate, train_mse=loss, val_mse=val)
        history.append(row)
        print(name, seed, row, flush=True)
        ckpt = dict(**row, **spec, norm=norm, state=model.state_dict())
        if val < best:
            best = val
            chosen = epoch
            save(folder / "best.pt", ckpt)
        if epoch == 10:
            save(folder / "epoch10.pt", ckpt)
        if epoch == cfg["epochs"]:
            save(folder / "last.pt", ckpt)
        write_json(folder / "history.json", history)
    write_json(folder / "done.json", dict(best_epoch=chosen, best_val_mse=best))


def load(name, seed, folder, checkpoint, device, cache=None):
    if not (folder / "done.json").exists():
        raise FileNotFoundError(f"Training not completed: {folder}")
    obj = torch.load(
        folder / (checkpoint + ".pt"), map_location="cpu", weights_only=True
    )
    if (obj["name"], obj["seed"], obj["target"]) != (name, seed, label(name)):
        raise ValueError("Checkpoint and model/target do not match")
    if obj["backend"] != implementation(name):
        raise ValueError("CfC backend differs from training")
    if cache is not None and cache.name != obj["source"]:
        raise ValueError("HDF5 cache and checkpoint differ")
    model = build(name)
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval(), obj["norm"], obj["epoch"]
