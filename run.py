"""Edit the defaults here in PyCharm or use python run.py --help."""

from pathlib import Path
import argparse
import os, sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import torch
from models import ALL, GROUPS
from data import ROOT, reference, read_json, prepare, inspect
from training import train, load
from courses import BY_NAME, ORIGINAL

# -------- PyCharm settings, Section 2.5 --------
MODE = "check"  # check / smoke / data / train / replay / fly / all
MODELS = ("all",)  # e.g. ('Full',) or ('main',) or ('ablation',) or ('control',)
DATA = ROOT.parent / "v6_expert_data_trench_low_freq"
OUT = ROOT / "runs"
SEEDS = (42, 77, 100)
TRAIN = dict(
    epochs=50,
    batch_size=16,
    lr=3e-4,
    weight_decay=1e-4,
    clip=1.0,
    factor=0.5,
    patience=5,
    min_lr=1e-6,
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = "best"
COURSES = ()  # empty = paper scope per model
TRIALS = 50
SPATIAL = False  # extra raw outputs on Full only
CPU_THREADS = 2
# ---------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="DSCA-Net | manuscript protocol")
    parser.add_argument(
        "--mode",
        choices=("check", "smoke", "data", "train", "replay", "fly", "all"),
        default=MODE,
    )
    parser.add_argument("--models", nargs="+", choices=(*GROUPS, *ALL), default=MODELS)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument(
        "--checkpoint", choices=("best", "last", "epoch10"), default=CHECKPOINT
    )
    parser.add_argument("--courses", nargs="+", choices=tuple(BY_NAME), default=COURSES)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--spatial", action="store_true", default=SPATIAL)
    args = parser.parse_args()
    names = tuple(dict.fromkeys(n for g in args.models for n in GROUPS.get(g, (g,))))
    if not names or not set(names) <= set(ALL):
        parser.error("Unknown model")
    if not 1 <= args.trials <= 50 or not set(args.courses) <= set(BY_NAME):
        parser.error("Invalid trial count or courses")
    if args.checkpoint not in ("best", "last", "epoch10"):
        parser.error("Invalid checkpoint")
    if args.mode == "all" and args.checkpoint == "epoch10" and TRAIN["epochs"] < 10:
        parser.error("epoch10 requires at least 10 epochs")
    torch.set_num_threads(CPU_THREADS)
    cv2.setNumThreads(1)
    if not args.courses and not set(args.models).difference({"control", "ablation"}):
        args.courses = ORIGINAL if "ablation" in args.models else ("Basic",)
    if "CfC" in names:
        from models.cfc import BACKEND

        print("CfC backend:", BACKEND)
    groups = reference()
    scenes = read_json(ROOT / "scenes.json")
    assert len(set(scenes)) == len(scenes) == 50
    print("Models:", names, "seeds:", args.seeds, "device:", args.device)
    print("AdamW", TRAIN, "checkpoint:", args.checkpoint)
    if args.mode == "check":
        from checks import check

        check(names, args.device, scenes)
        if args.data.is_dir():
            inspect(args.data, names, groups)
            print("HDF5 structure checked")
        else:
            print("No HDF5 directory. Model checks only:", args.data)
        return
    if args.mode == "smoke":
        from checks import smoke

        smoke(args.device)
        return
    cache = prepare(args.data, args.out, names, groups) if args.mode != "fly" else None
    if args.mode == "data":
        return
    for seed in args.seeds:
        for name in names:
            folder = args.out / name / f"seed_{seed}"
            if args.mode in ("train", "all"):
                train(name, seed, folder, cache, groups, TRAIN, args.device)
            if args.mode == "train":
                continue
            model, norm, epoch = load(
                name, seed, folder, args.checkpoint, args.device, cache
            )
            dest = folder / args.checkpoint
            print(name, seed, "inference epoch", epoch)
            if args.mode in ("all", "replay"):
                from replay import replay

                replay(
                    name,
                    model,
                    norm,
                    cache,
                    groups,
                    args.device,
                    dest,
                    TRAIN["batch_size"],
                    args.spatial,
                )
            if args.mode in ("all", "fly"):
                from flight import fly

                fly(
                    name,
                    seed,
                    model,
                    norm,
                    args.device,
                    dest,
                    args.courses,
                    args.trials,
                    epoch,
                )
            del model


if __name__ == "__main__":
    main()
