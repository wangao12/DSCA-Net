"""Local checks with synthetic data. No writes to experiment folders."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch, h5py
from data import Windows, prepare
from models import ALL, BASELINES, build, window, first_frame
from models.variants import check as test_variant
from inputs import History
from training import train, load
from replay import replay


@torch.inference_mode()
def check(names, device, seeds):
    from flight import scene_model, setup
    from courses import BY_NAME, generate

    m, _ = scene_model()
    np.testing.assert_allclose(
        [
            m.opt.timestep,
            m.body_mass.sum(),
            m.opt.density,
            m.opt.viscosity,
            m.camera("drone_eye").fovy.item(),
        ],
        [0.03, 1.325, 1.225, 1.8e-5, 95],
    )
    for n in names:
        if n not in BASELINES and n != "DirectMotor":
            count = test_variant(n, device)["trainable"]
        else:
            model = build(n).to(device).eval()
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            x = torch.rand(1, 5, 3, 240, 320, device=device)
            y = (
                model(x[:, :, :2].contiguous())
                if n == "Flow-LSTM"
                else model(x, x, x[:, :, :1]) if n == "DirectMotor" else model(x)
            )
            assert y.shape == (1, 4) and torch.isfinite(y).all()
            del model
        if n in ["Full", "DirectMotor"]:
            assert count == 5339812
        print(n, "parameters", count, "L", window(n), "first frame", first_frame(n))
    for key in BY_NAME:
        terrain = generate(key, seeds[0])
        setup(m, terrain)
        print(key, terrain.entrance, "->", terrain.exit)
    print("Checks passed. No training or navigation experiment started.")


def smoke(device):
    from flight import scene_model, rollout, mj
    from courses import BY_NAME
    from termination import Traverse
    from courses import generate

    # A toy split for exercising the I/O and checkpoints only. Never used by train mode.
    groups = {part: {str(i): 8} for i, part in enumerate(("train", "val", "test"), 1)}
    rng = np.random.default_rng(2026)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(1, 4):
            frames = rng.integers(0, 256, (8, 240, 320, 3), dtype=np.uint8)
            with h5py.File(root / f"expert_data_episode_{i}.h5", "w") as f:
                f["images"] = frames
                f["joystick_commands_local"] = rng.normal(0, 0.1, (8, 4))
                f["motor_commands"] = rng.normal(3.25, 0.01, (8, 4))
                f["timestamps"] = np.arange(8) / 30
        cache = prepare(root, root, ALL, groups)
        for name in ("Full", "Window3", "Window5", "Window7", "Flow-LSTM", "RGB-LSTM"):
            ds = Windows(cache, groups["test"], name, dict(mean=[0] * 4, std=[1] * 4))
            online = History(name)
            for j, im in enumerate(frames):
                z = online.observe(im)
                if j + 1 < first_frame(name):
                    assert z is None
                else:
                    x = ds[j + 1 - first_frame(name)][0]
                    assert len(x) == len(z)
                    for a, b in zip(x, z):
                        np.testing.assert_array_equal(a, b)
        print("Online / cached inputs agree")
        m, _ = scene_model()
        with mj.Renderer(m, height=240, width=320) as r:
            for name in ("CfC", "Full", "DirectMotor"):
                folder = root / name
                train(
                    name,
                    42,
                    folder,
                    cache,
                    groups,
                    dict(
                        lr=0.0003,
                        weight_decay=0.0001,
                        batch_size=2,
                        epochs=1,
                        clip=1.0,
                        factor=0.5,
                        patience=5,
                        min_lr=1e-6,
                    ),
                    device,
                )
                model, norm, epoch = load(name, 42, folder, "best", device, cache)
                replay(name, model, norm, cache, groups, device, folder, 2, True)
                if name == "Full":
                    with np.load(folder / "spatial.npz") as z:
                        assert z["altered"].shape == (1, 2, 2, 12, 4)
                for key in (BY_NAME if name == "Full" else ["Basic"]):
                    trace = rollout(
                        m, r, name, model, norm, device, key, 2189110160, limit=0.205
                    )
                    assert (
                        len(trace["predictions"]) >= 1
                        and np.isfinite(trace["motor"]).all()
                    )
                    if name == "DirectMotor":
                        np.testing.assert_allclose(
                            trace["motor"][-1],
                            np.clip(trace["predictions"][-1, 1:], 0, 13),
                        )
                    print("Short synthetic rollout OK", name, key, flush=True)
    gate = generate("Basic", 42)
    for bad, expected in [(False, "success"), (True, "rim_exit")]:
        t = Traverse(gate)
        for x in range(6, -7, -1):
            event = t.observe(
                (6 - x) / 0.6, np.array([x, gate.center_y(x), 3 if bad else 1.5])
            )
            if event:
                break
        assert event == expected
        if not bad:
            assert t.exit_time == 20.0
    print("Synthetic smoke passed. Temporary files removed.")
