"""Closed-loop rollouts and raw traces, without aggregate metrics."""

from pathlib import Path
import json, hashlib
import mujoco as mj
import numpy as np
import torch
from models import MAIN
from inputs import History
from control import Feedback
from courses import generate, BY_NAME, ORIGINAL
from termination import Traverse

ROOT = Path(__file__).resolve().parent


def paper_courses(name):
    if name in MAIN:
        return tuple(BY_NAME)
    if name == "DirectMotor":
        return ("Basic",)
    return ORIGINAL


def scene_model():
    root = ROOT / "drone"
    m = mj.MjModel.from_xml_path(str(root / "low_freq_scene_x2.xml"))
    if m.nmesh < 1 or m.mesh("X2_lowpoly").vertnum.item() == 0:
        raise RuntimeError("Missing X2 visual mesh")
    if m.texture("X2_lowpoly_texture_SpinningProps_1024").width.item() <= 0:
        raise RuntimeError("Missing X2 texture")
    print("Loaded full X2 mesh and texture")
    return m, "original"


def collision(m, d):
    for c in d.contact:
        if (
            c.dist <= 1e-6
            and c.geom1 >= 0
            and c.geom2 >= 0
            and m.geom_bodyid[c.geom1] != m.geom_bodyid[c.geom2]
        ):
            return True
    return False


def setup(m, terrain):
    m.hfield_data[:] = terrain.field
    d = mj.MjData(m)
    d.qpos[:3] = terrain.spawn()
    d.ctrl[:] = 1.325 * 9.81 / 4
    camera = m.camera("drone_eye").id
    for yaw in (0.0, np.pi):
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mj.mj_forward(m, d)
        if d.cam_xmat[camera].reshape(3, 3)[0, 2] > 1e-6:
            break
    else:
        raise RuntimeError("Camera faces away from the course")
    if collision(m, d):
        raise RuntimeError("Initial contact at spawn")
    return d, yaw


@torch.inference_mode()
def rollout(m, renderer, name, model, norm, device, course, seed, limit=20.0):
    terrain = generate(course, seed)
    d, yaw = setup(m, terrain)
    dt = m.opt.timestep
    state = Traverse(terrain)
    hist = History(name)
    direct = name == "DirectMotor"
    controller = None if direct else Feedback(d.qpos[:3], yaw)
    mean, std = [np.array(norm[key]) for key in ("mean", "std")]
    cmd = d.ctrl.copy() if direct else np.zeros(4)
    rows = []
    observations = []
    next_frame = 0.0
    while True:
        t = float(d.time)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("Bad physics state")
        xyz = d.qpos[:3].copy()
        if t > limit:
            prev = rows[-1]
            xyz = prev[1:4] + (xyz - prev[1:4]) * ((limit - prev[0]) / (t - prev[0]))
        event = state.observe(min(t, limit), xyz)
        if collision(m, d):
            event = "environment_contact"
        elif xyz[2] < -0.1:
            event = "below_terrain"
        elif t >= limit and event is None:
            event = "timeout"
        if event is not None:
            break
        if t + dt / 2 >= next_frame:
            next_frame += 1 / 30
            renderer.update_scene(d, camera="drone_eye")
            inputs = hist.observe(terrain.image(renderer.render()))
            if inputs is not None:
                y = model(*(torch.from_numpy(x)[None].to(device) for x in inputs))
                cmd = y[0].cpu().numpy() * std + mean
                if not np.isfinite(cmd).all():
                    raise FloatingPointError("Bad policy output")
                observations.append([t, *cmd])
        raw = cmd if direct else controller.step(d, cmd, dt)
        if not np.isfinite(raw).all():
            raise FloatingPointError("Bad motor command")
        d.ctrl[:] = np.clip(raw, *m.actuator_ctrlrange.T)
        rows.append(np.r_[t, d.qpos, d.qvel, d.ctrl])
        mj.mj_step(m, d)
        if d.time <= t:
            raise RuntimeError("Physics clock reset")
        mj.mj_forward(m, d)
    a = np.array(rows).reshape(-1, 18)
    return dict(
        time=a[:, 0],
        qpos=a[:, 1:8],
        qvel=a[:, 8:14],
        motor=a[:, 14:18],
        predictions=np.asarray(observations).reshape(-1, 5),
        end_xyz=xyz,
        end_time=min(t, limit),
        gate_time=state.exit_time if event == "success" else np.nan,
        event=event,
        course=course,
        scene_seed=seed,
        terrain_json=json.dumps(terrain.parameters),
        width=terrain.width,
        entrance=terrain.entrance,
        exit=terrain.exit,
        field_hash=hashlib.sha256(terrain.field.tobytes()).hexdigest(),
    )


def fly(name, seed, model, norm, device, folder, courses, trials, checkpoint_epoch):
    seeds = json.loads((ROOT / "scenes.json").read_text())
    if not 1 <= trials <= len(seeds):
        raise ValueError("Expected 1–50 trials")
    m, mode = scene_model()
    with mj.Renderer(m, height=240, width=320) as renderer:
        for course in courses or paper_courses(name):
            dest = folder / "flight" / mode / course
            dest.mkdir(parents=True, exist_ok=True)
            for i, s in enumerate(seeds[:trials], 1):
                trace = rollout(m, renderer, name, model, norm, device, course, s)
                print(name, seed, course, i, trace["event"], flush=True)
                path = dest / f"{i:02d}_{s}.npz"
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    **trace,
                    model=name,
                    train_seed=seed,
                    epoch=checkpoint_epoch,
                    scene_mode=mode,
                )
                tmp.replace(path)
