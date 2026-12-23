"""Fixed episode split, training-only normalization, compact reusable caches."""

from pathlib import Path
from functools import lru_cache
import hashlib, json, re, shutil
import numpy as np
import h5py
from torch.utils.data import Dataset
from inputs import H, W, pair, assemble
from models import label, window, first_frame, BASELINES

ROOT = Path(__file__).resolve().parent


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(p)


def reference():
    groups = read_json(ROOT / "split_reference.json")
    ids = [k for g in groups.values() for k in g]
    if len(set(ids)) != 60 or sum(sum(g.values()) for g in groups.values()) != 14400:
        raise ValueError("Invalid split manifest")
    for g, n, total in [("train", 42, 9927), ("val", 9, 2096), ("test", 9, 2137)]:
        assert len(groups[g]) == n and sum(groups[g].values()) - 4 * n == total
    return groups


def inspect(folder, names, groups):
    keys = sorted({label(n) for n in names})
    files = {}
    for path in sorted(folder.glob("*.h5")):
        m = re.fullmatch(
            r"(?:mission_complete_episode_|expert_data_episode_)(\d+)(?:_.*)?\.h5",
            path.name,
        )
        if m:
            eid = str(int(m[1]))
            if eid in files:
                raise ValueError(f"Duplicate episode {eid}")
            files[eid] = path.resolve()
    expected = {k: v for g in groups.values() for k, v in g.items()}
    if set(files) != set(expected):
        raise ValueError(
            f"{folder}: missing IDs {sorted(expected.keys()-files.keys())}, unexpected IDs {sorted(files.keys()-expected.keys())}"
        )
    meta = {}
    for k, n in expected.items():
        path = files[k]
        with h5py.File(path, "r") as f:
            if f["images"].shape not in ((n, H, W, 3), (n, 3, H, W)):
                raise ValueError(f"{path}: expected {n} RGB images, 240x320")
            for key in keys:
                if (
                    key not in f
                    or f[key].shape != (n, 4)
                    or not np.isfinite(f[key][:]).all()
                ):
                    raise ValueError(f"{path}: expected finite {key} ({n},4)")
            if "timestamps" in f:
                t = f["timestamps"][:].reshape(-1)
                if t.size != n or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
                    raise ValueError(f"{path}: invalid timestamps")
        st = path.stat()
        meta[k] = [str(path), st.st_size, st.st_mtime_ns, n]
    return meta


def to_rgb(x):
    if x.shape[0] == 3:
        x = x.transpose(1, 2, 0)
    if x.dtype != np.uint8:
        if not np.isfinite(x).all() or x.min() < 0:
            raise ValueError("Invalid RGB")
        if np.issubdtype(x.dtype, np.floating):
            if x.max() > 1:
                raise ValueError("Floating point RGB must be in [0,1]")
            x = np.rint(x * 255)
        if x.max() > 255:
            raise ValueError("RGB out of range")
    return np.ascontiguousarray(x, dtype=np.uint8)


def prepare(folder, out, names, groups):
    meta = inspect(folder, names, groups)
    digest = hashlib.sha256(
        json.dumps(meta, sort_keys=True).encode() + (ROOT / "inputs.py").read_bytes()
    ).hexdigest()
    cache = out / "cache" / digest[:16]
    write_json(cache / "sources.json", meta)
    kinds = {"rgb": ((H, W, 3), np.uint8)}
    if any(n not in BASELINES for n in names):
        kinds["dual"] = ((4, H, W), np.float16)
    if "Flow-LSTM" in names:
        kinds["uv"] = ((2, H, W), np.float32)
    todo = {
        k: [s for s in kinds if not (cache / k / (s + ".npy")).exists()] for k in meta
    }
    cost = sum(
        meta[k][3] * np.prod(kinds[s][0]) * np.dtype(kinds[s][1]).itemsize
        for k in todo
        for s in todo[k]
    )
    if cost > shutil.disk_usage(cache).free:
        raise OSError(f"Need {cost/2**30:.2f} GiB for preprocessing")
    keys = {label(n) for n in names}
    for i, (k, (path, _, __, n)) in enumerate(meta.items(), 1):
        dest = cache / k
        dest.mkdir(exist_ok=True)
        with h5py.File(path, "r") as f:
            for key in keys:
                if not (dest / (key + ".npy")).exists():
                    tmp = dest / (key + ".tmp.npy")
                    np.save(tmp, f[key][:].astype(np.float32))
                    tmp.replace(dest / (key + ".npy"))
            if not todo[k]:
                continue
            print(f"Cache {i}/{len(meta)} episode {k} {todo[k]}", flush=True)
            buf = {
                s: np.lib.format.open_memmap(
                    dest / (s + ".tmp"),
                    mode="w+",
                    dtype=kinds[s][1],
                    shape=(n, *kinds[s][0]),
                )
                for s in todo[k]
            }
            for j in range(n):
                x = to_rgb(f["images"][j])
                if "rgb" in buf:
                    buf["rgb"][j] = x
                if "dual" in buf or "uv" in buf:
                    if j:
                        motion, uv = pair(prev, x)
                    if "dual" in buf:
                        buf["dual"][j] = motion if j else 0
                    if "uv" in buf:
                        buf["uv"][j] = uv if j else 0
                prev = x
            for s in todo[k]:
                buf[s].flush()
                del buf[s]
                (dest / (s + ".tmp")).replace(dest / (s + ".npy"))
    return cache


def normalization(cache, groups, name):
    values = np.concatenate(
        [np.load(cache / k / (label(name) + ".npy")) for k in groups["train"]]
    ).astype(np.float64)
    return dict(mean=values.mean(0).tolist(), std=values.std(0).clip(1e-8).tolist())


@lru_cache(maxsize=192)
def mmap(p):
    return np.load(p, mmap_mode="r")


class Windows(Dataset):
    def __init__(self, cache, group, name, norm):
        self.cache, self.name = cache, name
        self.mean, self.std = [np.array(norm[k], np.float32) for k in ("mean", "std")]
        self.index = [
            (k, i) for k, n in group.items() for i in range(first_frame(name) - 1, n)
        ]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        k, j = self.index[i]
        root = self.cache / k
        sl = slice(j + 1 - window(self.name), j + 1)
        frames = None if self.name == "Flow-LSTM" else mmap(root / "rgb.npy")[sl]
        features = None
        if self.name == "Flow-LSTM":
            features = mmap(root / "uv.npy")[sl]
        if self.name not in BASELINES:
            features = mmap(root / "dual.npy")[sl]
        y = mmap(root / (label(self.name) + ".npy"))[j].copy()
        return (
            assemble(self.name, frames, features),
            (y - self.mean) / self.std,
            y,
            int(k),
            j,
        )
