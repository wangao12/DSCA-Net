"""Common pair encoding and assembly for HDF5 and online camera streams."""

from collections import deque
import cv2
import numpy as np
from models import window, first_frame, BASELINES

H, W = 240, 320


def pair(a, b):
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    nxt = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    u, v = cv2.calcOpticalFlowFarneback(
        gray, nxt, None, 0.5, 3, 15, 3, 5, 1.2, 0
    ).transpose(2, 0, 1)
    mag = np.hypot(u, v) + 1e-8
    g = gray.astype(np.float32) / 255
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    a, b, c = (cv2.GaussianBlur(z, (0, 0), 1.0) for z in (gx * gx, gx * gy, gy * gy))
    lam = np.maximum(0.5 * (a + c - np.hypot(a - c, 2 * b)), 0)
    return np.stack([mag / W, v / mag, u / mag, lam / (lam + 1e-4)]).astype(
        np.float16
    ), np.stack([u / W, v / H]).astype(np.float32)


def assemble(name, frames, features=None):
    """Features include a leading zero at episode start; index j stores pair j-1 -> j."""
    if name == "Flow-LSTM":
        return (np.array(features, dtype=np.float32, copy=True),)
    rgb = (
        np.ascontiguousarray(np.asarray(frames).transpose(0, 3, 1, 2), dtype=np.float32)
        / 255
    )
    if name in BASELINES:
        return (rgb,)
    # DSCA uses only internal pairs and pads the final slot, including the texture mask.
    buf = np.zeros((len(rgb), 4, H, W), dtype=np.float32)
    buf[:-1] = np.asarray(features)[1:]
    return rgb, buf[:, :3], buf[:, 3:]


class History:
    def __init__(self, name):
        self.name = name
        self.frames = deque(maxlen=window(name))
        self.features = deque(maxlen=window(name))
        self.count = 0

    def observe(self, image):
        if image.shape != (H, W, 3) or image.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB at 240 x 320")
        uv = self.name == "Flow-LSTM"
        if uv or self.name not in BASELINES:
            f = (
                pair(self.frames[-1], image)[int(uv)]
                if self.frames
                else np.zeros((2 if uv else 4, H, W), np.float32 if uv else np.float16)
            )
            self.features.append(f)
        self.frames.append(image.copy())
        self.count += 1
        if self.count >= first_frame(self.name):
            return assemble(self.name, self.frames, self.features)
