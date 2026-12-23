"""Optional Fig. 16 input weighting maps. No error metrics or plots."""

import cv2
import numpy as np
from inputs import pair


def comparison_masks(first, second):
    texture = pair(first, second)[0][3].astype(np.float32)

    def estimate(a, b):
        return cv2.calcOpticalFlowFarneback(
            cv2.cvtColor(a, cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(b, cv2.COLOR_RGB2GRAY),
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )

    forward = estimate(first, second)
    backward = estimate(second, first)
    u, v = forward.transpose(2, 0, 1)
    magnitude = np.hypot(u, v) + 1e-8
    mag = np.clip(-np.expm1(-magnitude / (np.quantile(magnitude, 0.3) + 1e-8)), 0.1, 1)
    rows, cols = u.shape
    y, x = np.indices(u.shape, dtype=np.float32)
    x += u
    y += v
    valid = (x >= 0) & (x <= cols - 1) & (y >= 0) & (y <= rows - 1)
    back = cv2.remap(backward, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb = np.where(
        valid,
        np.exp(
            -np.square(forward + back).sum(-1)
            / (0.01 * (forward**2 + back**2).sum(-1) + 0.5)
        ),
        0,
    )
    return dict(
        texture=texture, magnitude=mag, consistency=fb, combined=np.sqrt(fb * texture)
    )
