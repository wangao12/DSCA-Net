"""Table 4. Gate positions, relief generation and single-condition changes."""

from dataclasses import dataclass
import numpy as np
from heightfields import sine, parabola

ORIGINAL = ("Basic", "Longer", "Parabolic")


@dataclass(frozen=True)
class Course:
    key: str
    family: str
    width: float = 1.0
    amplitude: float = 1.0
    lateral: float = 0.0  # fraction of course half-width at entrance
    visual: str = "clean"
    end: float = -11.0


COURSES = (
    Course("Basic", "sine", end=-6.0),
    Course("Longer", "sine"),
    Course("Parabolic", "parabola", end=-10.0),
    Course("chicane", "chicane"),
    Course("double_bend", "double_bend"),
    Course("asymmetric_bend", "asymmetric_bend"),
    Course("chicane_narrow", "chicane", width=0.72),
    Course("double_bend_narrow", "double_bend", width=0.72),
    Course("chicane_sharper", "chicane", amplitude=1.25),
    Course("chicane_left", "chicane", lateral=-0.30),
    Course("chicane_right", "chicane", lateral=0.30),
    Course("chicane_dim", "chicane", visual="dim"),
)


def center(x, family, scale, mirror):
    x = np.asarray(x)
    s = np.clip((6.0 - x) / 17.0, 0.0, 1.0)
    if family == "chicane":
        shape = 1.7 * (np.tanh((s - 0.25) / 0.11) - np.tanh((s - 0.70) / 0.11) - 1)
    elif family == "double_bend":
        shape = 2.3 * (
            np.exp(-(((s - 0.32) / 0.16) ** 2)) - np.exp(-(((s - 0.71) / 0.13) ** 2))
        )
    elif family == "asymmetric_bend":
        # One broad turn with a short, unequal return bend.
        shape = 2.5 * np.exp(-(((s - 0.38) / 0.26) ** 2)) - 1.4 * np.exp(
            -(((s - 0.78) / 0.10) ** 2)
        )
    else:
        raise ValueError(family)
    return mirror * scale * shape


BY_NAME = {c.key: c for c in COURSES}


@dataclass
class Terrain:
    course: Course
    field: np.ndarray
    parameters: dict
    entrance: float
    exit: float
    width: float
    center_y: object
    rim_z: float = 2.4

    def progress_m(self, x):
        return self.entrance - x

    def in_corridor(self, p):
        return (
            abs(p[1]) <= 12 + 1e-8
            and abs(p[1] - self.center_y(p[0])) <= self.width / 2 + 1e-8
        )

    def spawn(self):
        return (
            10.0 if self.course.key == "Parabolic" else 7.0,
            float(self.center_y(self.entrance) + self.course.lateral * self.width / 2),
            1.5,
        )

    def image(self, rgb):
        return (
            np.rint(rgb * 0.55).astype(np.uint8) if self.course.visual == "dim" else rgb
        )


def generate(name, seed):
    c = BY_NAME[name]
    rng = np.random.RandomState(seed)
    if name == "Parabolic":
        # v5: Drone.__init__ draws once, then initialize() installs a second draw.
        parabola(rng)
        field, p = parabola(rng)

        def line(x):
            return -0.05 * (x - 2.0) ** 2 + 2.0

        entrance = 10.0
    else:
        field, p = sine(c.end, rng)
        entrance = 6.0

        def old(x):
            return p["amplitude"] * np.sin(2 * np.pi * x / p["wavelength"])

        line = old
        if c.family != "sine":
            other = np.random.default_rng(seed)
            scale = c.amplitude * other.uniform(0.85, 1.15)
            mirror = int(other.choice([-1, 1]))
            p.update(scale=scale, mirror=mirror)

            def line(x):
                return center(x, c.family, scale, mirror)

            grid = np.linspace(-12, 12, 257)
            z = field.astype(np.float32).reshape(257, 257)
            for j, x in enumerate(grid):
                z[:, j] = np.interp(
                    old(x) + (grid - line(x)) / c.width, grid, z[:, j].copy()
                )
            field = z.ravel()
    return Terrain(
        c,
        field.astype(np.float32),
        p,
        entrance,
        c.end,
        p["trench_width"] * c.width,
        line,
    )
