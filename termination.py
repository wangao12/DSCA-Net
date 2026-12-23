"""Stop conditions only. Gate crossings are interpolated between physics steps."""

import numpy as np

ENTRY_CONFIRM_DISTANCE_M = 0.10
ENTRANCE_EXIT_TOLERANCE_M = 0.05


class Traverse:
    """Track the interval from the first entrance crossing to termination."""

    def __init__(self, trench):
        self.trench = trench
        self.previous = None
        self.entry_time = None
        self.entry_confirmed = False
        self.exit_time = None

    def observe(self, time, point):
        gate = self.trench
        s = gate.progress_m(point[0])
        length = gate.progress_m(gate.exit)
        previous = self.previous
        self.previous = (time, point.copy(), s)
        if s < -1e-8:
            if self.entry_confirmed and s < -ENTRANCE_EXIT_TOLERANCE_M:
                return "entrance_exit"
            if not self.entry_confirmed:
                self.entry_time = None
            return None
        if self.entry_time is None:
            entry_time, entry = self.at_plane(previous, time, point, s, 0)
            self.entry_time = entry_time
            if entry[2] > gate.rim_z + 1e-8:
                return "rim_exit"
            if not gate.in_corridor(entry):
                return "side_exit"

        if s >= length - 1e-8:
            exit_time, limit = self.at_plane(previous, time, point, s, length)
        else:
            exit_time, limit = None, point
        if limit[2] > gate.rim_z + 1e-8:
            return "rim_exit"
        if not gate.in_corridor(limit):
            return "side_exit"
        if s >= ENTRY_CONFIRM_DISTANCE_M:
            self.entry_confirmed = True
        if exit_time is not None:
            self.exit_time = exit_time
            return "success"
        return None

    @staticmethod
    def at_plane(previous, time, point, s, plane):
        if previous is None or abs(s - previous[2]) < 1e-12:
            return time, point
        earlier, position, progress = previous
        fraction = np.clip((plane - progress) / (s - progress), 0, 1)
        return earlier + fraction * (time - earlier), position + fraction * (
            point - position
        )
