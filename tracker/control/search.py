"""Search for a lost target: the camera scans the front hemisphere like a radar.

When the target is not seen for longer than SEARCH_DELAY_S, the controller stops standing still and drives
the camera in a serpentine: pan goes from edge to edge (SEARCH_PAN_MIN..MAX) on one tilt "band",
then the camera shifts to the neighboring band and goes back. The bands evenly cover
the front hemisphere from the horizon to SEARCH_TILT_MIN with a vertical overlap of the field of view
(SEARCH_ROW_OVERLAP · VFOV between bands), so a target hovering still is sure to get
into the frame within one pass. After the last band the direction across bands reverses (back and forth).

The search starts from the band nearest to the current camera tilt and first goes in the direction
where the target was moving or where it was last seen in the frame (it is most likely there). The speed
SEARCH_SPEED_DEG_S is such that the target stays in the frame for tens of frames and the detector manages to
see it (60° field of view at 40 °/s -- 1.5 s, ~45 frames).

The module only computes the commanded angles; the motion is produced by the controller (PanTiltController), which passes them to the driver.
"""

import math

from .. import config


def search_rows(vfov_deg=None):
    """Tilt angles of the search bands, from the horizon upwards (decreasing: TILT_LEVEL = 180° -- horizon)."""
    vfov = config.CAMERA_VFOV_DEG if vfov_deg is None else vfov_deg
    # The upper band (on the tilt scale) -- the lower edge of the frame slightly below the horizon.
    top = min(config.TILT_MAX, config.SEARCH_TILT_MAX) - config.SEARCH_EDGE_FRAC * vfov
    bottom = max(config.TILT_MIN, config.SEARCH_TILT_MIN)
    top = max(top, bottom)
    step = max(1.0, config.SEARCH_ROW_OVERLAP * vfov)
    n = max(1, math.ceil((top - bottom) / step - 1e-9) + 1) if top > bottom else 1
    if n == 1:
        return [top]
    return [top - (top - bottom) * i / (n - 1) for i in range(n)]


class RadarSearch:
    """Serpentine over the bands of the front hemisphere. start() -- start from the current angles, step(dt) -- next angles."""

    def __init__(self, speed_deg_s=None):
        self.speed = config.SEARCH_SPEED_DEG_S if speed_deg_s is None else speed_deg_s
        self.pan = self.tilt = 0.0
        self.rows = []
        self._row = 0
        self._row_step = 1
        self._dir = 1
        self._shifting = False  # True -- moving to the neighboring band, False -- traversing the band in pan
        self.started_at = None

    def _pan_limits(self):
        return (max(config.PAN_MIN, config.SEARCH_PAN_MIN), min(config.PAN_MAX, config.SEARCH_PAN_MAX))

    def start(self, pan, tilt, direction=0, now=None):
        """Start the search from angles (pan, tilt). direction -- +1/−1: which way to go in pan first (0 -- towards the farther side)."""
        self.pan, self.tilt = float(pan), float(tilt)
        self.rows = search_rows()
        self._row = min(range(len(self.rows)), key=lambda i: abs(self.rows[i] - tilt))
        # From the horizon (index 0) -- upwards; from the upper band -- back to the horizon.
        self._row_step = 1 if self._row < len(self.rows) - 1 else -1
        lo, hi = self._pan_limits()
        if direction == 0:
            direction = 1 if hi - self.pan >= self.pan - lo else -1
        self._dir = 1 if direction > 0 else -1
        self._shifting = False
        self.started_at = now

    def _waypoint(self):
        lo, hi = self._pan_limits()
        if self._shifting:
            return self.pan, self.rows[self._row]
        return (hi if self._dir > 0 else lo), self.rows[self._row]

    def _advance(self):
        """Point reached: end of a band -- move to the neighboring one; new band -- traverse it in the other direction."""
        if self._shifting:
            self._shifting = False
            return
        self._dir = -self._dir
        if len(self.rows) > 1:
            nxt = self._row + self._row_step
            if not 0 <= nxt < len(self.rows):
                self._row_step = -self._row_step
                nxt = self._row + self._row_step
            self._row = nxt
            self._shifting = True

    def step(self, dt):
        """Shift the commanded angles by dt seconds along the route at speed speed. Returns (pan, tilt)."""
        budget = self.speed * max(0.0, dt)
        for _ in range(8):  # several route points in one step -- only with a large dt
            wp_pan, wp_tilt = self._waypoint()
            dp, dtl = wp_pan - self.pan, wp_tilt - self.tilt
            dist = math.hypot(dp, dtl)
            if dist <= budget or dist < 1e-6:
                self.pan, self.tilt = wp_pan, wp_tilt
                budget -= dist
                self._advance()
                if budget <= 1e-9:
                    break
            else:
                self.pan += dp / dist * budget
                self.tilt += dtl / dist * budget
                break
        return self.pan, self.tilt
