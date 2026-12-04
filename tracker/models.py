"""Data structures exchanged by the system components."""

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


@dataclass(frozen=True)
class Detection:
    """One found object on a frame (detector output)."""

    x: int  # bounding box in pixels
    y: int
    w: int
    h: int
    timestamp: float  # frame capture time, s (clock.now())
    confidence: float = 1.0
    label: Optional[str] = None  # object class (for YOLO)
    track_id: Optional[int] = None  # number of the tracked object (set by the target selector)
    # Weak detection: conf_low ≤ confidence < detector threshold (config.DET_CONF_LOW). The selector
    # takes it only as a continuation of an existing target (tracker/selection/base.py, _filter_weak).
    weak: bool = False

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def area(self):
        return self.w * self.h


@dataclass(frozen=True)
class Target:
    """Target position estimate (predictor output, controller input).

    x, y -- point in frame pixels where the camera should look
    (for a predicting predictor -- already shifted by the latency).
    vx, vy -- velocity estimate in pixels/s, if the predictor computes it.
    omega_p, omega_t -- angular velocity of the target, °/s on the servo scale, for
             feedforward in the controller; None -- no feedforward.
    ff_gain -- feedforward gain requested by the predictor; None --
             config.FF_GAIN (0 by default, i.e. disabled).
    """

    x: float
    y: float
    timestamp: float
    vx: float = 0.0
    vy: float = 0.0
    omega_p: Optional[float] = None
    omega_t: Optional[float] = None
    ff_gain: Optional[float] = None


@dataclass(frozen=True)
class FrameContext:
    """What is known about a frame besides the image itself (computed by TrackingPipeline).

    theta -- servo angles (pan, tilt) measured by the potentiometers, ° at the moment
             of capture: driver.angles_at(t_cap - CAMERA_DELAY_S); None --
             no feedback. Gives the absolute target angle
             phi = theta + (alpha, beta) (tracker.geometry), independent of
             the rotation of the camera itself.
    cmd   -- angles (pan, tilt) commanded by the controller at the moment before this frame.
    frame_size -- (width, height) of the frame, px.
    horizon_s  -- prediction horizon, s (--horizon).
    theta_at   -- driver.angles_at: measured angles at an arbitrary moment (history
                  ~FEEDBACK_HISTORY_S) or None; needed by predictors that refine
                  the capture moment themselves (tracker/prediction/taimm).
    luma       -- mean frame brightness 0–255 (tracker.lighting.frame_luma) or None.
    light_t    -- moment of the last abrupt lighting change (LightMonitor) or None.
    light_changed -- a new lighting change started on this frame (light_change event).
    """

    t_cap: float
    frame_size: Tuple[int, int]
    theta: Optional[Tuple[float, float]] = None
    cmd: Optional[Tuple[float, float]] = None
    horizon_s: float = 0.0
    theta_at: Optional[Callable[[float], Optional[Tuple[float, float]]]] = field(
        default=None, repr=False, compare=False)
    luma: Optional[float] = None
    light_t: Optional[float] = None
    light_changed: bool = False

    def light_recent(self, t=None, window=None):
        """Whether there was an abrupt lighting change in the last window seconds (default LIGHT_HOLD_S)."""
        if self.light_t is None:
            return False
        from . import config
        t = self.t_cap if t is None else t
        return t - self.light_t <= (config.LIGHT_HOLD_S if window is None else window)

    @property
    def angles(self):
        """Best known camera orientation: measured, otherwise commanded."""
        return self.theta if self.theta is not None else self.cmd
