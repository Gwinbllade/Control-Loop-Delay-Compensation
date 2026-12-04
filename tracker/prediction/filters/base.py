"""Interface of a state filter of a two-dimensional quantity and its registry.

The filter knows nothing about frames, the camera or the servos: it estimates the position and
velocity of the quantity z = (z1, z2) from noisy measurements at moments t
(s, clock.now()) and predicts it for an arbitrary moment. The units of z are set by
the wrapper mode (tracker/prediction/modes.py): in pred_ang -- absolute servo
angles, °; in pred_img -- coordinates of a point in the frame converted to angular
units by the linear factor DEG_PER_PX. So the filter parameters (q, r, ...)
are given in degrees in both modes.

A new filter -- a new file in this package with the decorator
@FILTERS.register("name", title=..., tip=...). The prediction modes
(pred_img, pred_ang) automatically get new predictors with it,
pred_img_<name>, pred_ang_<name> in tracker.prediction.PREDICTORS.
"""

from abc import ABC, abstractmethod

from ...registry import Registry

FILTERS = Registry("filter")


class StateFilter(ABC):
    """State estimate of a two-dimensional quantity z = (z1, z2): position and velocity.

    Usage cycle:
        update(z, t)        -- a new measurement at moment t;
        coast(t)            -- a step without a measurement (target not found):
                               the state is propagated to moment t by the motion model;
        predict(t_future)   -- position prediction for moment t_future
                               (the state does not change);
        velocity            -- velocity estimate (v1, v2), units of z per second;
        position            -- position estimate at the moment of the last step;
        reset()             -- forget everything; the next update() initializes the filter.

    r_scale in update() -- multipliers of the measurement noise variance per axis
    (e.g. in pred_ang the pan angle noise grows as pan_scale² near the zenith).
    A filter that does not model the noise explicitly may ignore it.
    z[i] = None -- no measurement along axis i (e.g. a person larger than the frame along this axis,
    tracker/prediction/measure.py): the axis is only propagated by the motion model, as in coast().
    The first update() after reset() is given a full measurement.
    """

    def __init__(self):
        self.t = None  # the moment the current estimate refers to

    @property
    def initialized(self):
        return self.t is not None

    @abstractmethod
    def update(self, z, t, r_scale=None) -> None:
        ...

    @abstractmethod
    def coast(self, t) -> None:
        ...

    @property
    @abstractmethod
    def position(self):
        ...

    @property
    @abstractmethod
    def velocity(self):
        ...

    def predict(self, t_future):
        """Prediction by the constant velocity model: z(t) + v·(t_future − t)."""
        (z1, z2), (v1, v2) = self.position, self.velocity
        dt = t_future - self.t
        return z1 + v1 * dt, z2 + v2 * dt

    @abstractmethod
    def reset(self) -> None:
        ...
