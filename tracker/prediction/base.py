from abc import ABC, abstractmethod
from typing import Optional

from ..models import Detection, FrameContext, Target
from ..registry import Registry

# Predictor registry. Each entry has meta mode (aiming mode from the spec:
# reactive / pred_img / pred_ang or a new one) and filter (ema / ab / kalman or
# a new one). The pair (--mode, --filter) in main.py selects the entry via predictor_for().
# A new approach -- a new file in tracker/prediction/ with the decorator
# @PREDICTORS.register("name", mode=..., filter=..., title=..., tip=...).
PREDICTORS = Registry("predictor")


class Predictor(ABC):
    """Predictor interface: detection history -> where the camera should look.

    Called on every frame. detection=None means that the target was not found on this
    frame; the predictor may return a prediction (if it can "coast" the target
    blindly) or None -- then the controller holds the current position.

    ctx (tracker.models.FrameContext) -- the measured camera angle at the moment
    of capture (ctx.theta), commanded angles, frame size and prediction horizon.
    A predictor in absolute angles computes phi = theta + (alpha, beta)
    (tracker.geometry.absolute_angles), predicts phi over the horizon and
    returns a Target in pixels of THIS frame (geometry.absolute_to_pixel
    relative to ctx.theta) -- the controller then aims the camera at the prediction unchanged.

    For logging (frames.csv) a predicting predictor sets the attributes
    omega = (ω_p, ω_t), °/s and phi_pred = (φ_p, φ_t), ° after update().
    """

    @abstractmethod
    def update(self, detection: Optional[Detection], timestamp: float,
               ctx: Optional[FrameContext] = None) -> Optional[Target]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...
