"""TA-IMM-FF -- loop latency compensation method (docs/LATENCY_COMPENSATION.md).

kinematics -- CV and Singer motion models, Van Loan discretization;
imm        -- IMM filter for a single angle;
delays     -- online estimates of the camera delay and the actuator lag;
predictor  -- TaimmPredictor, registered in PREDICTORS as "taimm"
              (--mode pred_ang --filter taimm).
"""

from .predictor import TaimmPredictor

__all__ = ["TaimmPredictor"]
