"""TA-IMM-FF -- метод компенсації затримки контуру (docs/LATENCY_COMPENSATION.md).

kinematics -- моделі руху CV і Зінгера, дискретизація Ван Лоана;
imm        -- IMM-фільтр для одного кута;
delays     -- онлайн-оцінки затримки камери і запізнення приводу;
predictor  -- TaimmPredictor, зареєстрований у PREDICTORS як "taimm"
              (--mode pred_ang --filter taimm).
"""

from .predictor import TaimmPredictor

__all__ = ["TaimmPredictor"]
