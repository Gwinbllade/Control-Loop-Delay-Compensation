"""Логування прогонів: runs/<run_id>/ з config.json, frames/servo/truth/events/cmds.csv, runtime.json.

Опис файлів і колонок -- docs/METRICS.md.
"""

from .fields import CMD_FIELDS, EVENT_FIELDS, FRAME_FIELDS, SERVO_FIELDS, TRUTH_FIELDS
from .recorder import TrackingRecorder
from .run_logger import NullLogger, RunLogger, make_run_id
from .session import finish_run_logging, run_config, start_run_logging

__all__ = ["RunLogger", "NullLogger", "TrackingRecorder", "make_run_id",
           "run_config", "start_run_logging", "finish_run_logging",
           "FRAME_FIELDS", "SERVO_FIELDS", "TRUTH_FIELDS", "EVENT_FIELDS", "CMD_FIELDS"]
