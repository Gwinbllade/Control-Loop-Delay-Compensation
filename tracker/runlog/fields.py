"""Колонки файлів прогону. Повний опис кожної колонки -- docs/METRICS.md."""

# frames.csv -- один рядок на кадр.
FRAME_FIELDS = [
    "run_id", "frame_idx",
    "t_cap", "t_det_start", "t_det_end", "t_est_end", "t_cmd_ready", "t_cmd_sent",
    "mode", "horizon_s",
    "detected", "n_det", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "conf",
    "u_px", "v_px", "alpha_deg", "beta_deg",
    "theta_p_meas", "theta_t_meas", "t_theta",
    "phi_p", "phi_t", "omega_p", "omega_t", "phi_pred_p", "phi_pred_t",
    "cmd_p", "cmd_t", "missed_count", "track_id",
    "cmd_id",  # номер надісланої команди (зв'язок з cmds.csv), порожньо -- не надсилали
    "luma",  # середня яскравість кадру 0–255 (FrameContext.luma) -- для діагностики зміни світла
    "weak",  # 1 -- обрана детекція слабка (conf_low ≤ conf < conf), прийнята лише як продовження треку
]

# servo.csv -- кожне вимірювання з МК (100 Гц).
SERVO_FIELDS = [
    "t_mcu", "t_pc_recv", "t_mcu_pc",
    "theta_p_cmd", "theta_t_cmd", "adc_p", "adc_t", "theta_p_meas", "theta_t_meas",
    # Після фільтра глітчів потенціометрів (tracker/control/glitch.py) -- саме ці кути
    # повертає angles_at; порожньо -- драйвер без фільтра (віртуальні серво).
    "theta_p_filt", "theta_t_filt",
]

# truth.csv -- еталон від програвача сценарію (симуляції), один рядок на кадр.
TRUTH_FIELDS = [
    "t_display", "scen_frame", "x_screen_px", "y_screen_px",
    "phi_ref_p", "phi_ref_t", "visible",
    "segment", "x_world", "y_world", "z_world",
    # Відволікачі (SimParams.distractors, до 8 = trajectory.MAX_DISTRACTORS): проєкція
    # центру, px; порожньо -- не видно або відволікачів менше.
    *(f"d{i}_{axis}_px" for i in range(1, 9) for axis in ("x", "y")),
    # Час показаного кадру 360-відео від його початку, с (SimParams.video_path, docs/VIDEO360.md);
    # порожньо -- програмна сцена.
    "video_t",
]

# events.csv
EVENT_FIELDS = ["t", "type", "details"]
EVENT_TYPES = ("target_lost", "target_reacquired", "home", "serial_timeout", "frame_drop", "mode_switch",
               # селектор memory (tracker/selection/memory.py, docs/MEMORY.md)
               "track_locked", "track_lost", "track_reidentified", "switch_rejected", "track_released",
               # зміна освітлення (FrameContext.luma, tracker/prediction/box.py)
               "light_change")

# cmds.csv -- кожна надіслана команда кутів і момент її прийому на МК (echo).
CMD_FIELDS = ["cmd_id", "frame_idx", "t_cmd_ready", "t_cmd_sent", "t_cmd_mcu", "cmd_p", "cmd_t"]

FILES = {
    "frames": FRAME_FIELDS,
    "servo": SERVO_FIELDS,
    "truth": TRUTH_FIELDS,
    "events": EVENT_FIELDS,
    "cmds": CMD_FIELDS,
}
