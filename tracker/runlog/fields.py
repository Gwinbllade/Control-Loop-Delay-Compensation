"""Columns of the run files. Full description of each column -- docs/METRICS.md."""

# frames.csv -- one row per frame.
FRAME_FIELDS = [
    "run_id", "frame_idx",
    "t_cap", "t_det_start", "t_det_end", "t_est_end", "t_cmd_ready", "t_cmd_sent",
    "mode", "horizon_s",
    "detected", "n_det", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "conf",
    "u_px", "v_px", "alpha_deg", "beta_deg",
    "theta_p_meas", "theta_t_meas", "t_theta",
    "phi_p", "phi_t", "omega_p", "omega_t", "phi_pred_p", "phi_pred_t",
    "cmd_p", "cmd_t", "missed_count", "track_id",
    "cmd_id",  # number of the sent command (link to cmds.csv), empty -- nothing was sent
    "luma",  # mean frame brightness 0–255 (FrameContext.luma) -- for diagnosing light changes
    "weak",  # 1 -- the chosen detection is weak (conf_low ≤ conf < conf), accepted only as a track continuation
    "searching",  # 1 -- the camera is searching for a lost target ("radar" search, tracker/control/search.py)
]

# servo.csv -- every measurement from the MCU (100 Hz).
SERVO_FIELDS = [
    "t_mcu", "t_pc_recv", "t_mcu_pc",
    "theta_p_cmd", "theta_t_cmd", "adc_p", "adc_t", "theta_p_meas", "theta_t_meas",
    # After the potentiometer glitch filter (tracker/control/glitch.py) -- these are the angles
    # returned by angles_at; empty -- driver without the filter (virtual servos).
    "theta_p_filt", "theta_t_filt",
]

# truth.csv -- ground truth from the scenario player (simulation), one row per frame.
TRUTH_FIELDS = [
    "t_display", "scen_frame", "x_screen_px", "y_screen_px",
    "phi_ref_p", "phi_ref_t", "visible",
    "segment", "x_world", "y_world", "z_world",
    "speed_m_s",  # true linear speed of the target, m/s (varies when SimParams.speed_var > 0)
    "latency_s",  # true frame latency, s (varies when SimParams.latency_profile != "const")
    # Servo angles the frame was rendered with = the true optical axis (differs from the potentiometer reading
    # only with SimParams.render_scale / render_backlash_deg); the "view" error is computed from them.
    "cam_pan", "cam_tilt",
    # Time of the shown 360-video frame from its start, s (SimParams.video_path, docs/VIDEO360.md);
    # empty -- the software-rendered scene.
    "video_t",
]

# events.csv
EVENT_FIELDS = ["t", "type", "details"]
EVENT_TYPES = ("target_lost", "target_reacquired", "home", "serial_timeout", "frame_drop", "mode_switch",
               # memory selector (tracker/selection/memory.py, docs/MEMORY.md)
               "track_locked", "track_lost", "track_reidentified", "switch_rejected", "track_released",
               # lighting change (FrameContext.luma, tracker/prediction/box.py)
               "light_change",
               # Arduino clock synchronization (tracker/control/driver.py)
               "clock_sync", "mcu_reset",
               # search for a lost target (tracker/control/controller.py, search.py)
               "search_start", "search_found")

# cmds.csv -- every sent angle command and the moment it was received on the MCU (echo).
# t_cmd_mcu_us -- raw micros() of the echo (since 02.12.2026): with it t_cmd_mcu can be recomputed
# offline if the clock synchronization was poor (tools/resync_servo_time.py).
CMD_FIELDS = ["cmd_id", "frame_idx", "t_cmd_ready", "t_cmd_sent", "t_cmd_mcu", "cmd_p", "cmd_t",
              "t_cmd_mcu_us"]

FILES = {
    "frames": FRAME_FIELDS,
    "servo": SERVO_FIELDS,
    "truth": TRUTH_FIELDS,
    "events": EVENT_FIELDS,
    "cmds": CMD_FIELDS,
}
