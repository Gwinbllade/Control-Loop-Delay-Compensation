"""All settings of the tracking system in one place."""

# ---- Camera ----
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Camera field of view (deg). A typical USB camera: 55-70 horizontally.
# Needed to convert the error in pixels into servo rotation degrees.
CAMERA_HFOV_DEG = 60.0
CAMERA_VFOV_DEG = 45.0
DEG_PER_PX_X = CAMERA_HFOV_DEG / FRAME_WIDTH
DEG_PER_PX_Y = CAMERA_VFOV_DEG / FRAME_HEIGHT
# Frame repeats (tracker/camera.py, FrameDeduper): cap.read() returns the same frame
# several times in a row (a webcam really gives ~8 new frames/s). A frame that differs
# from the previous new one by less than CAMERA_DUP_DIFF on average (0–255) --
# is a repeat and is skipped; longer than CAMERA_DUP_MAX_WAIT_S without a new one -- it is returned as is.
CAMERA_DEDUP = True
CAMERA_DUP_DIFF = 0.5
CAMERA_DUP_MAX_WAIT_S = 0.5

# ---- Red blob detection ----
# In HSV, red lies at both ends of the scale (0 and 180) -- two ranges.
RED_HSV_RANGES = [
    ((0, 120, 70), (10, 255, 255)),
    ((170, 120, 70), (180, 255, 255)),
]
MIN_CONTOUR_AREA = 100  # smaller red blobs (noise) are ignored

# ---- Prediction / smoothing ----
# Smoothing of the object coordinates (EMA), so that small detection noise
# does not turn into servo jitter. 0 = no smoothing, 1 = does not move.
POS_SMOOTHING_ALPHA = 0.7
# How many frames in a row the object may be "not found" before
# we consider it truly lost and reset the position smoothing.
# Without this, flickering detection (mask noise, partial occlusion) would reset
# the filter every few frames and the servo would jerk.
MAX_MISSED_FRAMES = 3

# ---- Pan-tilt control ----
# Axis direction: if the servo runs away from the object -- change the sign.
PAN_DIR = -1
TILT_DIR = 1

# What fraction of the angular error we correct per second (1/s).
# The error is measured with a delay (camera + serial + servo motion ~0.2-0.3 s),
# so TRACK_GAIN * delay must be < ~0.5, otherwise the servo overshoots the
# center and starts oscillating. Overshoot -> decrease; too slow -> increase.
TRACK_GAIN = 3.0
# The same applies when there is feedback from the potentiometers (see below).
# Then the error is computed from the measured camera angle at the moment of capture,
# the delay is not in the loop, and the gain can be taken much larger.
FB_TRACK_GAIN = 8.0
MAX_SPEED_DEG_S = 150.0  # limit on the rotation speed, deg/s
MAX_DT_S = 0.1  # dt is limited so that after a freeze there is no large jerk
DEADZONE_PX = 12

# Limits on the servo scale (0..180 -- full travel). Pan: HOME_PAN ± 90°.
# Tilt: from the wall (0° + margin) upward, the angle grows upward.
# Must match PAN/TILT_MIN/MAX in pan_tilt_control.ino -- the driver
# checks this against the READY line. For how to set them -- see README.
PAN_MIN, PAN_MAX = 0, 180  # HOME_PAN ± 90°
TILT_MIN, TILT_MAX = 15, 180  # below 15° the camera does not go down (margin from the wall)

# Home position: the camera slowly goes here (~50 °/s, PARK_DELAY_MS in the sketch)
# at startup and on exit. The main value is HOME_PAN /
# HOME_TILT in pan_tilt_control.ino: the sketch sends it in the READY line
# (HOME=90,150), and with a real camera the driver takes exactly that one. These numbers --
# are fallbacks, for firmware without HOME=; keep them the same as in the sketch.
HOME_PAN, HOME_TILT = 90, 150
# Mounting geometry: the tilt at which the camera looks straight ahead at the horizon.
# 180° -- horizon, 90° -- zenith, 0° -- backward (the camera passes through the zenith and
# looks backward "upside down"). Needed for the controller: a pan rotation shifts
# the image by Δ·cos(tilt − TILT_LEVEL_DEG), beyond the zenith -- in the opposite direction.
TILT_LEVEL_DEG = 180.0
# pan at which the camera looks straight ahead (for the simulation).
PAN_FORWARD_DEG = 90.0
# Near the zenith cos(tilt) -> 0; we limit the pan correction to 1/PAN_TILT_COS_MIN (= 4 times).
PAN_TILT_COS_MIN = 0.25
# How long to wait for the servos to reach home. With feedback --
# until the measured angles differ from the home ones by less than
# HOME_TOLERANCE_DEG, but no longer than HOME_TIMEOUT_S. Without it the position is
# unknown, so simply HOME_SETTLE_S (the Arduino is already at HOME after a reset anyway).
HOME_SETTLE_S = 1.5
HOME_TIMEOUT_S = 5.0
HOME_TOLERANCE_DEG = 3.0  # not less than OFFSET_MAX_DEG: the static difference is not yet accounted for here

# ---- Communication with Arduino ----
SERIAL_BAUD = 115200
# The Arduino resets when the port is opened. The driver waits for the
# "READY" line from the sketch, but no longer than this many seconds.
SERIAL_BOOT_TIMEOUT_S = 4.0
# Often and in small steps -- this keeps the motion smooth. A longer interval = a larger
# delay in the control loop = stronger oscillations.
SEND_INTERVAL_S = 0.03

# ---- Feedback: servo potentiometers ----
# The Arduino sends the measured pan/tilt angles every 10 ms (pan_tilt_control.ino,
# FEEDBACK_PERIOD_MS). Without calibration (python main.py --calibrate) the angles
# are not sent, and the controller works as before, without feedback.
FEEDBACK_ENABLED = True
FEEDBACK_HISTORY_S = 1.0  # how many seconds of measurements to keep for finding the angle at the frame moment
FEEDBACK_TIMEOUT_S = 0.2  # if there are no measurements for longer -- we assume there is no feedback
# Synchronization of the Arduino clock with the PC (the "T" requests, see control/clocksync.py):
# a series of requests at startup and then once every CLOCK_SYNC_PERIOD_S (the Uno resonator drift).
CLOCK_SYNC_INITIAL = 20
CLOCK_SYNC_PERIOD_S = 0.25  # several requests per 1 s interval -- the best one is selected
# Time requests start from the end of the driver constructor, even if the READY line did not
# arrive (corrupted at startup): otherwise the slope stayed 0 and the MCU time in the logs drifted
# by ~2.5 ms/s (GUI series 01.12.2026, 18.6 s over 2 h).
CLOCK_SYNC_STALE_S = 5.0  # without T replies for longer -- a warning and a clock_sync event
CLOCK_SYNC_LOG_S = 10.0  # how often to write the sync state as a clock_sync event to events.csv
CLOCK_SYNC_RESET_S = 1.0  # a jump of the offset "PC − MCU" larger than this -- the Arduino reset, resync from scratch
# How many frames earlier the frame was captured than Camera.read() returned it
# (exposure + USB transfer). The camera angle is taken at the moment
# timestamp - CAMERA_DELAY_S. Too small a value causes overshoot (the camera
# runs past the target), too large only slightly slows the aiming. Typically 0.03-0.1 s.
# This value is for the simulation (by default equal to --sim-latency); with a
# real camera build_pipeline replaces it with REAL_CAMERA_DELAY_S (or --camera-delay).
CAMERA_DELAY_S = 0.05
# Delay of a real USB camera. Estimated from live runs on 29.11.2026 (python analyze.py camdelay:
# the delay at which the person's angle φ = θ(t_cap − d) + α is smoothest): in 7 runs with noticeable
# camera motion 130–240 ms, median 160 ms. With 0.05 s the controller assumed the frame was captured almost now, the motion of the camera itself
# leaked into the "person position", and with prediction (kalman, taimm) the loop became unstable:
# the camera oscillated around a standing person (in the simulation with such an error -- 20° at stops).
REAL_CAMERA_DELAY_S = 0.16
# Potentiometer glitch filter (tracker/control/glitch.py): when the MG995 starts moving, the
# potentiometer reading jumps against the motion by 10–30° for 30–50 ms. The true angle lies between the
# previous estimate and the command (± GLITCH_CMD_TOL_DEG) and changes no faster than
# GLITCH_MAX_SPEED_DEG_S; a measurement outside this corridor is clipped (± GLITCH_NOISE_DEG for noise).
FEEDBACK_GLITCH_FILTER = True
GLITCH_CMD_TOL_DEG = 4.0
GLITCH_NOISE_DEG = 1.0
GLITCH_MAX_SPEED_DEG_S = 450.0
GLITCH_DRIFT_DEG_S = 30.0  # how fast the corridor widens while measurements are being clipped (so it does not get stuck)
# Static difference "measured - commanded angle" (calibration error, the servo dead
# zone, rounding of the command to integers). Without accounting for it the camera
# stops short of the target. It is estimated only when the servo is at rest:
# the command has not changed for longer than OFFSET_SETTLE_S, and the measured angle over 0.1 s
# has changed by less than OFFSET_MOTION_DEG.
OFFSET_SETTLE_S = 0.3
OFFSET_MOTION_DEG = 0.5
OFFSET_ALPHA = 0.1  # fraction of the new value at each frame
OFFSET_MAX_DEG = 3.0  # a larger difference is a fault, not an error; recalibrate
# Protection against false feedback (swapped wires, poor
# calibration): if the measured angle differs from the commanded one by more than
# FEEDBACK_FAULT_DEG for longer than FEEDBACK_FAULT_S, feedback
# is disabled until the program restarts. During normal motion the servo
# lags behind the command by no more than ~25° and only briefly.
FEEDBACK_FAULT_DEG = 30.0
FEEDBACK_FAULT_S = 1.0
CALIBRATION_TIMEOUT_S = 30.0  # calibration on the Arduino takes ~10-20 s

# ---- Object memory (memory selector, tracker/selection/memory.py) ----
# Tracking of the FIRST locked object when several similar ones are in the frame.
# Method, equations and choice of values -- docs/MEMORY.md. All angles are in the servo scale, °;
# for pan the tolerances and noises are multiplied by |pan_scale(tilt)| (near the zenith pan is "stretched").
MEMORY_CONFIRM_FRAMES = 5  # capture: this many frames in a row of the matched position (≈ 0.17 s at 30 fps)
MEMORY_TIMEOUT_S = 3.0  # how many seconds to wait for this exact target after losing it
MEMORY_AFTER_TIMEOUT = "keep"  # "keep" -- continue with this target only (by appearance); "reacquire" -- capture a new one
MEMORY_LOST_FRAMES = 3  # this many frames in a row without matching -- the LOST state (like MAX_MISSED_FRAMES)
# Kalman filter with constant velocity in absolute angles φ = θ + (α, β).
MEMORY_MEAS_SIGMA_DEG = 0.5  # RMS of the measurement of φ (frame center + potentiometer noise + synchronization), °
MEMORY_ACCEL_Q = 400.0  # spectral density of the white noise of the angular acceleration, °²/s³
MEMORY_INIT_VEL_SIGMA = 60.0  # velocity uncertainty of a new candidate, °/s
MEMORY_VEL_TAU_S = 0.7  # during loss the velocity prediction decays with this time constant, s
# Gating.
MEMORY_GATE_CHI2 = 13.8  # threshold for the squared Mahalanobis distance (χ², 2 degrees of freedom, P = 0.999)
MEMORY_GATE_MIN_DEG = 1.5  # the gate is not narrower than this angular radius (frame merging, uneven blob center)
MEMORY_REID_SPEED_DEG_S = 30.0  # during loss the gate radius grows with speed, °/s ...
MEMORY_REID_GATE_MAX_DEG = 25.0  # ... up to this radius, °
MEMORY_REID_CONFIRM_FRAMES = 2  # re-identification outside the Mahalanobis gate -- this many frames in a row
# Matching cost function: w_pos·c_pos + w_size·c_size + w_app·c_app, each term in [0, 1].
MEMORY_W_POS = 1.0
MEMORY_W_SIZE = 0.5
MEMORY_W_APP = 1.0
MEMORY_SIZE_RATIO_MAX = 2.0  # the angular size differs by more than this many times -- not the same target
MEMORY_APP_MAX = 0.6  # Bhattacharyya distance threshold of the histograms during tracking (0 -- identical, 1 -- different)
MEMORY_REID_APP_MAX = 0.4  # a stricter threshold for re-identification after loss
# Appearance descriptor: 2D H-S histogram of the frame content with an Epanechnikov kernel.
MEMORY_HIST_BINS = (16, 8)  # H × S bins
MEMORY_HIST_ALPHA = 0.1  # update rate of the histogram and the size (only on confident matching)
MEMORY_UPDATE_COST = 0.6  # "confident" matching: the cost is not higher and there are no other objects in the gate
MEMORY_MAX_CANDIDATES = 8  # how many candidates to track at the same time before capture
# Frame merging: a detection in the gate that is wider or taller than the model by this many times -- probably
# the target merged with a neighboring object. We return it (the camera follows the blob), but do not
# update the filter: velocity prediction separates the objects after crossing. Longer than MEMORY_MERGE_MAX_S
# -- this is already a real size change (the target came closer), the model is updated.
MEMORY_MERGE_RATIO = 1.35
MEMORY_MERGE_MAX_S = 0.5
# Exclusion principle: after capture the other objects are also tracked by filters; a detection that is
# better explained by an object observed in the same frame as the target (hence certainly not the target) is not
# taken by the target. Without this, a target that disappeared exactly at a crossing would be "intercepted" by a distractor.
MEMORY_EXCLUSION = True
MEMORY_OTHERS_MAX_MISSES = 10  # another object is forgotten after this many frames without detection

# ---- Motion prediction: modes pred_img / pred_ang (tracker/prediction/modes.py) ----
# Filters (tracker/prediction/filters/) estimate the position and velocity of the target
# and predict it over the horizon h (--horizon) to compensate for the loop
# delay. The filter parameters are in degrees in both modes (pred_img
# converts pixels to angular units via DEG_PER_PX). The values are tuned
# in simulation, the rationale is in docs/PREDICTION.md.
PRED_EMA_ALPHA = POS_SMOOTHING_ALPHA  # EMA: weight of the new measurement (as in reactive)
PRED_AB_ALPHA = 0.5  # α-β: position correction coefficient
PRED_AB_BETA = None  # α-β: velocity correction; None -- β = α²/(2 − α) (Benedict–Bordner)
PRED_KALMAN_Q = 2000.0  # Kalman CV: variance of the target acceleration σ_a², (°/s²)²
PRED_KALMAN_R = 0.1  # Kalman CV: variance of the angle measurement noise σ_z², °²
PRED_KALMAN_V0 = 60.0  # Kalman CV: RMS of the unknown initial velocity, °/s
# Prediction limits: so that the noise of the velocity estimate does not throw the camera.
PRED_MAX_HORIZON_S = 1.0  # a larger horizon is clipped to this
# |prediction − current estimate| per axis no more than, °. HFOV/4: a camera aimed at the
# prediction keeps the current target position in the frame even during a turn (C1 up to 90 °/s).
PRED_MAX_SHIFT_DEG = 15.0
# Blind tracking: this many frames in a row without detection the predictor tracks the target
# by prediction (≈ 0.33 s at 30 fps -- the longest disappearance in C5), then resets the state.
PRED_MAX_MISSED = 10
# Gating: a measurement farther than this many degrees from the prediction is another
# object or a jump in the camera angle estimate; the filter restarts from it.
PRED_GATE_DEG = 20.0

# ---- Delay compensation: feedforward and the TA-IMM-FF predictor ----
# (docs/LATENCY_COMPENSATION.md; tracker/prediction/taimm/)
# Feedforward by the angular velocity of the target in the controller:
# rotation speed = K·error + FF_GAIN·ω_target. It acts only if the predictor
# has passed ω in Target.omega_p/omega_t; Target.ff_gain (if set) replaces FF_GAIN.
# 0 -- as before (no other mode changes).
FF_GAIN = 0.0
TAIMM_FF = True  # the predictor requests feedforward (Target.ff_gain = TAIMM_FF_GAIN)
TAIMM_FF_GAIN = 1.0  # 1 -- fully removes the steady lag ω/K of the proportional controller
# Feedforward by the target velocity (per axis): below |ω̂| = TAIMM_FF_LO it is off, above TAIMM_FF_HI it is full,
# linear in between, °/s; the rest of the lag ω/K is covered by the horizon. TAIMM_FF_HI = None -- full at any
# speed (this was the case before 04.12.2026). docs/LATENCY_COMPENSATION.md, section 5.11.
TAIMM_FF_LO = 15.0
TAIMM_FF_HI = 45.0
TAIMM_ALIGN = "online"  # measurement time moment: online (τ_cam is estimated) / fixed (CAMERA_DELAY_S) / none
TAIMM_LAG = "online"  # actuator lag: online (estimated) / fixed (TAIMM_ACT_LAG_S)
TAIMM_ACT_LAG_S = 0.09  # a priori lag "command -> shaft angle", s (identify.py step)
TAIMM_IMM = True  # CV + Singer; False -- CV only (a regular Kalman filter)
TAIMM_Q_CV = 50.0  # intensity of the CV model acceleration noise, °²/s³
TAIMM_SIGMA_M = 500.0  # RMS of the maneuver acceleration (Singer model), °/s² (was 150 -- see TAIMM_SIGMA_TAU_S)
TAIMM_TAU_M = 0.4  # maneuver time constant, s
TAIMM_RATE_CV_TO_M = 0.5  # intensity of the transition CV -> maneuver, 1/s
TAIMM_RATE_M_TO_CV = 1.0  # maneuver -> CV, 1/s
TAIMM_R = 0.04  # variance of the measured target angle (smoothed θ + detection), °²
TAIMM_THETA_NOISE_DEG = 0.3  # RMS of a single potentiometer measurement (for align=none), °
# RMS of the time-alignment error of the measurement, s: R += (σ_τ·θ̇)². Was 0.05 (before 02.12.2026): on a fast
# turn of the camera (90 °/s) this gives a measurement RMS of 4.5° -- the filter trusted the measurements least exactly then, the ω estimate
# was overturned for 4–5 frames, and on real servos the target was lost at 80–90 °/s (series test_20261202-160258,
# C1: 36–100 % of the time without a target). The online τ_cam estimate there converged to ±1 ms, so 15 ms is with a margin.
# Together with SIGMA_M 150 -> 500 (Singer catches up with the turn faster) -- docs/LATENCY_COMPENSATION.md, section 9.
TAIMM_SIGMA_TAU_S = 0.015
TAIMM_SIGMA_TAU0_S = 0.15  # the same until the online camera delay estimate has converged (cautious start)
TAIMM_COAST_S = 0.5  # blind tracking after loss of detection, s
TAIMM_COAST_CLAMP = True  # blind -- not farther than the lead limit from the last measurement and without feedforward along it
# How many weighted frames with a detection the online τ_cam estimate needs before its first update (was 60).
# While τ̂_cam is wrong, the camera oscillates, frames with large acceleration get a small weight, and with a threshold of 60
# the estimate on real servos with a 150 ms delay did not move in 2 of 6 runs over 30 s (a closed loop;
# runs/taimm_hw_20261202, docs/LATENCY_COMPENSATION.md, section 5.8). The minimum of J(d) is clear in this case.
TAIMM_CAM_MIN_FRAMES = 20
# Dynamic camera delay (series "Dynamic delay", runs/test_20261203-181145, 03.12.2026): on
# drift τ̂_cam lagged the true value by ~3 s (|L − τ̂| ≈ 30 ms), the camera motion through the alignment error
# leaked into φ (up to 20°), measurements flew out of the gate -> ~20 track restarts per run, and the velocity
# of the new track from two spoiled measurements made the camera oscillate (docs/LATENCY_COMPENSATION.md, section 5.10).
# Interval alignment: R += (½ of the θ range over [t_cap − τ̂ − δ, t_cap − τ̂ + δ])², δ = √(σ_τ² + spread²),
# spread -- RMS of the lag of τ̂ behind the minimum of J (CameraDelayEstimator.spread). For uniform motion this is
# the same as (σ_τ·θ̇)², but the servo jerks (steps ~5° per 20 ms) and the uncertainty of τ̂ are also accounted for.
TAIMM_ALIGN_INTERVAL = True  # False -- as before 03.12.2026: R += (σ_τ·θ̇)², θ̇ -- the average speed over ±10 ms
TAIMM_CAM_MEMORY_S = 3.0  # memory of the criterion of the online τ_cam estimate, s (before 03.12.2026 -- 8: τ̂ lagged the drift by ~3 s)
TAIMM_SPREAD_GAIN = 0.05  # update rate of the spread of τ̂ (EWMA of the squared lag), per frame
# The velocity of a new track from two outliers is taken only along the axis where both measurements are aligned reliably
# (RMS of the alignment error ≤ this threshold, °); otherwise 0 -- as before 02.12.2026.
TAIMM_REINIT_MAX_SD = 2.0
TAIMM_GATE_DEG = 8.0  # the residual above which it is a new target (track restart), °
TAIMM_LEAD_FOV = 0.3  # prediction lead ≤ 0.3·(HFOV/2) for pan and 0.3·(VFOV/2) for tilt (the target stays in the frame during a turn)
TAIMM_MAX_OMEGA = 200.0  # limit on the estimate of the angular velocity of the target, °/s

# ---- Box predictor: a person partially in the frame / close-up ----
# (tracker/prediction/box.py, docs/BOX_PREDICTOR.md)
# The person's bounding box is often clipped by the frame edge: then its center is the middle of the VISIBLE part,
# and it moves together with the camera (the camera "runs around"). The predictor estimates the box edges separately in
# absolute angles and does not use the clipped edges; the camera stands still while the aiming point
# is within the part of the box (hold with hysteresis).
BOX_CLIP_MARGIN = 0.02  # a box edge closer than this fraction of the width/height to the frame edge -- clipped
# Aiming point vertically for label="person": the fraction of the height from the top. 0.5 -- the body center
# (before 29.11.2026 it was 0.3 -- the chest). Up close the bottom of the box is clipped, the full size of the person is unknown,
# and the point "0.3 from the top" drifted toward the head: the camera tilted up (in simulation +9…12° in tilt),
# the body left the frame, detections disappeared. The head is now tracked by the face detector (yunet_face).
BOX_AIM_FRAC_PERSON = 0.5
BOX_AIM_FRAC = 0.5  # the same for other objects (the center of the box)
# The offset of the aiming point from the center of the target is not larger than this fraction of the half vertical field of view:
# a close-up person -- the camera does not tilt up to the head so that the body leaves the frame.
BOX_AIM_MAX_FOV = 0.3
BOX_Q = 600.0  # intensity of the center acceleration noise, °²/s³ (CV model)
BOX_SIZE_Q = 0.6  # relative rate of change of the size: σ(s) over 1 s = BOX_SIZE_Q·s (approach/recede)
BOX_R0_DEG = 0.4  # RMS of the box edge position, °: R0 + BOX_R_REL·size
BOX_R_REL = 0.04  # fraction of the box size -- the "breathing" of the neural network box (arms, legs, tilt)
BOX_V0 = 30.0  # RMS of the unknown initial angular velocity, °/s
BOX_GATE_SIGMA = 4.0  # an edge residual larger than this many σ -- the edge is rejected (an arm, a neighboring object)
BOX_REINIT_S = 0.4  # this many seconds in a row with all edges rejected -- this is already another position, the track restarts
BOX_COAST_S = 1.0  # without detection hold the estimate for this many seconds (the camera stays in place), then None
BOX_VEL_TAU_S = 0.25  # without information about motion (no detection / both edges clipped) the velocity decays
BOX_SIZE_MEMORY_S = 5.0  # the size of the previous track -- the prior for a new one, if the box is clipped
BOX_MAX_OMEGA = 120.0  # limit on the estimate of the angular velocity, °/s
BOX_LEAD_FRAC = 0.3  # prediction lead (ω·horizon) not larger than this fraction of the half-size of the target
BOX_LEAD_SIGMA = 2.0  # the velocity in the prediction only if |ω| is greater than this many of its RMS
# Hold: the axis stands still while |aiming point − set position| ≤ e_out, and moves on beyond.
# e_out = clamp(BOX_HOLD_FRAC·half-size, BOX_HOLD_MIN_DEG, BOX_HOLD_MAX_FOV·half field of view);
# the motion continues until the error becomes smaller than BOX_SETTLE_FRAC·e_out (hysteresis).
# The upper limit -- 0.2 of the half field of view: a close-up person moves angularly fast, and with a
# larger zone the person leaves the frame before the camera moves (verified in simulation).
BOX_HOLD = True
BOX_HOLD_FRAC = 0.35
BOX_HOLD_MIN_DEG = 1.5
BOX_HOLD_MAX_FOV = 0.2
BOX_SETTLE_FRAC = 0.3
# The hold is released immediately if the target really moves: |ω| is greater than this (°/s) and by
# BOX_LEAD_SIGMA of its RMS. The hold is against the jitter of the box of a standing person.
BOX_RELEASE_OMEGA = 15.0
# Uncertainty of the capture moment, s: while the camera turns at speed θ̇, the error of binding the frame
# to the camera angle (the camera delay is known imprecisely, in the dark the exposure
# is longer) gives an angle error of the target σ_τ·θ̇. It is added to the noise of the box edge -- the filter
# trusts the measurements taken during a fast turn less (like TAIMM_SIGMA_TAU_S in TA-IMM-FF).
BOX_SIGMA_TAU_S = 0.06

# ---- Abrupt lighting change (tracker/lighting.py) and weak detections ----
# The frame brightness (gray, 0–255) departs from the slow average (constant LIGHT_SLOW_TAU_S)
# by more than max(LIGHT_ABS, LIGHT_REL·average) -- a "light change": the camera adjusts its
# exposure, detections are unreliable. During LIGHT_HOLD_S after it the box predictor holds
# the target without detections longer (BOX_COAST_S -> LIGHT_HOLD_S), and the memory selector does not check
# the appearance (the color histogram changes together with the light) and does not update it.
LIGHT_SLOW_TAU_S = 1.5
LIGHT_ABS = 25.0
LIGHT_REL = 0.3
LIGHT_EVENT_GAP_S = 0.3  # the light_change event -- at the start of the change, not more often (flickering near the threshold)
LIGHT_HOLD_S = 3.0
# Neural network detectors (tracker/detection/_nn.py):
# DET_NORMALIZE: "auto" -- if the frame is darker than DET_LUMA_DARK or brighter than DET_LUMA_BRIGHT,
# gamma correction to DET_LUMA_TARGET only for the network input (the frame for overlays and memory is not changed);
# "clahe" -- also contrast equalization with CLAHE; "off" -- no changes.
DET_NORMALIZE = "auto"
DET_LUMA_DARK = 70.0
DET_LUMA_BRIGHT = 185.0
DET_LUMA_TARGET = 115.0
# Weak detections (as in ByteTrack): boxes with conf_low ≤ conf < conf (the detector threshold)
# are returned with Detection.weak = True. The selector takes such a box only if there is no strong one at the
# target's place and it overlaps the last target (IoU ≥ DET_WEAK_IOU or the center is nearby), no longer than
# DET_WEAK_KEEP_S since the last strong one -- that is, only as a continuation of an already found person.
# In live runs the person's confidence is often 0.43–0.5 with a threshold of 0.4: a small drop
# (light, blur) -- and the detection disappeared for seconds.
DET_CONF_LOW = 0.2
DET_WEAK_IOU = 0.3
DET_WEAK_KEEP_S = 1.0
# Blind tracking in the pred_* modes is limited in time too (PRED_MAX_MISSED frames -- at 30 fps
# this is 0.33 s, and at 7 fps YOLOX on the CPU -- 1.4 s, and the camera drove out by 60–75°
# on a false velocity). At 30 fps the behavior is the same.
PRED_MAX_COAST_S = 0.35

# ---- Search for a lost target with a "radar" (tracker/control/search.py) ----
# If the target has not been visible for longer than SEARCH_DELAY_S (the predictor returned None -- blind tracking
# ended), the camera scans the front hemisphere in a zigzag: pan from edge to edge along a tilt band,
# then the neighboring band. The search only starts after a loss: until the target is seen even once, the camera stands still.
# The first appearance of the target in the frame -- normal tracking. --no-search / GUI "Search for the target after loss".
SEARCH_ENABLED = True
SEARCH_DELAY_S = 1.0  # how long to stand after the loss before searching (short disappearances in C5 -- 0.1–0.35 s)
SEARCH_SPEED_DEG_S = 40.0  # scanning speed: a 60° field of view -- 1.5 s, ~45 frames in the frame
SEARCH_PAN_MIN = 5.0  # pan limits of the search (front hemisphere: pan 90° -- straight ahead)
SEARCH_PAN_MAX = 175.0
SEARCH_TILT_MAX = 180.0  # horizon (TILT_LEVEL_DEG)
SEARCH_TILT_MIN = 110.0  # 70° above the horizon -- as the limit of the front hemisphere in complex_front
SEARCH_EDGE_FRAC = 0.4  # a band near the horizon: the frame center is 0.4·VFOV above the horizon
SEARCH_ROW_OVERLAP = 0.8  # the step between bands, a fraction of VFOV (< 1 -- the frames of neighboring bands overlap)

# ---- Run validity: servo stall, frame losses, repeat in the test series ----
# Axis stall (tracker/control/stall.py): |command − measured angle| > STALL_GAP_DEG continuously
# for longer than STALL_WINDOW_S, while the shaft barely moved (p10–p90 range of the measured angle ≤ STALL_MOTION_DEG).
# On 02.12.2026 the tilt stalled at ~160° for 85 s (runs 118–120 of the series test_20261202-160258) and spoiled
# three TA-IMM-FF runs; with these thresholds in that series it triggers only on them.
STALL_GAP_DEG = 8.0
STALL_WINDOW_S = 0.5
STALL_MOTION_DEG = 2.0
# A run is invalid (analysis/validity.py) if the servo stalled, frames were lost more than
# FRAME_LOSS_MAX (a fraction: losses due to the loaded PC -- 14 % in run 180 of that series),
# the Arduino reset, or the feedback was recognized as false.
FRAME_LOSS_MAX = 0.10
# The longest gap in the frame stream, s (03.12.2026): the PC stopped delivering frames for 120–264 ms, and the loop "went blind",
# (11 of 147 runs of the series runs/test_20261203-181145, -201732 and C1; the C1 failure No. 2 -- exactly with a 173 ms gap), although
# the frame loss per run was only 0.5–3 % < FRAME_LOSS_MAX. 0.12 s -- three frames in a row at 30 fps.
# Applies only to runs whose config.json snapshot contains this threshold (old series are not recomputed retroactively).
FRAME_GAP_MAX_S = 0.12
# Test series (GUI "🧪 Test…" and tools/run_series.py): a servo stall stops the run immediately
# (SERIES_STOP_ON_STALL); an invalid run is repeated up to SERIES_MAX_RETRIES times; before the
# repeat the servos are parked home and wait up to SERIES_RETRY_PAUSE_S until they arrive.
# Invalid attempts remain on disk with the suffix __invalid<k> and are not included in the summary.
SERIES_STOP_ON_STALL = True
SERIES_MAX_RETRIES = 2
SERIES_RETRY_PAUSE_S = 15.0
