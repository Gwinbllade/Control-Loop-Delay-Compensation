/*
  Pan-Tilt controller for Arduino (Robotale 2 kit)
  ------------------------------------------------
  Receives absolute pan/tilt angles over Serial (USB) in the format:
      "<pan>,<tilt>\n"      e.g. "95,120\n"
  and smoothly rotates two MG995 servos (pan on D10, tilt on D9).

  Feedback: the wiper wire of each servo's internal potentiometer
  is connected to an analog input (1 kOhm in series + 100 nF to GND):
      pan  (lower)  -> A0
      tilt (upper)  -> A1
  After calibration (command "K") the sketch converts the ADC reading to degrees
  and, on request "F1", continuously sends the measured angles.

  Start without a jerk: if calibration exists, the sketch reads the potentiometers before attach()
  and starts moving from the angle where the shaft actually is, then slowly goes home.
  Without calibration the shaft position is unknown -- the servo will jump to HOME.

  Servo power comes FROM A SEPARATE 5.1V/4A block (Sunny) through
  a KCD4 switch and 1000 uF smoothing capacitors (see the schematic).
  Arduino is powered from USB (from the PC).
  REQUIRED: Arduino GND must be connected to the GND of the power block (common ground),
  otherwise the servo signal will "float" and control will be unstable.
  A common ground is also needed for the potentiometers: without it the ADC reading is wrong.
  Turn on servo power BEFORE connecting USB: otherwise at startup unpowered potentiometers
  will show nonsense, and the servos will jump to HOME.

  Commands:
    "<pan>,<tilt>\n"  — set target angles (fast move, for tracking)
    "P<pan>,<tilt>\n" — same, but slow (parking, home position)
    "C\n"             — slowly return both servos to HOME_PAN, HOME_TILT
    "?\n"             — print the set and measured angles
    "K\n"             — calibrate the potentiometers within the limits of each axis (~10 s)
    "F1\n" / "F0\n"   — enable / disable the stream of measured angles
    "T<seq>\n"        — time request for synchronizing the PC and Arduino clocks
  A label can be added to an angle command: "95,120#17\n" (and "P95,120#17\n") —
  then right after parsing the sketch replies "E 17 <micros>" (echo): the PC
  learns when the command reached the Arduino (latency component tau_tx).

  Lines that the sketch sends to the PC and that Python parses:
    "READY CAL=1 PAN=0-180 TILT=15-180 HOME=90,150" — sketch started; CAL=1 — calibration exists;
                       then the angle limits, so Python can check that they match config.py,
                       and the home position: Python points the camera exactly there (HOME_PAN/HOME_TILT below)
    "A <t_us>,<adc_p>,<adc_t>,<cmd_p>,<cmd_t>,<pan>,<tilt>" — once every FEEDBACK_PERIOD_MS:
                       t_us — micros() at the moment of measurement, adc — averaged ADC reading,
                       cmd — the angle the servo is currently set to (servo.write),
                       pan/tilt — measured angles, deg ("nan" without calibration)
    "T <seq> <micros>" — reply to the time request
    "E <id> <micros>"  — echo of a command with a label
    "CAL OK" / "CAL FAIL" — calibration result
  All other lines are messages for a human.
*/

#include <EEPROM.h>
#include <Servo.h>

// ---- Pin configuration ----
const uint8_t PAN_PIN  = 10;
const uint8_t TILT_PIN = 9;
const uint8_t PAN_FB_PIN  = A0;
const uint8_t TILT_FB_PIN = A1;

// ---- Angle limits on the servo scale (0..180 -- full travel, pulse 500..2500 us) ----
// The servo never goes beyond these limits; calibration also runs only inside them.
// Pan: HOME_PAN ± 90°. Tilt: from the wall (0° + margin) upward -- the angle grows upward.
// Which camera position corresponds to which angle is determined by how the bracket sits
// on the shaft splines -- see README, section "Angle limits and home position".
// Must match PAN/TILT_MIN/MAX in tracker/config.py.
const int PAN_MIN  = 0;
const int PAN_MAX  = 180;
const int TILT_MIN = 15;   // lower limit: the camera does not go below this (margin from the wall)
const int TILT_MAX = 180;

// ---- Home position (at power-on and on command "C") ----
// Must be within the limits. The sketch sends it in READY (HOME=...), and Python
// uses exactly that one; HOME_PAN / HOME_TILT in tracker/config.py are only fallback
// values for old firmware without HOME=.
const int HOME_PAN  = 90;
const int HOME_TILT = 150; // camera straight ahead at the horizon (TILT_MAX; 90 -- zenith)

// ---- Motion smoothness ----
const int STEP_DELAY_MS = 4;   // tracking: pause between microsteps, 4 ms ~ 250 deg/s
const int PARK_DELAY_MS = 20;  // parking and calibration: 20 ms ~ 50 deg/s
const int STEP_SIZE     = 1;   // degrees per one microstep

// ---- Feedback ----
// How often to send the measured angles: 10 ms = 100 Hz (logging requirement -- at least 50 Hz).
// Line A is ~45 bytes, i.e. ~40 % of the 115200 baud throughput.
// Must be several times smaller than FEEDBACK_TIMEOUT_S in tracker/config.py.
const unsigned long FEEDBACK_PERIOD_MS = 10;
const int FEEDBACK_SAMPLES = 8;               // how many ADC samples to average
// If at startup the measured angle is further from the limits than this many degrees --
// the reading is not trusted (e.g., servo power not yet on, ADC ~0).
const int START_TOLERANCE_DEG = 90;

Servo panServo;
Servo tiltServo;

int currentPan  = HOME_PAN;
int currentTilt = HOME_TILT;
int targetPan   = HOME_PAN;
int targetTilt  = HOME_TILT;
bool slowMove = true;  // true -- move at parking speed

String inputBuffer = "";

// ---- Calibration: N_CAL points within the limits of each axis ----
// The format is shared with the servo_feedback_test.ino sketch: calibration
// done in one sketch works in the other too (if the limits match).
const int N_CAL = 7;
const int AXIS_PAN  = 0;
const int AXIS_TILT = 1;

struct CalData {
  uint32_t magic;
  float angle[2][N_CAL];  // [axis][point] -- angle, deg
  float raw[2][N_CAL];    // [axis][point] -- ADC reading at this angle
};
// 0x...04: after angle and raw in EEPROM there may be data from an old sketch version -- they are ignored.
const uint32_t CAL_MAGIC = 0x50544604;
CalData cal;
bool calibrated = false;
bool streamFeedback = false;

void setup() {
  Serial.begin(115200);
  calibrated = loadCal();

  // Start from the real shaft position to avoid a jerk.
  if (calibrated) {
    currentPan = startAngle(AXIS_PAN);
    currentTilt = startAngle(AXIS_TILT);
  }
  // Explicit pulse limits (us) instead of the standard 544-2400 --
  // lets the servo actually reach 0/180 instead of getting stuck before the stop.
  // write() BEFORE attach() -- then the very first pulse already leads to currentPan/Tilt
  // (otherwise the library first sends 1500 us and the servo jerks).
  panServo.write(currentPan);
  tiltServo.write(currentTilt);
  panServo.attach(PAN_PIN, 500, 2500);
  tiltServo.attach(TILT_PIN, 500, 2500);
  // Overwrite with the correct pulse limits 500-2500 us.
  panServo.write(currentPan);
  tiltServo.write(currentTilt);

  // Going home -- slowly, in loop(). Python will wait until the servos arrive.
  targetPan = HOME_PAN;
  targetTilt = HOME_TILT;
  slowMove = true;

  Serial.println(F("Pan-Tilt controller ready. Send: <pan>,<tilt>\\n"));
  if (!calibrated) Serial.println(F("Калібрування потенціометрів немає - надішліть K."));
  Serial.print(F("READY CAL="));
  Serial.print(calibrated ? 1 : 0);
  Serial.print(F(" PAN="));
  Serial.print(PAN_MIN);
  Serial.print('-');
  Serial.print(PAN_MAX);
  Serial.print(F(" TILT="));
  Serial.print(TILT_MIN);
  Serial.print('-');
  Serial.print(TILT_MAX);
  // Home position: Python takes it from here (not from config.py), both at startup and on exit.
  Serial.print(F(" HOME="));
  Serial.print(HOME_PAN);
  Serial.print(',');
  Serial.println(HOME_TILT);
}

void loop() {
  readSerialCommands();
  stepTowardsTarget();
  sendFeedback();
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n') {
      processLine(inputBuffer);
      inputBuffer = "";
    } else if (c != '\r') {
      inputBuffer += c;
    }
  }
}

void processLine(String line) {
  line.trim();
  if (line.length() == 0) return;

  if (line == "C" || line == "c") {
    targetPan = HOME_PAN;
    targetTilt = HOME_TILT;
    slowMove = true;
    return;
  }

  if (line == "?") {
    Serial.print(F("PAN="));
    Serial.print(currentPan);
    Serial.print(F(" TILT="));
    Serial.print(currentTilt);
    if (calibrated) {
      Serial.print(F("  виміряно: PAN="));
      Serial.print(readAngle(AXIS_PAN), 1);
      Serial.print(F(" TILT="));
      Serial.print(readAngle(AXIS_TILT), 1);
    }
    Serial.println();
    return;
  }

  if (line == "K" || line == "k") {
    calibrate();
    return;
  }

  if (line == "F1") { streamFeedback = true;  return; }
  if (line == "F0") { streamFeedback = false; return; }

  // Time sync: "T<seq>" -> "T <seq> <micros>". micros() is taken
  // right away, because the PC computes the offset as the midpoint between sending and receiving.
  if (line.charAt(0) == 'T') {
    unsigned long t = micros();
    Serial.print(F("T "));
    Serial.print(line.substring(1));
    Serial.print(' ');
    Serial.println(t);
    return;
  }

  // Command label "#<id>" -- we reply with an echo carrying the receive time.
  int hashIndex = line.indexOf('#');
  if (hashIndex != -1) {
    unsigned long t = micros();
    Serial.print(F("E "));
    Serial.print(line.substring(hashIndex + 1));
    Serial.print(' ');
    Serial.println(t);
    line = line.substring(0, hashIndex);
  }

  bool slow = false;
  if (line.charAt(0) == 'P' || line.charAt(0) == 'p') {
    slow = true;
    line = line.substring(1);
  }

  int commaIndex = line.indexOf(',');
  if (commaIndex == -1) return; // invalid format, ignore

  int panVal  = line.substring(0, commaIndex).toInt();
  int tiltVal = line.substring(commaIndex + 1).toInt();

  targetPan  = constrain(panVal,  PAN_MIN,  PAN_MAX);
  targetTilt = constrain(tiltVal, TILT_MIN, TILT_MAX);
  slowMove = slow;
}

void stepTowardsTarget() {
  static unsigned long lastStepTime = 0;
  unsigned long now = millis();
  unsigned long stepDelay = slowMove ? PARK_DELAY_MS : STEP_DELAY_MS;
  if (now - lastStepTime < stepDelay) return;
  lastStepTime = now;

  if (currentPan != targetPan) {
    currentPan += (targetPan > currentPan) ? STEP_SIZE : -STEP_SIZE;
    panServo.write(currentPan);
  }

  if (currentTilt != targetTilt) {
    currentTilt += (targetTilt > currentTilt) ? STEP_SIZE : -STEP_SIZE;
    tiltServo.write(currentTilt);
  }
}

// ======== Feedback ========

uint8_t fbPin(int axis) {
  return axis == AXIS_PAN ? PAN_FB_PIN : TILT_FB_PIN;
}

int axisMin(int axis) { return axis == AXIS_PAN ? PAN_MIN : TILT_MIN; }
int axisMax(int axis) { return axis == AXIS_PAN ? PAN_MAX : TILT_MAX; }
int homeAngle(int axis) { return axis == AXIS_PAN ? HOME_PAN : HOME_TILT; }

float readRaw(int axis, int n) {
  uint8_t pin = fbPin(axis);
  analogRead(pin);  // the first read after switching the ADC channel is inaccurate
  long sum = 0;
  for (int i = 0; i < n; i++) sum += analogRead(pin);
  return (float)sum / n;
}

// Piecewise-linear interpolation between calibration points.
// Outside the calibration range -- extrapolation with the end segment.
float rawToAngle(int axis, float raw) {
  const float *r = cal.raw[axis];
  const float *a = cal.angle[axis];
  bool increasing = r[N_CAL - 1] > r[0];
  for (int i = 0; i < N_CAL - 1; i++) {
    bool inSegment = increasing ? (raw <= r[i + 1]) : (raw >= r[i + 1]);
    if (inSegment || i == N_CAL - 2) {
      return a[i] + (raw - r[i]) * (a[i + 1] - a[i]) / (r[i + 1] - r[i]);
    }
  }
  return NAN;
}

float readAngle(int axis) {
  return rawToAngle(axis, readRaw(axis, FEEDBACK_SAMPLES));
}

// Angle to start from after power-on: measured, clamped to the axis limits.
// If the shaft is outside the limits (turned by hand), the servo jumps only to the nearest limit.
// If the reading is clearly wrong -- HOME (as without calibration).
int startAngle(int axis) {
  float a = rawToAngle(axis, readRaw(axis, 64));
  if (isnan(a) || a < axisMin(axis) - START_TOLERANCE_DEG || a > axisMax(axis) + START_TOLERANCE_DEG) {
    return homeAngle(axis);
  }
  return constrain((int)(a + 0.5), axisMin(axis), axisMax(axis));
}

// Measurement stream for Python: time, raw ADC, current servo command and
// measured angles. Without calibration the angles are "nan" (Python discards them for the
// controller, but still logs the ADC and the command).
void sendFeedback() {
  static unsigned long lastSend = 0;
  if (!streamFeedback) return;
  unsigned long now = millis();
  if (now - lastSend < FEEDBACK_PERIOD_MS) return;
  lastSend = now;

  // Measurement time -- midpoint between the start and end of reading two channels (~2 ms).
  unsigned long t0 = micros();
  float rawPan = readRaw(AXIS_PAN, FEEDBACK_SAMPLES);
  float rawTilt = readRaw(AXIS_TILT, FEEDBACK_SAMPLES);
  unsigned long t = t0 + (micros() - t0) / 2;

  Serial.print(F("A "));
  Serial.print(t);
  Serial.print(',');
  Serial.print(rawPan, 1);
  Serial.print(',');
  Serial.print(rawTilt, 1);
  Serial.print(',');
  Serial.print(currentPan);
  Serial.print(',');
  Serial.print(currentTilt);
  Serial.print(',');
  if (calibrated) Serial.print(rawToAngle(AXIS_PAN, rawPan), 1); else Serial.print(F("nan"));
  Serial.print(',');
  if (calibrated) Serial.println(rawToAngle(AXIS_TILT, rawTilt), 1); else Serial.println(F("nan"));
}

// ======== Calibration ========

bool loadCal() {
  EEPROM.get(0, cal);
  if (cal.magic != CAL_MAGIC) return false;
  for (int axis = 0; axis < 2; axis++) {
    if (fabs(cal.raw[axis][N_CAL - 1] - cal.raw[axis][0]) < 50) return false;
  }
  return true;
}

// Blocking slow movement of one axis (parking speed).
void moveAxisBlocking(int axis, int angle) {
  int &cur = (axis == AXIS_PAN) ? currentPan : currentTilt;
  Servo &servo = (axis == AXIS_PAN) ? panServo : tiltServo;
  while (cur != angle) {
    cur += (angle > cur) ? 1 : -1;
    servo.write(cur);
    delay(PARK_DELAY_MS);
  }
}

// Calibrates one axis: N_CAL points evenly from axisMin to axisMax.
// The other axis stays still -- if its reading changes instead of this one, the A0/A1 wires are swapped.
bool calibrateAxis(int axis, const __FlashStringHelper *name) {
  int other = 1 - axis;
  int lo = axisMin(axis), hi = axisMax(axis);
  float otherStart = readRaw(other, 32);

  Serial.print(name);
  Serial.print(F(": "));
  Serial.print(lo);
  Serial.print(F("..."));
  Serial.print(hi);
  Serial.println(F("°"));
  for (int i = 0; i < N_CAL; i++) {
    int a = lo + (long)(hi - lo) * i / (N_CAL - 1);
    moveAxisBlocking(axis, a);
    delay(600);
    cal.angle[axis][i] = a;
    cal.raw[axis][i] = readRaw(axis, 64);
    Serial.print(F("  "));
    Serial.print(a);
    Serial.print(F("°  ADC "));
    Serial.println(cal.raw[axis][i], 1);
  }
  float otherDrift = fabs(readRaw(other, 32) - otherStart);
  moveAxisBlocking(axis, homeAngle(axis));

  const float *r = cal.raw[axis];
  float span = fabs(r[N_CAL - 1] - r[0]);
  Serial.print(name);
  Serial.print(F(": діапазон АЦП "));
  Serial.println(span, 1);

  if (span < 50) {
    Serial.print(F("!! "));
    Serial.print(name);
    if (otherDrift > 50) {
      Serial.println(F(": змінюється показ ІНШОЇ осі - проводи повзунків A0/A1 переплутані."));
    } else {
      Serial.println(F(": діапазон АЦП замалий. Перевірте пайку повзунка і спільну землю."));
    }
    return false;
  }

  // Each segment must go in one direction and not be much shorter than the average.
  // Otherwise the servo did not reach the point (it is stuck) or the contact is poor.
  bool inc = r[N_CAL - 1] > r[0];
  float minStep = 0.3 * span / (N_CAL - 1);
  for (int i = 1; i < N_CAL; i++) {
    float step = inc ? (r[i] - r[i - 1]) : (r[i - 1] - r[i]);
    if (step < minStep) {
      Serial.print(F("!! "));
      Serial.print(name);
      Serial.print(F(": між "));
      Serial.print(cal.angle[axis][i - 1], 0);
      Serial.print(F("° і "));
      Serial.print(cal.angle[axis][i], 0);
      Serial.println(F("° показ майже не змінився - серво уперлося або поганий контакт."));
      return false;
    }
  }
  return true;
}

void calibrate() {
  Serial.println(F("Калібрування потенціометрів..."));
  bool panOk = calibrateAxis(AXIS_PAN, F("pan"));
  bool tiltOk = panOk && calibrateAxis(AXIS_TILT, F("tilt"));
  // After a failure the feedback is disabled until reset; the EEPROM
  // keeps the previous calibration.
  calibrated = panOk && tiltOk;
  if (calibrated) {
    cal.magic = CAL_MAGIC;
    EEPROM.put(0, cal);
  }

  targetPan = HOME_PAN;
  targetTilt = HOME_TILT;
  slowMove = true;
  Serial.println((panOk && tiltOk) ? F("CAL OK") : F("CAL FAIL"));
}
