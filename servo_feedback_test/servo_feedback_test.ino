/*
  Reading the servo angle via the internal potentiometer (MG995), two axes
  ------------------------------------------------------------------
  Diagnostic sketch: checking the wiper soldering, finding the bracket limits,
  calibration and measuring the servo response (start-of-motion delay, settling
  time). Does not work with Python.

  Wiring (Arduino Uno/Nano):
    Servo brown   -> GND (common with Arduino)
    Servo red     -> 5V (separate source for MG995!)
    pan  (lower):  signal -> D10, wiper -> A0
    tilt (upper): signal -> D9,  wiper -> A1
    each wiper wire: 1 kOhm in series + 100 nF to GND

  Calibration is stored in EEPROM in the same format as in
  pan_tilt_control.ino, so you can calibrate in either of the two sketches.
  Angle limits and HOME must match pan_tilt_control.ino.

  Servos never move in a jump (except test t): at startup the sketch
  starts from the measured angle, and all movements are slow, ~50 deg/s.

  Serial Monitor: 115200, "Newline"

  Commands:
    h        - help
    a        - switch the active axis (pan / tilt)
    c        - calibrate both axes within their limits (saved to EEPROM)
    l        - live display of the angle, direction and rotation speed of the active axis
    m        - manual mode: the active servo is released, turn the shaft by hand and watch the angle.
               This is how bracket stops are found. Without calibration it shows the raw ADC.
    p        - Serial Plotter mode (graph of both axes)
    x        - stop l / m / p
    s        - sweep test of the active axis: command vs measured angle
    t        - step-response test of the active axis (jump from the lower limit)
    <number> - smoothly move the active servo to an angle (within the axis limits)
*/

#include <EEPROM.h>
#include <Servo.h>

// ======== Settings ========
// Angle limits and home position -- the same as in pan_tilt_control.ino.
const int PAN_MIN  = 0;
const int PAN_MAX  = 180;
const int TILT_MIN = 15;   // lower limit: the camera does not go below this (margin from the wall)
const int TILT_MAX = 180;
const int HOME_PAN  = 90;
const int HOME_TILT = 180; // camera straight ahead at the horizon (TILT_MAX; 90 -- zenith)

const int MOVE_DELAY_MS = 20;       // smooth movement: 1° per 20 ms ~ 50 °/s
const int START_TOLERANCE_DEG = 90; // see startAngle()

const float FILTER_ALPHA   = 0.25;  // smoothing (0..1, lower = smoother)
const float CHANGE_THRESH  = 0.5;   // print in mode l only if the value changed by more than this much
const unsigned long LIVE_PERIOD_MS = 20;

// ======== Axes ========
const int AXIS_PAN  = 0;
const int AXIS_TILT = 1;

struct Axis {
  const char *name;
  uint8_t servoPin;
  uint8_t fbPin;
  int minAngle;
  int maxAngle;
  int homeAngle;
  bool attached;
  int command;  // angle the servo is currently set to
};

Axis axes[2] = {
  {"pan",  10, A0, PAN_MIN,  PAN_MAX,  HOME_PAN,  false, HOME_PAN},
  {"tilt",  9, A1, TILT_MIN, TILT_MAX, HOME_TILT, false, HOME_TILT},
};
Servo servos[2];  // separate from Axis: the Servo constructor takes a library channel
int active = AXIS_PAN;

// ======== Calibration ========
const int N_CAL = 7;

struct CalData {
  uint32_t magic;
  float angle[2][N_CAL];  // [axis][point] -- angle, deg
  float raw[2][N_CAL];    // [axis][point] -- ADC reading at this angle
};
// 0x...04: after angle and raw in EEPROM there may be data from an old sketch version -- they are ignored.
const uint32_t CAL_MAGIC = 0x50544604;
CalData cal;
bool calibrated = false;

// ======== State ========
enum Mode { MODE_IDLE, MODE_LIVE, MODE_MANUAL, MODE_PLOT };
Mode mode = MODE_IDLE;

float filtValue = NAN;
float lastPrinted = NAN;
float prevValueForSpeed = NAN;
unsigned long prevSpeedTime = 0;
float speedPerS = 0;
float plotFilt[2] = {NAN, NAN};

// Step-response test
const int STEP_SAMPLES   = 200;
const int STEP_PERIOD_US = 4000;
uint16_t stepT[STEP_SAMPLES];
uint16_t stepRaw[STEP_SAMPLES];

// ======== Reading ========

float readRaw(int axis, int n = 16) {
  uint8_t pin = axes[axis].fbPin;
  analogRead(pin);  // the first read after switching the ADC channel is inaccurate
  long sum = 0;
  for (int i = 0; i < n; i++) sum += analogRead(pin);
  return (float)sum / n;
}

// Piecewise-linear interpolation; outside the calibration range -- extrapolation
// with the end segment (the potentiometer is linear, so the error is small).
float rawToAngle(int axis, float raw) {
  if (!calibrated) return NAN;
  const float *r = cal.raw[axis];
  const float *a = cal.angle[axis];
  bool increasing = r[N_CAL - 1] > r[0];
  for (int i = 0; i < N_CAL - 1; i++) {
    float r0 = r[i], r1 = r[i + 1];
    bool inSegment = increasing ? (raw <= r1) : (raw >= r1);
    if (inSegment || i == N_CAL - 2) {
      return a[i] + (raw - r0) * (a[i + 1] - a[i]) / (r1 - r0);
    }
  }
  return NAN;
}

// Angle to start from: measured, clamped to the axis limits (if the shaft is outside
// the limits -- a jump only to the nearest limit). If there is no calibration or the
// reading is clearly wrong (further from the limits than START_TOLERANCE_DEG) -- HOME.
int startAngle(int axis) {
  const Axis &ax = axes[axis];
  float a = rawToAngle(axis, readRaw(axis, 64));
  if (isnan(a) || a < ax.minAngle - START_TOLERANCE_DEG || a > ax.maxAngle + START_TOLERANCE_DEG) {
    return ax.homeAngle;
  }
  return constrain((int)(a + 0.5), ax.minAngle, ax.maxAngle);
}

// ======== Servo ========

// Enables the pulse right away at angle startAngle(): no jerk, even if the
// shaft was turned by hand before.
void attachServo(int axis) {
  Axis &ax = axes[axis];
  if (ax.attached) return;
  ax.command = startAngle(axis);
  servos[axis].write(ax.command);  // write() BEFORE attach() -- the first pulse is already correct
  servos[axis].attach(ax.servoPin, 500, 2500);
  servos[axis].write(ax.command);
  ax.attached = true;
}

void detachServo(int axis) {
  Axis &ax = axes[axis];
  if (ax.attached) {
    servos[axis].detach();
    ax.attached = false;
  }
}

// Smooth blocking movement within the axis limits.
void moveSmooth(int axis, int angle) {
  attachServo(axis);
  Axis &ax = axes[axis];
  angle = constrain(angle, ax.minAngle, ax.maxAngle);
  while (ax.command != angle) {
    ax.command += (angle > ax.command) ? 1 : -1;
    servos[axis].write(ax.command);
    delay(MOVE_DELAY_MS);
  }
}

// Jump -- only for the step-response test.
void jumpTo(int axis, int angle) {
  attachServo(axis);
  Axis &ax = axes[axis];
  ax.command = constrain(angle, ax.minAngle, ax.maxAngle);
  servos[axis].write(ax.command);
}

// ======== Live display ========

// Angle of the active axis, and without calibration -- the raw ADC reading.
float readValue(int axis, int n) {
  float raw = readRaw(axis, n);
  return calibrated ? rawToAngle(axis, raw) : raw;
}

// Smoothed value of the active axis + speed update
float updateValue() {
  float v = readValue(active, 8);
  if (isnan(filtValue)) filtValue = v;
  else filtValue += FILTER_ALPHA * (v - filtValue);

  unsigned long now = millis();
  if (isnan(prevValueForSpeed)) {
    prevValueForSpeed = filtValue;
    prevSpeedTime = now;
  } else if (now - prevSpeedTime >= 100) {
    float dt = (now - prevSpeedTime) / 1000.0;
    float s = (filtValue - prevValueForSpeed) / dt;
    speedPerS += 0.5 * (s - speedPerS);
    prevValueForSpeed = filtValue;
    prevSpeedTime = now;
  }
  return filtValue;
}

void resetTracking() {
  filtValue = NAN;
  lastPrinted = NAN;
  prevValueForSpeed = NAN;
  speedPerS = 0;
  plotFilt[0] = plotFilt[1] = NAN;
}

// ======== EEPROM ========

void saveCal() {
  cal.magic = CAL_MAGIC;
  EEPROM.put(0, cal);
}

bool loadCal() {
  EEPROM.get(0, cal);
  if (cal.magic != CAL_MAGIC) return false;
  for (int axis = 0; axis < 2; axis++) {
    if (fabs(cal.raw[axis][N_CAL - 1] - cal.raw[axis][0]) < 50) return false;
  }
  return true;
}

// ======== Output ========

// Scale like [=====|-----] 0..180
void printBar(float angle) {
  const int W = 36;
  int pos = constrain((int)(angle / 180.0 * W + 0.5), 0, W);
  Serial.print('[');
  for (int i = 0; i <= W; i++) Serial.print(i == pos ? '|' : (i < pos ? '=' : ' '));
  Serial.print(']');
}

void printLiveLine(float value) {
  Serial.print(axes[active].name);
  if (calibrated) {
    Serial.print(F(" кут: "));
    if (value < 100) Serial.print(' ');
    if (value < 10)  Serial.print(' ');
    Serial.print(value, 1);
    Serial.print(F("°  "));
    printBar(value);
    if (value < axes[active].minAngle || value > axes[active].maxAngle) Serial.print(F(" поза межами"));
  } else {
    Serial.print(F(" ADC: "));
    Serial.print(value, 1);
  }

  // Without calibration the speed is in ADC counts/s, the direction by sign.
  Serial.print(F("  "));
  if (speedPerS > 5)       Serial.print(F("→ за год. стр."));
  else if (speedPerS < -5) Serial.print(F("← проти год. стр."));
  else                     Serial.print(F("· стоїть"));

  Serial.print(F("  "));
  Serial.print(fabs(speedPerS), 0);
  Serial.println(calibrated ? F(" °/с") : F(" ADC/с"));
}

void printActive() {
  const Axis &ax = axes[active];
  Serial.print(F("Активна вісь: "));
  Serial.print(ax.name);
  Serial.print(F(" (D"));
  Serial.print(ax.servoPin);
  Serial.print(F(", A"));
  Serial.print(ax.fbPin - A0);
  Serial.print(F("), межі "));
  Serial.print(ax.minAngle);
  Serial.print(F("..."));
  Serial.print(ax.maxAngle);
  Serial.println(F("°"));
}

// ======== Calibration and tests ========

// Calibrates one axis: N_CAL points evenly within the axis limits.
// The other axis stays still -- if its reading changes instead of this one, the A0/A1 wires are swapped.
bool calibrateAxis(int axis) {
  const Axis &ax = axes[axis];
  int other = 1 - axis;
  float otherStart = readRaw(other, 32);

  Serial.print(ax.name);
  Serial.print(F(": "));
  Serial.print(ax.minAngle);
  Serial.print(F("..."));
  Serial.print(ax.maxAngle);
  Serial.println(F("°"));
  for (int i = 0; i < N_CAL; i++) {
    int a = ax.minAngle + (long)(ax.maxAngle - ax.minAngle) * i / (N_CAL - 1);
    moveSmooth(axis, a);
    delay(600);
    cal.angle[axis][i] = a;
    cal.raw[axis][i] = readRaw(axis, 64);
    Serial.print(F("  "));
    Serial.print(a);
    Serial.print(F("°  -> ADC "));
    Serial.println(cal.raw[axis][i], 1);
  }
  float otherDrift = fabs(readRaw(other, 32) - otherStart);
  moveSmooth(axis, ax.homeAngle);

  const float *r = cal.raw[axis];
  float span = fabs(r[N_CAL - 1] - r[0]);
  Serial.print(ax.name);
  Serial.print(F(": діапазон АЦП "));
  Serial.println(span, 1);
  if (span < 50) {
    if (otherDrift > 50) Serial.println(F("!! Змінюється показ ІНШОЇ осі - проводи повзунків A0/A1 переплутані."));
    else Serial.println(F("!! Діапазон АЦП замалий. Перевір пайку повзунка і спільну землю."));
    return false;
  }

  // Each segment must go in one direction and not be much shorter than the average.
  bool inc = r[N_CAL - 1] > r[0];
  float minStep = 0.3 * span / (N_CAL - 1);
  for (int i = 1; i < N_CAL; i++) {
    float step = inc ? (r[i] - r[i - 1]) : (r[i - 1] - r[i]);
    if (step < minStep) {
      Serial.print(F("!! Між "));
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
  mode = MODE_IDLE;
  attachServo(AXIS_PAN);
  attachServo(AXIS_TILT);
  Serial.println(F("\n== Калібрування =="));
  bool ok = calibrateAxis(AXIS_PAN) && calibrateAxis(AXIS_TILT);
  calibrated = ok;
  resetTracking();
  if (ok) {
    saveCal();
    Serial.println(F("Калібрування збережено в EEPROM."));
  } else {
    Serial.println(F("Калібрування не вдалося, EEPROM не змінено."));
  }
}

void sweepTest() {
  mode = MODE_IDLE;
  const Axis &ax = axes[active];
  Serial.print(F("\n== Розгортка: "));
  Serial.print(ax.name);
  Serial.println(F(" ==\nкоманда\tвиміряно\tпохибка"));
  float maxErr = 0;
  moveSmooth(active, ax.minAngle);
  delay(600);
  for (int a = ax.minAngle; a <= ax.maxAngle; a += 10) {
    moveSmooth(active, a);
    delay(600);
    float meas = rawToAngle(active, readRaw(active, 32));
    float err = meas - a;
    if (fabs(err) > maxErr) maxErr = fabs(err);
    Serial.print(a);       Serial.print('\t');
    Serial.print(meas, 1); Serial.print('\t');
    Serial.println(err, 1);
  }
  moveSmooth(active, ax.homeAngle);
  Serial.print(F("Макс. похибка: "));
  Serial.print(maxErr, 1);
  Serial.println(F("°"));
}

void stepTest() {
  mode = MODE_IDLE;
  const Axis &ax = axes[active];
  int from = ax.minAngle;
  int to = ax.minAngle + min(90, ax.maxAngle - ax.minAngle);
  Serial.print(F("\n== Ступінчаста реакція "));
  Serial.print(ax.name);
  Serial.print(F(": "));
  Serial.print(from);
  Serial.print(F(" -> "));
  Serial.print(to);
  Serial.println(F("° (стрибок!) =="));
  uint8_t pin = ax.fbPin;
  moveSmooth(active, from);
  delay(1000);
  analogRead(pin);  // switch the ADC channel before starting the measurement

  unsigned long t0 = micros();
  jumpTo(active, to);
  for (int i = 0; i < STEP_SAMPLES; i++) {
    unsigned long target = t0 + (unsigned long)i * STEP_PERIOD_US;
    while ((long)(micros() - target) < 0) {}
    stepRaw[i] = analogRead(pin);
    stepT[i]   = (micros() - t0) / 1000;
  }

  float start = rawToAngle(active, stepRaw[0]);
  int tMoveStart = -1, tSettled = -1;
  for (int i = 0; i < STEP_SAMPLES; i++) {
    if (rawToAngle(active, stepRaw[i]) - start > 3.0) { tMoveStart = stepT[i]; break; }
  }
  for (int i = STEP_SAMPLES - 1; i >= 0; i--) {
    if (fabs(rawToAngle(active, stepRaw[i]) - to) > 3.0) {
      tSettled = (i + 1 < STEP_SAMPLES) ? stepT[i + 1] : -1;
      break;
    }
  }

  Serial.println(F("t_мс\tкут"));
  for (int i = 0; i < STEP_SAMPLES; i++) {
    Serial.print(stepT[i]);
    Serial.print('\t');
    Serial.println(rawToAngle(active, stepRaw[i]), 1);
  }
  Serial.print(F("Затримка початку руху: "));
  if (tMoveStart >= 0) { Serial.print(tMoveStart); Serial.println(F(" мс")); }
  else Serial.println(F("рух не виявлено"));
  Serial.print(F("Час встановлення (±3°): "));
  if (tSettled >= 0) { Serial.print(tSettled); Serial.println(F(" мс")); }
  else Serial.println(F("не встановилась за 800 мс"));
  moveSmooth(active, ax.homeAngle);
}

void printHelp() {
  Serial.println(F("\nКоманди:"));
  Serial.println(F("  a - перемкнути вісь     c - калібрування обох осей"));
  Serial.println(F("  l - живий показ кута    m - ручний режим      p - графік (Serial Plotter)"));
  Serial.println(F("  x - стоп                s - розгортка         t - ступінчаста реакція"));
  Serial.println(F("  <число> - плавно перемістити активне серво на кут     h - довідка"));
  printActive();
}

bool needCal() {
  if (!calibrated) {
    Serial.println(F("Спочатку калібрування (c)."));
    return true;
  }
  return false;
}

// ======== Main ========

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println(F("\nServo angle feedback (pan + tilt)"));

  calibrated = loadCal();
  if (calibrated) Serial.println(F("Калібрування завантажено з EEPROM."));
  else            Serial.println(F("Калібрування немає - виконай c (або m, щоб спершу перевірити повзунки)."));

  // Start from the measured angle (without calibration -- from HOME), then smoothly home.
  attachServo(AXIS_PAN);
  attachServo(AXIS_TILT);
  moveSmooth(AXIS_PAN, HOME_PAN);
  moveSmooth(AXIS_TILT, HOME_TILT);
  printHelp();
}

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;
  char c = cmd.charAt(0);

  if (c == 'h') printHelp();
  else if (c == 'a') {
    attachServo(active);  // the axis that was released in manual mode holds its angle again
    active = (active == AXIS_PAN) ? AXIS_TILT : AXIS_PAN;
    resetTracking();
    if (mode == MODE_MANUAL) detachServo(active);
    printActive();
  }
  else if (c == 'c') calibrate();
  else if (c == 's') { if (!needCal()) sweepTest(); }
  else if (c == 't') { if (!needCal()) stepTest(); }
  else if (c == 'l') {
    attachServo(active);
    resetTracking();
    mode = MODE_LIVE;
    Serial.println(F("Живий показ. Задавай кути числами, x - стоп."));
  }
  else if (c == 'm') {
    detachServo(active);
    resetTracking();
    mode = MODE_MANUAL;
    Serial.println(F("Ручний режим: серво відпущене, крути вал рукою. x - стоп."));
  }
  else if (c == 'p') {
    resetTracking();
    mode = MODE_PLOT;
    Serial.println(F("Відкрий Tools -> Serial Plotter. x - стоп."));
  }
  else if (c == 'x') {
    mode = MODE_IDLE;
    attachServo(active);
    Serial.println(F("Стоп."));
  }
  else if (isDigit(c)) {
    const Axis &ax = axes[active];
    int a = cmd.toInt();
    if (a < ax.minAngle || a > ax.maxAngle) {
      Serial.print(F("Поза межами осі, обмежено до "));
      a = constrain(a, ax.minAngle, ax.maxAngle);
      Serial.println(a);
    }
    if (mode == MODE_MANUAL) mode = MODE_LIVE;   // the angle command returns control
    moveSmooth(active, a);
    if (mode == MODE_IDLE) {
      delay(600);
      float raw = readRaw(active, 32);
      Serial.print(ax.name);
      Serial.print(F(" команда: ")); Serial.print(a);
      Serial.print(F("°  ADC: "));  Serial.print(raw, 1);
      if (calibrated) {
        Serial.print(F("  виміряно: "));
        Serial.print(rawToAngle(active, raw), 1);
        Serial.print(F("°"));
      }
      Serial.println();
    }
  }
  else Serial.println(F("Невідома команда. h - довідка"));
}

void loop() {
  if (Serial.available()) handleCommand(Serial.readStringUntil('\n'));

  if (mode == MODE_IDLE) return;

  static unsigned long last = 0;
  if (millis() - last < LIVE_PERIOD_MS) return;
  last = millis();

  if (mode == MODE_PLOT) {
    // format for Serial Plotter: label:value (without calibration -- raw ADC)
    for (int axis = 0; axis < 2; axis++) {
      float v = readValue(axis, 8);
      if (isnan(plotFilt[axis])) plotFilt[axis] = v;
      else plotFilt[axis] += FILTER_ALPHA * (v - plotFilt[axis]);
      if (axis > 0) Serial.print(',');
      Serial.print(axes[axis].name);
      Serial.print(':');
      Serial.print(plotFilt[axis], 1);
      if (calibrated && axes[axis].attached) {
        Serial.print(',');
        Serial.print(axes[axis].name);
        Serial.print(F("_cmd:"));
        Serial.print(axes[axis].command);
      }
    }
    Serial.println();
    return;
  }

  float value = updateValue();

  // l / m: print only when the value has noticeably changed
  if (isnan(lastPrinted) || fabs(value - lastPrinted) >= CHANGE_THRESH) {
    printLiveLine(value);
    lastPrinted = value;
  }
}
