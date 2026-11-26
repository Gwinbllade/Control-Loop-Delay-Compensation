/*
  Зчитування кута серво через внутрішній потенціометр (MG995), дві осі
  ------------------------------------------------------------------
  Діагностичний скетч: перевірка пайки повзунків, пошук меж кронштейна,
  калібрування і вимірювання реакції серво (затримка початку руху, час
  встановлення). З Python не працює.

  Підключення (Arduino Uno/Nano):
    Серво коричневий   -> GND (спільна з Arduino)
    Серво червоний     -> 5V (окреме джерело для MG995!)
    pan  (нижній):  сигнал -> D10, повзунок -> A0
    tilt (верхній): сигнал -> D9,  повзунок -> A1
    кожен провід повзунка: 1 кОм послідовно + 100 нФ на GND

  Калібрування зберігається в EEPROM у тому самому форматі, що і в
  pan_tilt_control.ino, тому калібрувати можна в будь-якому з двох скетчів.
  Межі кутів і HOME мають збігатися з pan_tilt_control.ino.

  Серво ніколи не рухаються стрибком (крім тесту t): на старті скетч
  починає з виміряного кута, а всі рухи -- повільні, ~50 °/с.

  Serial Monitor: 115200, "Новий рядок" (Newline)

  Команди:
    h        - довідка
    a        - перемкнути активну вісь (pan / tilt)
    c        - калібрування обох осей у їхніх межах (зберігається в EEPROM)
    l        - живий показ кута, напрямку і швидкості обертання активної осі
    m        - ручний режим: активне серво відпущене, крути вал рукою і дивись кут.
               Так шукають упори кронштейна. Без калібрування показує сирий АЦП.
    p        - режим для Serial Plotter (графік обох осей)
    x        - зупинити l / m / p
    s        - тест розгортки активної осі: команда vs виміряний кут
    t        - тест ступінчастої реакції активної осі (стрибок від нижньої межі)
    <число>  - плавно перемістити активне серво на кут (у межах осі)
*/

#include <EEPROM.h>
#include <Servo.h>

// ======== Налаштування ========
// Межі кутів і домашня позиція -- такі самі, як у pan_tilt_control.ino.
const int PAN_MIN  = 0;
const int PAN_MAX  = 180;
const int TILT_MIN = 15;   // нижня межа: нижче камера не опускається (запас від стіни)
const int TILT_MAX = 180;
const int HOME_PAN  = 90;
const int HOME_TILT = 15;  // найнижче дозволене положення (TILT_MIN), далі лише вгору

const int MOVE_DELAY_MS = 20;       // плавний рух: 1° за 20 мс ~ 50 °/с
const int START_TOLERANCE_DEG = 90; // див. startAngle()

const float FILTER_ALPHA   = 0.25;  // згладжування (0..1, менше = плавніше)
const float CHANGE_THRESH  = 0.5;   // друкувати в режимі l, якщо значення змінилося більше, ніж на стільки
const unsigned long LIVE_PERIOD_MS = 20;

// ======== Осі ========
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
  int command;  // кут, на який серво зараз виставлено
};

Axis axes[2] = {
  {"pan",  10, A0, PAN_MIN,  PAN_MAX,  HOME_PAN,  false, HOME_PAN},
  {"tilt",  9, A1, TILT_MIN, TILT_MAX, HOME_TILT, false, HOME_TILT},
};
Servo servos[2];  // окремо від Axis: конструктор Servo займає канал бібліотеки
int active = AXIS_PAN;

// ======== Калібрування ========
const int N_CAL = 7;

struct CalData {
  uint32_t magic;
  float angle[2][N_CAL];  // [вісь][точка] -- кут, град
  float raw[2][N_CAL];    // [вісь][точка] -- показ АЦП у цьому куті
};
// 0x...04: після angle і raw у EEPROM можуть лежати ще дані старої версії скетча -- вони ігноруються.
const uint32_t CAL_MAGIC = 0x50544604;
CalData cal;
bool calibrated = false;

// ======== Стан ========
enum Mode { MODE_IDLE, MODE_LIVE, MODE_MANUAL, MODE_PLOT };
Mode mode = MODE_IDLE;

float filtValue = NAN;
float lastPrinted = NAN;
float prevValueForSpeed = NAN;
unsigned long prevSpeedTime = 0;
float speedPerS = 0;
float plotFilt[2] = {NAN, NAN};

// Тест ступінчастої реакції
const int STEP_SAMPLES   = 200;
const int STEP_PERIOD_US = 4000;
uint16_t stepT[STEP_SAMPLES];
uint16_t stepRaw[STEP_SAMPLES];

// ======== Зчитування ========

float readRaw(int axis, int n = 16) {
  uint8_t pin = axes[axis].fbPin;
  analogRead(pin);  // перше читання після перемикання каналу АЦП неточне
  long sum = 0;
  for (int i = 0; i < n; i++) sum += analogRead(pin);
  return (float)sum / n;
}

// Кусково-лінійна інтерполяція; за межами калібрування -- екстраполяція
// крайнім відрізком (потенціометр лінійний, тому похибка невелика).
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

// Кут, з якого починати: виміряний, обмежений межами осі (якщо вал за
// межами -- стрибок лише до найближчої межі). Якщо калібрування немає або
// показ явно неправильний (далі від меж ніж START_TOLERANCE_DEG) -- HOME.
int startAngle(int axis) {
  const Axis &ax = axes[axis];
  float a = rawToAngle(axis, readRaw(axis, 64));
  if (isnan(a) || a < ax.minAngle - START_TOLERANCE_DEG || a > ax.maxAngle + START_TOLERANCE_DEG) {
    return ax.homeAngle;
  }
  return constrain((int)(a + 0.5), ax.minAngle, ax.maxAngle);
}

// ======== Серво ========

// Вмикає імпульс одразу з кутом startAngle(): без ривка, навіть якщо
// вал перед цим крутили рукою.
void attachServo(int axis) {
  Axis &ax = axes[axis];
  if (ax.attached) return;
  ax.command = startAngle(axis);
  servos[axis].write(ax.command);  // write() ДО attach() -- перший імпульс уже правильний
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

// Плавний блокуючий рух у межах осі.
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

// Стрибок -- лише для тесту ступінчастої реакції.
void jumpTo(int axis, int angle) {
  attachServo(axis);
  Axis &ax = axes[axis];
  ax.command = constrain(angle, ax.minAngle, ax.maxAngle);
  servos[axis].write(ax.command);
}

// ======== Живий показ ========

// Кут активної осі, а без калібрування -- сирий показ АЦП.
float readValue(int axis, int n) {
  float raw = readRaw(axis, n);
  return calibrated ? rawToAngle(axis, raw) : raw;
}

// Згладжене значення активної осі + оновлення швидкості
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

// ======== Вивід ========

// Шкала типу [=====|-----] 0..180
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

  // Без калібрування швидкість у відліках АЦП/с, напрямок -- за знаком.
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

// ======== Калібрування і тести ========

// Калібрує одну вісь: N_CAL точок рівномірно в межах осі.
// Друга вісь стоїть -- якщо змінюється її показ, а не цієї, проводи A0/A1 переплутані.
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

  // Кожен відрізок має бути в один бік і не набагато коротший за середній.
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
  analogRead(pin);  // перемикаємо канал АЦП до початку вимірювання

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

// ======== Основне ========

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println(F("\nServo angle feedback (pan + tilt)"));

  calibrated = loadCal();
  if (calibrated) Serial.println(F("Калібрування завантажено з EEPROM."));
  else            Serial.println(F("Калібрування немає - виконай c (або m, щоб спершу перевірити повзунки)."));

  // Старт з виміряного кута (без калібрування -- з HOME), далі плавно додому.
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
    attachServo(active);  // вісь, яку відпустили в ручному режимі, знову тримає кут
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
    if (mode == MODE_MANUAL) mode = MODE_LIVE;   // команда кута повертає контроль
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
    // формат для Serial Plotter: мітка:значення (без калібрування -- сирий АЦП)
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

  // l / m: друк лише коли значення помітно змінилося
  if (isnan(lastPrinted) || fabs(value - lastPrinted) >= CHANGE_THRESH) {
    printLiveLine(value);
    lastPrinted = value;
  }
}
