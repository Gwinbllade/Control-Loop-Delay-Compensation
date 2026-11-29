/*
  Pan-Tilt controller for Arduino (Robotale 2 kit)
  ------------------------------------------------
  Приймає по Serial (USB) абсолютні кути pan/tilt у форматі:
      "<pan>,<tilt>\n"      напр. "95,120\n"
  і плавно повертає два сервоприводи MG995 (pan на D10, tilt на D9).

  Зворотний зв'язок: провід повзунка внутрішнього потенціометра кожного серво
  виведено на аналоговий вхід (1 кОм послідовно + 100 нФ на GND):
      pan  (нижній)  -> A0
      tilt (верхній) -> A1
  Після калібрування (команда "K") скетч переводить показ АЦП у градуси
  і на запит "F1" безперервно надсилає виміряні кути.

  Старт без ривка: якщо калібрування є, скетч до attach() читає потенціометри
  і починає рух з того кута, де вал стоїть насправді, а додому їде повільно.
  Без калібрування положення вала невідоме -- серво стрибне в HOME.

  Живлення сервоприводів — ВІД ОКРЕМОГО блока 5.1В/4А (Sunny) через
  вимикач KCD4 і згладжуючі конденсатори 1000мкФ (див. схему).
  Arduino живиться від USB (від ПК).
  ОБОВ'ЯЗКОВО: GND Arduino з'єднаний з GND силового блока (спільна маса),
  інакше сигнал на серво буде "плавати" і керування буде нестабільним.
  Спільна маса потрібна і для потенціометрів: без неї показ АЦП неправильний.
  Вмикайте живлення серво ДО підключення USB: інакше на старті потенціометри
  без живлення покажуть нісенітницю, і серво поїдуть у HOME стрибком.

  Команди:
    "<pan>,<tilt>\n"  — задати цільові кути (швидкий рух, для трекінгу)
    "P<pan>,<tilt>\n" — те саме, але повільно (паркування, домашня позиція)
    "C\n"             — повільно повернути обидва серво в HOME_PAN, HOME_TILT
    "?\n"             — вивести задані і виміряні кути
    "K\n"             — калібрування потенціометрів у межах кожної осі (~10 с)
    "F1\n" / "F0\n"   — увімкнути / вимкнути потік виміряних кутів
    "T<seq>\n"        — запит часу для синхронізації годинників ПК і Arduino
  До команди кутів можна додати мітку: "95,120#17\n" (і "P95,120#17\n") —
  тоді одразу після розбору скетч відповідає "E 17 <micros>" (echo): ПК
  дізнається, коли саме команда дійшла до Arduino (складова затримки τ_tx).

  Рядки, які скетч надсилає на ПК і які розбирає Python:
    "READY CAL=1 PAN=0-180 TILT=15-180 HOME=90,150" — скетч запущено; CAL=1 — калібрування є;
                       далі межі кутів, щоб Python перевірив, що вони збігаються з config.py,
                       і домашня позиція: Python наводить камеру саме сюди (HOME_PAN/HOME_TILT нижче)
    "A <t_us>,<adc_p>,<adc_t>,<cmd_p>,<cmd_t>,<pan>,<tilt>" — раз на FEEDBACK_PERIOD_MS:
                       t_us — micros() у момент вимірювання, adc — усереднений показ АЦП,
                       cmd — кут, на який серво виставлено зараз (servo.write),
                       pan/tilt — виміряні кути, град ("nan" без калібрування)
    "T <seq> <micros>" — відповідь на запит часу
    "E <id> <micros>"  — echo команди з міткою
    "CAL OK" / "CAL FAIL" — результат калібрування
  Решта рядків — повідомлення для людини.
*/

#include <EEPROM.h>
#include <Servo.h>

// ---- Пін-конфігурація ----
const uint8_t PAN_PIN  = 10;
const uint8_t TILT_PIN = 9;
const uint8_t PAN_FB_PIN  = A0;
const uint8_t TILT_FB_PIN = A1;

// ---- Межі кутів у шкалі серво (0..180 -- увесь хід, імпульс 500..2500 мкс) ----
// Серво ніколи не виходить за ці межі, калібрування теж іде лише всередині.
// Pan: HOME_PAN ± 90°. Tilt: від стіни (0° + запас) вгору -- кут росте вгору.
// Яке положення камери відповідає якому куту, задає те, як качалка сидить
// на шліцах вала -- див. README, розділ "Межі кутів і домашня позиція".
// Мають збігатися з PAN/TILT_MIN/MAX у tracker/config.py.
const int PAN_MIN  = 0;
const int PAN_MAX  = 180;
const int TILT_MIN = 15;   // нижня межа: нижче камера не опускається (запас від стіни)
const int TILT_MAX = 180;

// ---- Домашня позиція (при ввімкненні і по команді "C") ----
// Має бути всередині меж. Скетч надсилає її в READY (HOME=...), і Python
// використовує саме її; HOME_PAN / HOME_TILT у tracker/config.py -- лише запасні
// значення для старої прошивки без HOME=.
const int HOME_PAN  = 90;
const int HOME_TILT = 150; // камера прямо вперед на горизонт (TILT_MAX; 90 -- зеніт)

// ---- Плавність руху ----
const int STEP_DELAY_MS = 4;   // трекінг: пауза між мікрокроками, 4мс ~ 250 град/с
const int PARK_DELAY_MS = 20;  // паркування і калібрування: 20мс ~ 50 град/с
const int STEP_SIZE     = 1;   // градусів за один мікрокрок

// ---- Зворотний зв'язок ----
// Як часто надсилати виміряні кути: 10 мс = 100 Гц (вимога логування -- не менше 50 Гц).
// Рядок A ~45 байт, тобто ~40 % пропускної здатності 115200 бод.
// Має бути в кілька разів меншим за FEEDBACK_TIMEOUT_S у tracker/config.py.
const unsigned long FEEDBACK_PERIOD_MS = 10;
const int FEEDBACK_SAMPLES = 8;               // скільки відліків АЦП усереднювати
// Якщо на старті виміряний кут далі від меж, ніж на стільки градусів, --
// показ не довіряємо (напр., живлення серво ще не ввімкнене, АЦП ~0).
const int START_TOLERANCE_DEG = 90;

Servo panServo;
Servo tiltServo;

int currentPan  = HOME_PAN;
int currentTilt = HOME_TILT;
int targetPan   = HOME_PAN;
int targetTilt  = HOME_TILT;
bool slowMove = true;  // true -- рух зі швидкістю паркування

String inputBuffer = "";

// ---- Калібрування: N_CAL точок у межах кожної осі ----
// Формат спільний зі скетчем servo_feedback_test.ino: калібрування,
// зроблене в одному скетчі, працює і в іншому (якщо межі однакові).
const int N_CAL = 7;
const int AXIS_PAN  = 0;
const int AXIS_TILT = 1;

struct CalData {
  uint32_t magic;
  float angle[2][N_CAL];  // [вісь][точка] -- кут, град
  float raw[2][N_CAL];    // [вісь][точка] -- показ АЦП у цьому куті
};
// 0x...04: після angle і raw у EEPROM можуть лежати ще дані старої версії скетча -- вони ігноруються.
const uint32_t CAL_MAGIC = 0x50544604;
CalData cal;
bool calibrated = false;
bool streamFeedback = false;

void setup() {
  Serial.begin(115200);
  calibrated = loadCal();

  // Стартуємо з реального положення вала, щоб не було ривка.
  if (calibrated) {
    currentPan = startAngle(AXIS_PAN);
    currentTilt = startAngle(AXIS_TILT);
  }
  // Явні межі імпульсу (мкс) замість стандартних 544-2400 --
  // дає серво реально доїхати до 0/180 замість застрягання перед упором.
  // write() ДО attach() -- тоді перший же імпульс одразу веде в currentPan/Tilt
  // (інакше бібліотека спершу шле 1500мкс і серво смикається).
  panServo.write(currentPan);
  tiltServo.write(currentTilt);
  panServo.attach(PAN_PIN, 500, 2500);
  tiltServo.attach(TILT_PIN, 500, 2500);
  // Перезаписуємо вже з правильними межами імпульсу 500-2500мкс.
  panServo.write(currentPan);
  tiltServo.write(currentTilt);

  // Додому -- повільно, в loop(). Python дочекається, поки серво доїдуть.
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
  // Домашня позиція: Python бере її звідси (не з config.py) і на старті, і при виході.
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

  // Синхронізація часу: "T<seq>" -> "T <seq> <micros>". micros() беремо
  // одразу, бо ПК рахує зсув як середину між надсиланням і отриманням.
  if (line.charAt(0) == 'T') {
    unsigned long t = micros();
    Serial.print(F("T "));
    Serial.print(line.substring(1));
    Serial.print(' ');
    Serial.println(t);
    return;
  }

  // Мітка команди "#<id>" -- відповідаємо echo з часом прийому.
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
  if (commaIndex == -1) return; // некоректний формат, ігноруємо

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

// ======== Зворотний зв'язок ========

uint8_t fbPin(int axis) {
  return axis == AXIS_PAN ? PAN_FB_PIN : TILT_FB_PIN;
}

int axisMin(int axis) { return axis == AXIS_PAN ? PAN_MIN : TILT_MIN; }
int axisMax(int axis) { return axis == AXIS_PAN ? PAN_MAX : TILT_MAX; }
int homeAngle(int axis) { return axis == AXIS_PAN ? HOME_PAN : HOME_TILT; }

float readRaw(int axis, int n) {
  uint8_t pin = fbPin(axis);
  analogRead(pin);  // перше читання після перемикання каналу АЦП неточне
  long sum = 0;
  for (int i = 0; i < n; i++) sum += analogRead(pin);
  return (float)sum / n;
}

// Кусково-лінійна інтерполяція між точками калібрування.
// За межами калібрування -- екстраполяція крайнім відрізком.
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

// Кут, з якого починати після ввімкнення: виміряний, обмежений межами осі.
// Якщо вал за межами (крутили рукою), серво стрибне лише до найближчої межі.
// Якщо показ явно неправильний -- HOME (як без калібрування).
int startAngle(int axis) {
  float a = rawToAngle(axis, readRaw(axis, 64));
  if (isnan(a) || a < axisMin(axis) - START_TOLERANCE_DEG || a > axisMax(axis) + START_TOLERANCE_DEG) {
    return homeAngle(axis);
  }
  return constrain((int)(a + 0.5), axisMin(axis), axisMax(axis));
}

// Потік вимірювань для Python: час, сирий АЦП, поточна команда серво і
// виміряні кути. Без калібрування кути "nan" (Python їх відкидає для
// регулятора, але АЦП і команду записує в лог).
void sendFeedback() {
  static unsigned long lastSend = 0;
  if (!streamFeedback) return;
  unsigned long now = millis();
  if (now - lastSend < FEEDBACK_PERIOD_MS) return;
  lastSend = now;

  // Час вимірювання -- середина між початком і кінцем читання двох каналів (~2 мс).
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

// ======== Калібрування ========

bool loadCal() {
  EEPROM.get(0, cal);
  if (cal.magic != CAL_MAGIC) return false;
  for (int axis = 0; axis < 2; axis++) {
    if (fabs(cal.raw[axis][N_CAL - 1] - cal.raw[axis][0]) < 50) return false;
  }
  return true;
}

// Блокуючий повільний рух однієї осі (швидкість паркування).
void moveAxisBlocking(int axis, int angle) {
  int &cur = (axis == AXIS_PAN) ? currentPan : currentTilt;
  Servo &servo = (axis == AXIS_PAN) ? panServo : tiltServo;
  while (cur != angle) {
    cur += (angle > cur) ? 1 : -1;
    servo.write(cur);
    delay(PARK_DELAY_MS);
  }
}

// Калібрує одну вісь: N_CAL точок рівномірно від axisMin до axisMax.
// Друга вісь стоїть -- якщо змінюється її показ, а не цієї, проводи A0/A1 переплутані.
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

  // Кожен відрізок має бути в один бік і не набагато коротший за середній.
  // Інакше серво не дійшло до точки (уперлося) або контакт поганий.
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
  // Після невдачі зворотний зв'язок вимкнено до перезавантаження; в EEPROM
  // лишається попереднє калібрування.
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
