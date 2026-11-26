/*
  Pan-Tilt controller for Arduino (Robotale 2 kit)
  ------------------------------------------------
  Приймає по Serial (USB) абсолютні кути pan/tilt у форматі:
      "<pan>,<tilt>\n"      напр. "95,120\n"
  і плавно повертає два сервоприводи MG995 (pan на D10, tilt на D9).

  Живлення сервоприводів — ВІД ОКРЕМОГО блока 5.1В/4А (Sunny) через
  вимикач KCD4 і згладжуючі конденсатори 1000мкФ (див. схему).
  Arduino живиться від USB (від ПК).
  ОБОВ'ЯЗКОВО: GND Arduino з'єднаний з GND силового блока (спільна маса),
  інакше сигнал на серво буде "плавати" і керування буде нестабільним.

  Додаткові команди:
    "C\n"        — повернути обидва серво в домашню позицію (HOME_PAN, HOME_TILT)
    "?\n"        — вивести поточні кути в Serial
*/

#include <Servo.h>

// ---- Пін-конфігурація ----
const uint8_t PAN_PIN  = 10;
const uint8_t TILT_PIN = 9;

// ---- Програмні обмеження кутів (щоб не рвати проводи/кронштейн) ----
const int PAN_MIN  = 0;
const int PAN_MAX  = 180;
const int TILT_MIN = 0;   // механічний хід tilt зазвичай вужчий за pan
const int TILT_MAX = 180;

// ---- Плавність руху ----
const int STEP_DELAY_MS = 4;   // пауза між мікрокроками (менше = швидше), 4мс ~ 250 град/с
const int STEP_SIZE     = 1;   // градусів за один мікрокрок

Servo panServo;
Servo tiltServo;

// ---- Домашня позиція (при ввімкненні і по команді "C") ----
// Має збігатися з HOME_PAN / HOME_TILT у tracker/config.py.
const int HOME_PAN  = 90;
const int HOME_TILT = 90;

int currentPan  = HOME_PAN;
int currentTilt = HOME_TILT;
int targetPan   = HOME_PAN;
int targetTilt  = HOME_TILT;

String inputBuffer = "";

void setup() {
  Serial.begin(115200);
  // Явні межі імпульсу (мкс) замість стандартних 544-2400 --
  // дає серво реально доїхати до 0/180 замість застрягання перед упором.
  // Якщо якийсь бік все ще не дотягує/скрипить -- підбирайте по 25-50мкс.
  // write() ДО attach() -- тоді перший же імпульс одразу веде в домашню
  // позицію (інакше бібліотека спершу шле 1500мкс і серво смикається).
  panServo.write(HOME_PAN);
  tiltServo.write(HOME_TILT);
  panServo.attach(PAN_PIN, 500, 2500);
  tiltServo.attach(TILT_PIN, 500, 2500);
  // Перезаписуємо вже з правильними межами імпульсу 500-2500мкс.
  panServo.write(HOME_PAN);
  tiltServo.write(HOME_TILT);
  delay(1000); // дати серво час доїхати додому з будь-якого положення

  Serial.println(F("Pan-Tilt controller ready. Send: <pan>,<tilt>\\n"));
}

void loop() {
  readSerialCommands();
  stepTowardsTarget();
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
    return;
  }

  if (line == "?") {
    Serial.print(F("PAN="));
    Serial.print(currentPan);
    Serial.print(F(" TILT="));
    Serial.println(currentTilt);
    return;
  }

  int commaIndex = line.indexOf(',');
  if (commaIndex == -1) return; // некоректний формат, ігноруємо

  int panVal  = line.substring(0, commaIndex).toInt();
  int tiltVal = line.substring(commaIndex + 1).toInt();

  targetPan  = constrain(panVal,  PAN_MIN,  PAN_MAX);
  targetTilt = constrain(tiltVal, TILT_MIN, TILT_MAX);
}

void stepTowardsTarget() {
  static unsigned long lastStepTime = 0;
  unsigned long now = millis();
  if (now - lastStepTime < (unsigned long)STEP_DELAY_MS) return;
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
