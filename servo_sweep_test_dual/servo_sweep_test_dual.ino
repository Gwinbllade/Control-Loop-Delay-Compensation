/*
  servo_sweep_test_dual.ino
  ---------------------------
  Обидва серво (Pan і Tilt) самі безперервно крутяться туди-сюди,
  без будь-якого вводу з клавіатури.

  Pan  серво: сигнальний провід (жовтий/оранжевий) -> пін D10
  Tilt серво: сигнальний провід (жовтий/оранжевий) -> пін D9

  ВАЖЛИВО: обидва серво живляться від зовнішнього блока 5.1В/4А (не від
  Arduino), GND Arduino з'єднаний зі спільною шиною GND.
*/

#include <Servo.h>

const uint8_t PAN_PIN  = 10;
const uint8_t TILT_PIN = 9;

// Tilt-кронштейн зазвичай має менший хід, ніж pan -- обмежте, щоб
// не впертись у механічний стопор. Якщо у вашого кронштейну повний
// хід 0-180 -- можна поставити такі самі межі, як у pan.
const int PAN_MIN  = 0;
const int PAN_MAX  = 180;
const int TILT_MIN = 0;
const int TILT_MAX = 180;

Servo panServo;
Servo tiltServo;

void setup() {
  panServo.attach(PAN_PIN);
  tiltServo.attach(TILT_PIN);
}

void loop() {
  // Pan: 0 -> 180, Tilt: рухається синхронно в своєму діапазоні
  for (int i = 0; i <= 100; i++) {
    int panAngle  = map(i, 0, 100, PAN_MIN, PAN_MAX);
    int tiltAngle = map(i, 0, 100, TILT_MIN, TILT_MAX);
    panServo.write(panAngle);
    tiltServo.write(tiltAngle);
    delay(15);
  }

  // Назад: 180 -> 0
  for (int i = 100; i >= 0; i--) {
    int panAngle  = map(i, 0, 100, PAN_MIN, PAN_MAX);
    int tiltAngle = map(i, 0, 100, TILT_MIN, TILT_MAX);
    panServo.write(panAngle);
    tiltServo.write(tiltAngle);
    delay(15);
  }
}
