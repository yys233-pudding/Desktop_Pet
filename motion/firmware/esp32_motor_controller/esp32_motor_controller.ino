#include <Arduino.h>
#include <esp_arduino_version.h>

// ESP32 -> TB6612FNG wiring already used by this project.
constexpr uint8_t PWMA = 25;
constexpr uint8_t AIN1 = 26;
constexpr uint8_t AIN2 = 27;
constexpr uint8_t STBY = 13;
constexpr uint8_t BIN1 = 32;
constexpr uint8_t BIN2 = 33;
constexpr uint8_t PWMB = 14;

// Channel A is the left motor and channel B is the right motor. Flip either
// value if the physical motor mounting makes that side run in reverse.
constexpr bool LEFT_MOTOR_INVERTED = false;
constexpr bool RIGHT_MOTOR_INVERTED = false;

constexpr uint32_t SERIAL_BAUD = 115200;
constexpr uint32_t PWM_FREQUENCY = 20000;
constexpr uint8_t PWM_RESOLUTION_BITS = 8;
constexpr uint8_t PWM_CHANNEL_A = 0;
constexpr uint8_t PWM_CHANNEL_B = 1;
constexpr uint32_t MAX_MOVE_MS = 30000;

char commandBuffer[96];
size_t commandLength = 0;
bool moveActive = false;
uint32_t stopAtMs = 0;

void writePwm(uint8_t pin, uint8_t channel, uint8_t duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(pin, duty);
#else
  ledcWrite(channel, duty);
#endif
}

void setMotor(uint8_t in1, uint8_t in2, uint8_t pwmPin, uint8_t pwmChannel,
              bool forward, uint8_t duty, bool inverted) {
  const bool actualForward = forward ^ inverted;
  digitalWrite(in1, actualForward ? HIGH : LOW);
  digitalWrite(in2, actualForward ? LOW : HIGH);
  writePwm(pwmPin, pwmChannel, duty);
}

void stopMotors(bool emergency = false) {
  writePwm(PWMA, PWM_CHANNEL_A, 0);
  writePwm(PWMB, PWM_CHANNEL_B, 0);
  digitalWrite(AIN1, LOW);
  digitalWrite(AIN2, LOW);
  digitalWrite(BIN1, LOW);
  digitalWrite(BIN2, LOW);
  digitalWrite(STBY, LOW);
  moveActive = false;
  stopAtMs = 0;
  if (emergency) {
    // STBY already low: both TB6612 bridges remain disabled until a new,
    // explicit MOVE command arrives.
  }
}

void beginMove(const char *direction, uint8_t duty, uint32_t durationMs) {
  digitalWrite(STBY, HIGH);

  if (strcmp(direction, "forward") == 0) {
    setMotor(AIN1, AIN2, PWMA, PWM_CHANNEL_A, true, duty, LEFT_MOTOR_INVERTED);
    setMotor(BIN1, BIN2, PWMB, PWM_CHANNEL_B, true, duty, RIGHT_MOTOR_INVERTED);
  } else if (strcmp(direction, "backward") == 0) {
    setMotor(AIN1, AIN2, PWMA, PWM_CHANNEL_A, false, duty, LEFT_MOTOR_INVERTED);
    setMotor(BIN1, BIN2, PWMB, PWM_CHANNEL_B, false, duty, RIGHT_MOTOR_INVERTED);
  } else if (strcmp(direction, "left") == 0) {
    setMotor(AIN1, AIN2, PWMA, PWM_CHANNEL_A, false, duty, LEFT_MOTOR_INVERTED);
    setMotor(BIN1, BIN2, PWMB, PWM_CHANNEL_B, true, duty, RIGHT_MOTOR_INVERTED);
  } else if (strcmp(direction, "right") == 0) {
    setMotor(AIN1, AIN2, PWMA, PWM_CHANNEL_A, true, duty, LEFT_MOTOR_INVERTED);
    setMotor(BIN1, BIN2, PWMB, PWM_CHANNEL_B, false, duty, RIGHT_MOTOR_INVERTED);
  }

  moveActive = duty > 0;
  stopAtMs = millis() + durationMs;
}

void handleCommand(char *line) {
  char direction[12] = {0};
  unsigned int pwm = 0;
  unsigned long durationMs = 0;
  int emergency = 0;

  if (sscanf(line, "MOVE %11s %u %lu", direction, &pwm, &durationMs) == 3) {
    const bool validDirection =
        strcmp(direction, "forward") == 0 || strcmp(direction, "backward") == 0 ||
        strcmp(direction, "left") == 0 || strcmp(direction, "right") == 0;
    if (!validDirection || pwm > 255 || durationMs < 100 || durationMs > MAX_MOVE_MS) {
      Serial.println("ERR invalid_move");
      return;
    }
    beginMove(direction, static_cast<uint8_t>(pwm), static_cast<uint32_t>(durationMs));
    Serial.printf("OK MOVE %s %u %lu\n", direction, pwm, durationMs);
    return;
  }

  if (sscanf(line, "STOP %d", &emergency) == 1) {
    stopMotors(emergency != 0);
    Serial.printf("OK STOP %d\n", emergency != 0 ? 1 : 0);
    return;
  }

  Serial.println("ERR unknown_command");
}

void setup() {
  pinMode(AIN1, OUTPUT);
  pinMode(AIN2, OUTPUT);
  pinMode(BIN1, OUTPUT);
  pinMode(BIN2, OUTPUT);
  pinMode(STBY, OUTPUT);

#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(PWMA, PWM_FREQUENCY, PWM_RESOLUTION_BITS);
  ledcAttach(PWMB, PWM_FREQUENCY, PWM_RESOLUTION_BITS);
#else
  ledcSetup(PWM_CHANNEL_A, PWM_FREQUENCY, PWM_RESOLUTION_BITS);
  ledcSetup(PWM_CHANNEL_B, PWM_FREQUENCY, PWM_RESOLUTION_BITS);
  ledcAttachPin(PWMA, PWM_CHANNEL_A);
  ledcAttachPin(PWMB, PWM_CHANNEL_B);
#endif

  stopMotors(true);
  Serial.begin(SERIAL_BAUD);
  delay(100);
  Serial.println("READY ESP32_MOTOR_V1");
}

void loop() {
  while (Serial.available() > 0) {
    const char value = static_cast<char>(Serial.read());
    if (value == '\r') {
      continue;
    }
    if (value == '\n') {
      commandBuffer[commandLength] = '\0';
      if (commandLength > 0) {
        handleCommand(commandBuffer);
      }
      commandLength = 0;
      continue;
    }
    if (commandLength + 1 >= sizeof(commandBuffer)) {
      commandLength = 0;
      Serial.println("ERR line_too_long");
      continue;
    }
    commandBuffer[commandLength++] = value;
  }

  if (moveActive && static_cast<int32_t>(millis() - stopAtMs) >= 0) {
    stopMotors(false);
    Serial.println("EVENT STOP timeout");
  }
}
