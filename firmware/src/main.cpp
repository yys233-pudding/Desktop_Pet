/*
 * Desktop Pet - ESP32 two-wheel motion test firmware
 *
 * Motor driver: TB6612FNG (the same direction/pwm interface also works with
 * most dual H-bridge drivers).  The ESP32 must not be connected directly to
 * either motor.
 *
 * HTTP API (compatible with Pi/server.py):
 *   POST /move  {"direction":"forward|backward|left|right",
 *                "duration":2.0, "speed":0.5}
 *   POST /stop  {"emergency":true}
 *   GET  /
 *
 * The command is deliberately time bounded.  A move is stopped in loop()
 * when its requested duration expires, even if the HTTP client disappears.
 */

#include <Arduino.h>
#include <ArduinoJson.h>
#include <WebServer.h>
#include <WiFi.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#if __has_include("secrets.h")
#include "secrets.h"
#endif

// Define these values in src/secrets.h, or provide -D WIFI_SSID=... etc. in
// platformio.ini. The defaults intentionally do not attempt to connect to a
// real network.
#ifndef WIFI_SSID
#define WIFI_SSID "YOUR_WIFI_SSID"
#endif

#ifndef WIFI_PASSWORD
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
#endif

// Must match comm/auth.py on the Pi unless you change it in both places.
#ifndef PET_SECRET
#define PET_SECRET "desktop-pet-dev-secret-2026"
#endif

// TB6612FNG wiring, matching the physical ESP32 -> driver connections:
//   GPIO 13 -> STBY, GPIO 14 -> PWMB, GPIO 27 -> AIN2, GPIO 26 -> AIN1,
//   GPIO 25 -> PWMA, GPIO 33 -> BIN2, GPIO 32 -> BIN1, 3V3 -> VCC.
// Motor channel A is used as the left wheel and channel B as the right wheel.
constexpr uint8_t LEFT_IN1 = 26;   // TB6612 AIN1
constexpr uint8_t LEFT_IN2 = 27;   // TB6612 AIN2
constexpr uint8_t LEFT_PWM = 25;   // TB6612 PWMA
constexpr uint8_t RIGHT_IN1 = 32;  // TB6612 BIN1
constexpr uint8_t RIGHT_IN2 = 33;  // TB6612 BIN2
constexpr uint8_t RIGHT_PWM = 14;  // TB6612 PWMB
constexpr uint8_t DRIVER_STBY = 13;  // TB6612 STBY

// The motors face opposite directions on a typical 2WD chassis. If a test
// shows that forward makes one wheel run backward, change that motor's flag.
constexpr bool LEFT_MOTOR_INVERTED = false;
constexpr bool RIGHT_MOTOR_INVERTED = true;
constexpr float LEFT_SPEED_SCALE = 0.95f;
constexpr float RIGHT_SPEED_SCALE = 1.0f;

constexpr uint8_t LEFT_PWM_CHANNEL = 0;
constexpr uint8_t RIGHT_PWM_CHANNEL = 1;
constexpr uint32_t PWM_FREQUENCY_HZ = 20000;
constexpr uint8_t PWM_RESOLUTION_BITS = 10;
constexpr uint16_t PWM_MAX = (1U << PWM_RESOLUTION_BITS) - 1;

constexpr float MIN_DURATION_SECONDS = 0.1f;
constexpr float MAX_DURATION_SECONDS = 10.0f;
// Per boot, each direction may run for at most ten seconds in total.  This is
// a deterministic motion budget, not a physical cliff/edge sensor.
constexpr uint32_t DIRECTION_BUDGET_MS = 10000; // 10 seconds
constexpr float MIN_START_SPEED = 0.12f;
constexpr uint32_t WIFI_CONNECT_TIMEOUT_MS = 20000;
constexpr uint32_t WIFI_RETRY_INTERVAL_MS = 10000;

WebServer server(80);
const char *COLLECTED_HEADERS[] = {"X-Pet-Secret"};

enum class Motion : uint8_t {
  Stop,
  Forward,
  Backward,
  Left,
  Right,
};

Motion activeMotion = Motion::Stop;
float activeSpeed = 0.0f;
uint32_t motionStartedMs = 0;
uint32_t motionDeadlineMs = 0;
uint32_t directionUsedMs[4] = {0, 0, 0, 0}; //forward, backward, left, right
bool emergencyStopRequested = false;
uint32_t lastWifiRetryMs = 0;
bool httpServerStarted = false;
String serialLine;

const char *motionName(Motion motion) {
  switch (motion) {
    case Motion::Forward: return "forward";
    case Motion::Backward: return "backward";
    case Motion::Left: return "left";
    case Motion::Right: return "right";
    case Motion::Stop: return "stop";
  }
  return "stop";
}

int8_t motionBudgetIndex(Motion motion) {
  switch (motion) {
    case Motion::Forward: return 0;
    case Motion::Backward: return 1;
    case Motion::Left: return 2;
    case Motion::Right: return 3;
    case Motion::Stop: return -1;
  }
  return -1;
}

uint32_t usedMotionMs(Motion motion) {
  const int8_t index = motionBudgetIndex(motion);
  if (index < 0) return 0;

  uint32_t used = directionUsedMs[index];
  if (activeMotion == motion) {
    used += millis() - motionStartedMs;
  }
  return min(used, DIRECTION_BUDGET_MS);
}

uint32_t remainingMotionMs(Motion motion) {
  const uint32_t used = usedMotionMs(motion);
  return used >= DIRECTION_BUDGET_MS ? 0 : DIRECTION_BUDGET_MS - used;
}

void accountActiveMotion() {
  const int8_t index = motionBudgetIndex(activeMotion);
  if (index < 0) return;

  const uint32_t now = millis();
  const uint32_t elapsed = now - motionStartedMs;
  directionUsedMs[index] = min(
      DIRECTION_BUDGET_MS,
      directionUsedMs[index] + elapsed);
  // Prevent the same interval being charged twice if another helper reads or
  // stops the active motion immediately afterwards.
  motionStartedMs = now;
}

uint16_t speedToDuty(float speed) {
  speed = constrain(speed, 0.0f, 1.0f);
  if (speed == 0.0f) return 0;

  // Small TT gear motors often do not start reliably at very low PWM. Keep
  // the requested 0.0 as stop, but add a modest starting duty above it.
  speed = max(speed, MIN_START_SPEED);
  return static_cast<uint16_t>(lroundf(speed * PWM_MAX));
}

void setMotor(int8_t direction, float speed, uint8_t in1, uint8_t in2,
              uint8_t pwmChannel, bool inverted) {
  if (inverted) direction = -direction;

  if (direction > 0) {
    digitalWrite(in1, HIGH);
    digitalWrite(in2, LOW);
  } else if (direction < 0) {
    digitalWrite(in1, LOW);
    digitalWrite(in2, HIGH);
  } else {
    // Coast to a stop. The driver is put in standby by stopMotors(), so the
    // short direction transition does not keep the motor energized.
    digitalWrite(in1, LOW);
    digitalWrite(in2, LOW);
  }
  ledcWrite(pwmChannel, direction == 0 ? 0 : speedToDuty(speed));
}

void stopMotors(bool emergency = false) {
  accountActiveMotion();
  setMotor(0, 0.0f, LEFT_IN1, LEFT_IN2, LEFT_PWM_CHANNEL,
           LEFT_MOTOR_INVERTED);
  setMotor(0, 0.0f, RIGHT_IN1, RIGHT_IN2, RIGHT_PWM_CHANNEL,
           RIGHT_MOTOR_INVERTED);
  digitalWrite(DRIVER_STBY, LOW);
  activeMotion = Motion::Stop;
  activeSpeed = 0.0f;
  motionStartedMs = 0;
  motionDeadlineMs = 0;
  emergencyStopRequested = emergency;
}

float drive(Motion motion, float speed, float durationSeconds) {
  accountActiveMotion();

  const int8_t budgetIndex = motionBudgetIndex(motion);
  if (budgetIndex < 0) {
    stopMotors(false);
    return 0.0f;
  }

  const uint32_t remainingMs = remainingMotionMs(motion);
  if (remainingMs == 0) {
    stopMotors(false);
    return 0.0f;
  }

  const uint32_t requestedMs = static_cast<uint32_t>(
      max(1.0f, durationSeconds * 1000.0f));
  const uint32_t allowedMs = min(requestedMs, remainingMs);
  int8_t leftDirection = 0;
  int8_t rightDirection = 0;

  switch (motion) {
    case Motion::Forward:
      leftDirection = 1;
      rightDirection = 1;
      break;
    case Motion::Backward:
      leftDirection = -1;
      rightDirection = -1;
      break;
    case Motion::Left:
      leftDirection = -1;
      rightDirection = 1;
      break;
    case Motion::Right:
      leftDirection = 1;
      rightDirection = -1;
      break;
    case Motion::Stop:
      stopMotors(false);
      return 0.0f;
  }

  digitalWrite(DRIVER_STBY, HIGH);
  setMotor(leftDirection, constrain(speed * LEFT_SPEED_SCALE, 0.0f, 1.0f), LEFT_IN1, LEFT_IN2, LEFT_PWM_CHANNEL,
           LEFT_MOTOR_INVERTED);
  setMotor(rightDirection, constrain(speed * RIGHT_SPEED_SCALE, 0.0f, 1.0f), RIGHT_IN1, RIGHT_IN2, RIGHT_PWM_CHANNEL,
           RIGHT_MOTOR_INVERTED);
  activeMotion = motion;
  activeSpeed = speed;
  motionStartedMs = millis();
  motionDeadlineMs = motionStartedMs + allowedMs;
  emergencyStopRequested = false;
  return static_cast<float>(allowedMs) / 1000.0f;
}

bool authorized() {
  // An empty secret is never accepted. This prevents accidentally deploying
  // an unauthenticated network motor controller.
  const String supplied = server.header("X-Pet-Secret");
  return strlen(PET_SECRET) > 0 && supplied == PET_SECRET;
}

bool requireAuth() {
  if (authorized()) return true;
  server.send(401, "application/json",
              "{\"status\":\"error\",\"message\":\"unauthorized\"}");
  return false;
}

bool parseMotion(const char *value, Motion &motion) {
  if (!value) return false;
  if (strcmp(value, "forward") == 0) motion = Motion::Forward;
  else if (strcmp(value, "backward") == 0) motion = Motion::Backward;
  else if (strcmp(value, "left") == 0) motion = Motion::Left;
  else if (strcmp(value, "right") == 0) motion = Motion::Right;
  else return false;
  return true;
}

void handleRoot() {
  StaticJsonDocument<512> response;
  response["status"] = "ok";
  response["device"] = "desktop-pet-esp32";
  response["motion"] = motionName(activeMotion);
  response["speed"] = activeSpeed;
  response["emergency_stop"] = emergencyStopRequested;
  response["direction_budget_seconds"] =
      static_cast<float>(DIRECTION_BUDGET_MS) / 1000.0f;
  JsonObject used = response.createNestedObject("direction_used_seconds");
  JsonObject remaining = response.createNestedObject("direction_remaining_seconds");
  const Motion directions[] = {
      Motion::Forward, Motion::Backward, Motion::Left, Motion::Right};
  for (const Motion direction : directions) {
    used[motionName(direction)] =
        static_cast<float>(usedMotionMs(direction)) / 1000.0f;
    remaining[motionName(direction)] =
        static_cast<float>(remainingMotionMs(direction)) / 1000.0f;
  }
  response["ip"] = WiFi.localIP().toString();
  String body;
  serializeJson(response, body);
  server.send(200, "application/json", body);
}

void handleMove() {
  if (!requireAuth()) return;
  if (!server.hasArg("plain")) {
    server.send(400, "application/json",
                "{\"status\":\"error\",\"message\":\"JSON body required\"}");
    return;
  }

  StaticJsonDocument<256> request;
  const DeserializationError error = deserializeJson(request, server.arg("plain"));
  if (error) {
    server.send(400, "application/json",
                "{\"status\":\"error\",\"message\":\"invalid JSON\"}");
    return;
  }

  Motion motion;
  if (!parseMotion(request["direction"] | "", motion)) {
    server.send(422, "application/json",
                "{\"status\":\"error\",\"message\":\"invalid direction\"}");
    return;
  }

  float duration = request["duration"] | 1.0f;
  float speed = request["speed"] | 0.5f;
  if (!isfinite(duration) || !isfinite(speed)) {
    server.send(422, "application/json",
                "{\"status\":\"error\",\"message\":\"duration and speed must be finite\"}");
    return;
  }
  duration = constrain(duration, MIN_DURATION_SECONDS, MAX_DURATION_SECONDS);
  speed = constrain(speed, 0.0f, 1.0f);

  const float effectiveDuration = drive(motion, speed, duration);
  if (effectiveDuration <= 0.0f) {
    StaticJsonDocument<256> response;
    response["status"] = "error";
    response["code"] = "direction_budget_exhausted";
    response["direction"] = motionName(motion);
    response["remaining_seconds"] = 0.0f;
    String body;
    serializeJson(response, body);
    server.send(409, "application/json", body);
    return;
  }

  StaticJsonDocument<256> response;
  response["status"] = "success";
  response["action"] = "move";
  response["direction"] = motionName(motion);
  response["duration"] = effectiveDuration;
  response["speed"] = speed;
  response["remaining_after_move_seconds"] = max(
      0.0f,
      static_cast<float>(remainingMotionMs(motion)) / 1000.0f - effectiveDuration);
  String body;
  serializeJson(response, body);
  server.send(200, "application/json", body);
}

void handleStop() {
  if (!requireAuth()) return;
  bool emergency = false;
  if (server.hasArg("plain") && server.arg("plain").length() > 0) {
    StaticJsonDocument<128> request;
    if (deserializeJson(request, server.arg("plain")) == DeserializationError::Ok) {
      emergency = request["emergency"] | false;
    }
  }
  stopMotors(emergency);

  StaticJsonDocument<128> response;
  response["status"] = "success";
  response["action"] = "stop";
  response["emergency"] = emergency;
  String body;
  serializeJson(response, body);
  server.send(200, "application/json", body);
}

void sendNotFound() {
  server.send(404, "application/json",
              "{\"status\":\"error\",\"message\":\"not found\"}");
}

void connectWifi() {
  if (strcmp(WIFI_SSID, "YOUR_WIFI_SSID") == 0) {
    Serial.println("Wi-Fi is not configured. HTTP control is disabled; use serial commands.");
    return;
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("Connecting to Wi-Fi '%s'", WIFI_SSID);
  const uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < WIFI_CONNECT_TIMEOUT_MS) {
    delay(250);
    Serial.print('.');
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("HTTP control: http://");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("Wi-Fi connection failed. Motion remains available over serial.");
    WiFi.disconnect(true, true);
  }
}

void serviceWifi() {
  if (strcmp(WIFI_SSID, "YOUR_WIFI_SSID") == 0) return;
  if (WiFi.status() == WL_CONNECTED) {
    if (!httpServerStarted) {
      server.begin();
      httpServerStarted = true;
      Serial.println("HTTP server started after Wi-Fi reconnect");
    }
    return;
  }
  if (millis() - lastWifiRetryMs < WIFI_RETRY_INTERVAL_MS) return;
  lastWifiRetryMs = millis();
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

void processSerialCommand(String command) {
  command.trim();
  command.toLowerCase();
  if (command.length() == 0) return;

  const char commandCode = command.charAt(0);
  if (commandCode == 's') {
    stopMotors(false);
    Serial.println("stopped");
    return;
  }
  if (commandCode == 'e') {
    stopMotors(true);
    Serial.println("EMERGENCY STOP");
    return;
  }

  Motion motion;
  switch (commandCode) {
    case 'f': motion = Motion::Forward; break;
    case 'b': motion = Motion::Backward; break;
    case 'l': motion = Motion::Left; break;
    case 'r': motion = Motion::Right; break;
    default:
      Serial.println("Use: f/b/l/r [speed 0..1] [seconds], s=stop, e=emergency");
      return;
  }

  float speed = 0.5f;
  float duration = 1.0f;
  sscanf(command.c_str() + 1, "%f %f", &speed, &duration);
  speed = constrain(speed, 0.0f, 1.0f);
  duration = constrain(duration, MIN_DURATION_SECONDS, MAX_DURATION_SECONDS);
  const float effectiveDuration = drive(motion, speed, duration);
  if (effectiveDuration <= 0.0f) {
    Serial.printf("%s budget exhausted (10.00s used since boot)\n",
                  motionName(motion));
    return;
  }
  Serial.printf("%s for %.2fs at %.2f (%.2fs remains after this move)\n",
                motionName(motion), effectiveDuration, speed,
                max(0.0f,
                    static_cast<float>(remainingMotionMs(motion)) / 1000.0f -
                        effectiveDuration));
}

void serviceSerial() {
  while (Serial.available()) {
    const char character = static_cast<char>(Serial.read());
    if (character == '\n' || character == '\r') {
      processSerialCommand(serialLine);
      serialLine = "";
    } else if (serialLine.length() < 80) {
      serialLine += character;
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(250);
  Serial.println("\nDesktop Pet ESP32 motion test");

  pinMode(LEFT_IN1, OUTPUT);
  pinMode(LEFT_IN2, OUTPUT);
  pinMode(RIGHT_IN1, OUTPUT);
  pinMode(RIGHT_IN2, OUTPUT);
  pinMode(DRIVER_STBY, OUTPUT);

  ledcSetup(LEFT_PWM_CHANNEL, PWM_FREQUENCY_HZ, PWM_RESOLUTION_BITS);
  ledcSetup(RIGHT_PWM_CHANNEL, PWM_FREQUENCY_HZ, PWM_RESOLUTION_BITS);
  ledcAttachPin(LEFT_PWM, LEFT_PWM_CHANNEL);
  ledcAttachPin(RIGHT_PWM, RIGHT_PWM_CHANNEL);
  stopMotors();

  server.collectHeaders(COLLECTED_HEADERS, 1);
  server.on("/", HTTP_GET, handleRoot);
  server.on("/move", HTTP_POST, handleMove);
  server.on("/stop", HTTP_POST, handleStop);
  server.onNotFound(sendNotFound);

  connectWifi();
  if (WiFi.status() == WL_CONNECTED) {
    server.begin();
    httpServerStarted = true;
    Serial.println("HTTP server started");
  }
  Serial.println("Serial: f/b/l/r [speed] [seconds], s=stop, e=emergency");
}

void loop() {
  serviceSerial();
  serviceWifi();
  if (httpServerStarted) server.handleClient();

  if (activeMotion != Motion::Stop &&
      static_cast<int32_t>(millis() - motionDeadlineMs) >= 0) {
    stopMotors(false);
    Serial.println("motion duration complete");
  }
  delay(2);
}
