# ESP32 motion-test firmware

This target drives the two TT 3–6 V gear motors through a dual H-bridge and
accepts the same motion request used by the Pi server. It intentionally does
not move on boot: every movement is bounded by a duration and `/stop` is
available as an immediate halt. The firmware also simulates a rectangular desk
centred on the robot's boot position. Its default length and width half-limits
are each 100 seconds of motor run time: moving toward an edge changes a signed two-dimensional
position, while moving back restores the distance available in the opposite
direction. A calibrated left or right command declares how many 90-degree
quarter turns it contains, so body-relative commands are mapped through the
robot's current heading. Turning itself does not change position.

## Hardware

This firmware is wired specifically for a TB6612FNG module. Do not connect
either motor to an ESP32 GPIO or power the motors from the ESP32 3.3 V pin.
Use a separate regulated **5 V** motor supply on `VM` (the TB6612FNG's motor
supply is normally specified from 4.5 V), connect its ground to ESP32 GND,
and place a bulk capacitor (for example 470 µF) across `VM`/`GND` near the
driver. The listed 150 mA is the idle current; select the supply for the
motor's actual stall current, which is much higher.

| TB6612FNG | ESP32 / motor supply |
|---|---:|
| AIN1 | GPIO 26 |
| AIN2 | GPIO 27 |
| PWMA | GPIO 25 |
| BIN1 | GPIO 32 |
| BIN2 | GPIO 33 |
| PWMB | GPIO 14 |
| STBY | GPIO 13 |
| VCC | 3.3 V |
| VM | external regulated 5 V motor supply |
| GND | ESP32 GND and motor-supply negative terminal |
| A01 / A02 | left TT motor |
| B01 / B02 | right TT motor |

Connect the two motors to A01/A02 and B01/B02. The default right motor
direction is inverted because motors mounted on opposite sides normally need
opposite electrical polarity for the car to drive forward. Change the two
`*_MOTOR_INVERTED` constants in `src/main.cpp` if needed.

## Configure, build, and upload

Create `src/secrets.h` from the supplied example (it is ignored by Git), then
edit its three values:

```bash
cp src/secrets.h.example src/secrets.h
```

```cpp
#define WIFI_SSID "your-network"
#define WIFI_PASSWORD "your-password"
#define PET_SECRET "desktop-pet-dev-secret-2026"
```

Then run:

```bash
cd firmware
pio run
pio run --target upload
pio device monitor
```

If the repository path contains spaces and the linker cannot create
`firmware.map`, keep build output in a path without spaces:

```bash
PLATFORMIO_BUILD_DIR=/private/tmp/desktop_pet_pio_build pio run
PLATFORMIO_BUILD_DIR=/private/tmp/desktop_pet_pio_build pio run --target upload
```

If Wi-Fi is not configured, the firmware still supports serial testing. It
does not start the HTTP server until it has a Wi-Fi connection.

## Bench test

Lift the wheels clear of the desk for the first test. At 115200 baud, send:

```text
f 0.35 1.0    # forward, 35% PWM, 1 second
b 0.35 1.0    # backward
l 0.35 0.6    # rotate left
r 0.35 0.6    # rotate right
s             # stop
e             # emergency stop
```

Start at low speed and verify both motors turn in the intended direction.

## HTTP test

The ESP32 uses the project secret in the `X-Pet-Secret` header and exposes the
same payload shape as `Pi/server.py`:

```bash
ESP32_IP=192.168.1.50
SECRET=desktop-pet-dev-secret-2026

curl -s -H "X-Pet-Secret: $SECRET" "$ESP32_IP/"
curl -s -X POST -H "Content-Type: application/json" \
  -H "X-Pet-Secret: $SECRET" \
  -d '{"direction":"forward","duration":2,"speed":0.4,"quarter_turns":0}' \
  "$ESP32_IP/move"
curl -s -X POST -H "Content-Type: application/json" \
  -H "X-Pet-Secret: $SECRET" -d '{"emergency":true}' \
  "$ESP32_IP/stop"
```

`duration` is clamped to 0.1–30 s and `speed` to 0–1. Only translation
(`forward` / `backward`) changes the simulated position; turning in place does
not. Translation is clamped to the selected edge. Stopping early records only
the time that actually elapsed. For example, with a 100-second boundary,
forward 100 s reaches the front edge; backward 50 s moves the simulated robot
back to +50 s, so another forward 50 s is allowed. A command that starts at an
edge and points farther outward returns HTTP 409 (`simulated_edge_reached`).
`GET /` reports the signed world position and remaining seconds using labels
relative to the robot's current heading.

This is deterministic edge simulation, not physical edge detection. It cannot
measure wheel slip or know the real distance to a desk edge. Run-time seconds
are intentionally counted independently of the requested speed.

The heading starts as `boot_forward`. A calibrated request declares
`quarter_turns`: `1` means 90°, `2` means 180°, and `4` means 360°. After one
completed left quarter-turn, the boot-forward budget is visible from the robot
as its new `right` budget. A turn updates heading only after it finishes
normally. A legacy turn with `quarter_turns: 0`, or any interrupted turn, sets
`"heading_reliable": false`. Rebooting resets heading and simulated position
to the centre. The configured boundary is retained in ESP32 non-volatile
storage.

## Raspberry Pi USB serial protocol

The production path keeps one USB serial connection open between the Pi and
ESP32. Each line carries a monotonically increasing request ID:

```text
V1 1 MOVE forward 2.000 0.800 0
V1 2 STOP 0
V1 3 STOP 1
V1 4 STATUS
V1 5 BOUNDARY 120.000 80.000
```

The ESP32 immediately confirms an accepted, time-bounded command:

```text
OK V1 1 MOVE forward 2.000 0.800 8.000 0
OK V1 2 STOP 0
OK V1 4 STATUS 3 1 stop 0.000 120.000 80.000 25.000 -10.000
OK V1 5 BOUNDARY 120.000 80.000
```

The last two MOVE values are predicted remaining distance to the edge (`-1`
for a rotation) and declared quarter turns. STATUS returns heading,
reliability, active motion, speed, length limit, width limit,
boot-forward-axis position and boot-right-axis position. Both `BOUNDARY`
values accept 1–3600 seconds and are persisted. A single value is still
accepted as a backward-compatible square. A rejected command returns, for example:

```text
ERR V1 6 SIMULATED_EDGE_REACHED forward
```

The firmware caches the most recent request and response. If the Pi retries
the identical request ID after losing an ACK, the cached response is replayed
without running the motor command twice.

Boot messages and bench-test output do not match this envelope and are ignored
by the Pi. The one-letter `f/b/l/r [speed] [seconds]`, `s`, and `e` commands
remain available for a directly attached serial monitor.
