# ESP32 motion-test firmware

This target drives the two TT 3–6 V gear motors through a dual H-bridge and
accepts the same motion request used by the Pi server. It intentionally does
not move on boot: every movement is bounded by a duration and `/stop` is
available as an immediate halt.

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
  -d '{"direction":"forward","duration":2,"speed":0.4}' \
  "$ESP32_IP/move"
curl -s -X POST -H "Content-Type: application/json" \
  -H "X-Pet-Secret: $SECRET" -d '{"emergency":true}' \
  "$ESP32_IP/stop"
```

`duration` is clamped to 0.1–30 s and `speed` to 0–1. A normal stop clears
the emergency indication; the emergency flag itself is recorded in the
status response but does not latch movement permanently, so the bench test
can continue after checking the stop path.
