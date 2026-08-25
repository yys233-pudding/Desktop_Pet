# ESP32 motor control from the web console

The existing web page already sends direction commands through this path:

```text
Browser /app
  -> POST pc/server:8001/app/control
  -> POST pi/server:8000/move or /stop
  -> USB serial at 115200 baud
  -> ESP32
  -> TB6612FNG
  -> left/right DC motors
```

## 1. Flash the ESP32

Open `motion/firmware/esp32_motor_controller/esp32_motor_controller.ino` in Arduino
IDE. Select `ESP32 Dev Module`, select the ESP32 serial port, set upload speed
to 115200, and upload with the motor driver disconnected if flashing is
unstable.

The firmware uses the established wiring:

| TB6612FNG | ESP32 |
|---|---:|
| PWMA | GPIO25 |
| AIN1 | GPIO26 |
| AIN2 | GPIO27 |
| STBY | GPIO13 |
| BIN1 | GPIO32 |
| BIN2 | GPIO33 |
| PWMB | GPIO14 |

Channel A is treated as the left motor and B as the right motor. If one side
runs backwards because of physical motor orientation, change that side's
`*_MOTOR_INVERTED` constant in the sketch instead of swapping the web actions.

TB6612 `VCC` uses ESP32 3.3 V logic power. `VM` must use a suitable separate
motor supply. ESP32, TB6612, and motor-supply grounds must be common. Do not
power the motors from the ESP32 3.3 V pin.

## 2. Connect the ESP32 to Raspberry Pi

Move the ESP32 USB data cable to the Raspberry Pi. The CH340/CP210x adapter
normally appears as `/dev/ttyUSB0`; a native USB board may appear as
`/dev/ttyACM0`. Prefer the stable path under `/dev/serial/by-id/` in `.env`:

```ini
ESP32_SERIAL_PORT=/dev/serial/by-id/<your-esp32-device>
ESP32_BAUD_RATE=115200
```

`ESP32_SERIAL_PORT=auto` is supported for a single attached serial device.
The complete optional configuration fragment is in `motion/.env.example`; copy
the values you need into the repository-root `.env` file.

## 3. Start and test

Start the Pi hardware server normally. A web move command now waits for the
ESP32's `OK` acknowledgement; missing hardware or bad firmware returns HTTP 503
instead of falsely reporting success.

The browser retains the existing speed and duration controls. The ESP32 stops
itself when the requested duration expires, even if the browser or network
disconnects. The stop and emergency-stop commands disable the TB6612 bridge
immediately.
