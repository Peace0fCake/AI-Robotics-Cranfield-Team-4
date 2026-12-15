# Pico MicroPython: UART-over-USB JSON command bridge for RL escape experiment.
# Assumes Adeept pico_car library and earlier-confirmed GPIO wiring.
import sys, time, json
from machine import Pin, time_pulse_us
from pico_car import Motor, Servo, Ultrasonic
import battery
battery.start()

motor = Motor()
motor.init_setup()
motor.motor_stop()
servo = Servo()
ultra = Ultrasonic(3, 2)
line = (Pin(6, Pin.IN), Pin(5, Pin.IN), Pin(4, Pin.IN))

STEER_PIN, SONAR_PIN, TRIM = 7, 8, -5
POWER = 40
STEERING = 30
CRASH_CM = 10.0
GUARD_CM = 15          # forward drive refused if sonar sees something closer (0 = off)
DRIVE_MS = 450
REVERSE_MS = 250
ANGLES = (90, 45, 0, -45, -90)
armed = False
black_streak = 0
finish_latched = False
white_streak = 0
after_white_ms = 0
cross_stage = 0
cross_direction = None
exit_candidate = False


def ping_cm():
    ultra._trig.low()
    time.sleep_us(3)
    ultra._trig.high()
    time.sleep_us(10)
    ultra._trig.low()
    us = time_pulse_us(ultra._echo, 1, 24000)
    if us <= 0:
        return None
    cm = us * 0.0343 / 2
    if cm < 2 or cm > 300:
        return None
    return round(cm, 1)


def scan_one(angle):
    servo.set_angle(SONAR_PIN, angle)
    time.sleep_ms(250)
    results = []
    for _ in range(3):
        d = ping_cm()
        if d is not None:
            results.append(d)
        time.sleep_ms(65)
    if len(results) < 2:
        return None
    results.sort()
    return results[len(results) // 2]


def read_finish(moving=False, dt_ms=0, direction=None):
    """Latch a tape encounter and request motor stop; NOT a confirmed escape.

    Black must be detected by >=2 sensors in two successive moving samples.
    The car must first have been seen on white. No automatic +100 reward.
    """
    global armed, black_streak, exit_candidate
    bits = [pin.value() for pin in line]
    if exit_candidate:
        return bits, False
    black = sum(bits)
    if not armed:
        if black == 0:
            armed = True
            black_streak = 0
        return bits, False
    if moving and direction in ('forward', 'backward'):
        black_streak = black_streak + 1 if black >= 2 else 0
        if black_streak >= 2:
            exit_candidate = True
    return bits, False


def observe():
    motor.motor_stop()
    values = [scan_one(a) for a in ANGLES]

    # Retry only angles where no reliable reading was obtained.
    for i, distance in enumerate(values):
        if distance is None:
            time.sleep_ms(100)
            values[i] = scan_one(ANGLES[i])

    servo.set_angle(SONAR_PIN, 0)
    bits, finish = read_finish()
    missing = any(x is None for x in values)
    crash = (not missing) and min(values) <= CRASH_CM
    return {"sonar": values, "ir": bits, "finish": finish,
            "crash": crash, "valid": not missing,
            "exit_candidate": exit_candidate,
            "cross_stage": cross_stage,
            "cross_direction": cross_direction,
            "black_streak": black_streak,
            "white_streak": white_streak,
            "after_white_ms": after_white_ms}


def act(action, macro=False):
    # Macro-actions for deliberate heading changes.
    # 5: forward-left, reverse-right
    # 6: forward-right, reverse-left
    # Each component uses the normal safety and finish checks.
    if action in (5, 6, 7, 8):
        # 5/6: original turns (2 pairs).
        # 7/8: extended turns (3 pairs), calibration required.
        left_turn = action in (5, 7)
        sequence = (1, 4) if left_turn else (2, 3)
        pairs = 2 if action in (5, 6) else 3

        try:
            for sub_action in sequence * pairs:
                result = act(sub_action, macro=True)

                if (
                    not result['valid']
                    or result['finish']
                    or result['crash']
                    or result.get('guard_stop')
                    or result.get('exit_candidate')
                ):
                    return result

            return result

        finally:
            motor.motor_stop()
            servo.set_angle(STEER_PIN, TRIM)
            time.sleep_ms(80)

    # Actions 0=straight, 1=forward-left, 2=forward-right,
    # 3=reverse-left, 4=reverse-right.
    if action not in (0, 1, 2, 3, 4):
        raise ValueError('Unknown action')
    # Never start a movement with a known virtual crash at current pose.
    before = observe()
    if not before['valid'] or before['finish'] or before['crash'] or before['exit_candidate']:
        return before
    # Explicitly check front before forward movement. This is NOT a guarantee
    # of collision avoidance; rear sensing is unavailable.
    if action <= 2 and before['sonar'][2] <= 14:
        before['crash'] = True
        before['guard_stop'] = True
        return before
    # Servo command was verified on user's hardware: +30 left, -30 right.
    turn = {0: 0, 1: 35, 2: -35, 3: 35, 4: -35}[action]
    direction = 'forward' if action <= 2 else 'backward'
    # Direction-aware adaptive movement.
    # Sonar order: +90, +45, 0, -45, -90 degrees.
    ds = before['sonar']

    if action == 0:
        clearance = min(ds[1], ds[2], ds[3])
    elif action == 1:
        clearance = min(ds[1], ds[2])
    elif action == 2:
        clearance = min(ds[2], ds[3])
    else:
        clearance = None

    if action <= 2:
        if clearance > 40:
            duration = 450
        elif clearance > 20:
            duration = 220
        elif clearance > 14:
            duration = 100
        else:
            # Do not drive forward into a nearby obstacle.
            motor.motor_stop()
            before['guard_stop'] = True
            return before
    else:
        # Rear obstacles cannot currently be measured.
        duration = 250

    # Longer pulses for deliberate multi-point turning.
    # Retain shorter pulses when close to obstacles.
    if macro:
        if action in (1, 2) and clearance > 40:
            duration = 550
        elif action in (3, 4):
            duration = 350

    motor.motor_stop()
    servo.set_angle(SONAR_PIN, 0)
    servo.set_angle(STEER_PIN, TRIM + turn)
    time.sleep_ms(180)
    try:
        motor.move(1, direction, POWER)
        # Sample tape frequently during movement so a short finish stripe
        # cannot disappear while the sonar head is scanning.
        elapsed = 0
        while elapsed < duration:
            delay = min(20, duration - elapsed)
            time.sleep_ms(delay)
            elapsed += delay
            _, seen_finish = read_finish(moving=True, dt_ms=delay, direction=direction)
            if seen_finish or exit_candidate:
                break
    finally:
        motor.motor_stop()
    if not macro:
        servo.set_angle(STEER_PIN, TRIM)
        time.sleep_ms(80)

    return observe()


def send(obj):
    global cross_direction
    print('RL:' + json.dumps(obj))



# ---- Real-time driving (hold-to-drive) -------------------------------------
# {"cmd":"drive","v":-100..100,"steer":-35..35}  (+steer = left). No reply.
# Motors stop automatically if no drive command arrives within DRIVE_TIMEOUT_MS,
# so a dropped connection or released key always stops the car.
from machine import Timer
DRIVE_TIMEOUT_MS = 400
drive_state = {"until": 0, "active": False, "dir": None, "power": 0, "steer": None}


def drive_stop():
    motor.motor_stop()
    drive_state["active"] = False
    drive_state["dir"] = None
    drive_state["power"] = 0


def drive(v, steer):
    v = max(-100, min(100, int(v)))
    steer = max(-35, min(35, int(steer)))
    # Refresh the deadline first so the watchdog cannot cut in mid-update.
    drive_state["until"] = time.ticks_add(time.ticks_ms(), DRIVE_TIMEOUT_MS)
    if steer != drive_state["steer"]:
        servo.set_angle(STEER_PIN, TRIM + steer)
        drive_state["steer"] = steer
    if v == 0:
        drive_stop()
        return
    d = "forward" if v > 0 else "backward"
    p = abs(v)
    drive_state["active"] = True
    if (d, p) != (drive_state["dir"], drive_state["power"]):
        motor.move(1, d, p)
        drive_state["dir"], drive_state["power"] = d, p


def _drive_watchdog(_):
    if drive_state["active"] and time.ticks_diff(time.ticks_ms(), drive_state["until"]) > 0:
        drive_stop()


_drive_timer = Timer(period=50, mode=Timer.PERIODIC, callback=_drive_watchdog)


try:
    servo.set_angle(STEER_PIN, TRIM)
    servo.set_angle(SONAR_PIN, 0)
    send({'ready': True})
    while True:
        raw = sys.stdin.readline()
        if not raw:
            time.sleep_ms(50)
            continue
        try:
            req = json.loads(raw)
            cmd = req.get('cmd')
            if cmd == 'drive':
                v = int(req.get('v', 0))
                if GUARD_CM and v > 0:          # sonar emergency stop, runs on the Pico itself
                    d = ping_cm()
                    if d is not None and d < GUARD_CM:
                        drive(0, req.get('steer', 0))
                        send({'front': d, 'guard': True})
                        continue
                drive(v, req.get('steer', 0))
                continue
            if cmd == 'front':
                # Quick front distance + IR, no sonar sweep.
                send({'front': ping_cm(), 'ir': [pin.value() for pin in line]})
                continue
            if cmd == 'look':
                # aim the sonar servo without stopping the car (+ = left)
                ang = max(-90, min(90, int(req.get('a', 0))))
                servo.set_angle(SONAR_PIN, ang)
                send({'look': ang})
                continue
            # Any other command: stop real-time driving and forget its state.
            drive_stop()
            drive_state["steer"] = None
            if cmd == 'sense':
                send(observe())
            elif cmd == 'reset':
                motor.motor_stop()
                armed = False
                black_streak = 0
                finish_latched = False
                cross_stage = 0
                white_streak = 0
                after_white_ms = 0
                cross_direction = None
                exit_candidate = False
                servo.set_angle(STEER_PIN, TRIM)
                send({'reset': True, 'obs': observe()})
            elif cmd == 'act':
                send(act(int(req['action'])))
            elif cmd == 'stop':
                motor.motor_stop()
                send({'stopped': True})
            else:
                send({'error': 'unknown command'})
        except Exception as e:
            motor.motor_stop()
            send({'error': str(e)})
finally:
    motor.motor_stop()
    servo.set_angle(STEER_PIN, TRIM)
    servo.set_angle(SONAR_PIN, 0)
