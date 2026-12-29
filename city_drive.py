"""
CITY DRIVE - webcam hand-controlled driving game

Hands: show both, hold them comfortably, press SPACE to set neutral.
  Tilt = steer | raise = gas | lower = brake (further = stronger)
Keys: W/S gas/brake, A/D steer, G hand control, P pause, R restart, Esc quit
"""
import math
import random
import time

import cv2
import mediapipe as mp
import pygame

WIDTH, HEIGHT, FPS = 1200, 760, 60
HORIZON, F, CAM_H, CAM_BACK = 250, 850, 3.0, 7.5
LANES = (-3.6, 0.0, 3.6)

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("City Drive")
clock = pygame.time.Clock()
FONT_BIG = pygame.font.SysFont("arial", 44, bold=True)
FONT = pygame.font.SysFont("arial", 24, bold=True)
SMALL = pygame.font.SysFont("arial", 14, bold=True)
WHITE, BLACK, RED = (245, 245, 245), (15, 15, 18), (215, 50, 45)
GREEN, YELLOW = (70, 200, 100), (250, 200, 50)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))

# ------------------------------ CAMERA ------------------------------
# OpenCV is tested with DirectShow first (the backend that worked on this PC).
# If the camera is temporarily busy/not ready, read_hands() retries automatically.
def open_camera():
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)
    if camera.isOpened():
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Discard startup frames; some webcams need a moment after opening.
        for _ in range(4):
            camera.read()
        return camera
    camera.release()
    return None

cap = open_camera()
camera_ok = cap is not None
last_camera_retry = 0.0
camera_read_failures = 0

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.60,
    min_tracking_confidence=0.60,
)
mp_draw = mp.solutions.drawing_utils

# ------------------------------ HAND INPUT ------------------------------
def read_hands():
    """Return steering angle, throttle value, camera frame, and status."""
    global cap, camera_ok, last_camera_retry, camera_read_failures

    # Retry periodically if the camera did not open or stopped delivering frames.
    if cap is None or not cap.isOpened():
        camera_ok = False
        if time.time() - last_camera_retry >= 2.0:
            last_camera_retry = time.time()
            cap = open_camera()
            camera_ok = cap is not None
        if not camera_ok:
            return None, None, None, "RECONNECTING CAMERA..."

    ok, frame = cap.read()
    if not ok or frame is None:
        camera_read_failures += 1
        if camera_read_failures >= 8:
            cap.release()
            cap = None
            camera_ok = False
            camera_read_failures = 0
            last_camera_retry = 0.0
        return None, None, None, "WAITING FOR CAMERA FRAME..."

    camera_read_failures = 0
    camera_ok = True
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    wrist_angle = None
    throttle = None
    status = "SHOW BOTH HANDS"

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            # This is the original visual feedback: full landmark skeleton.
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        if len(result.multi_hand_landmarks) >= 2:
            h, w, _ = frame.shape
            wrists = []
            for hand in result.multi_hand_landmarks[:2]:
                wrist = hand.landmark[mp_hands.HandLandmark.WRIST]
                wrists.append((wrist.x * w, wrist.y * h))
            wrists.sort(key=lambda point: point[0])
            left, right = wrists[0], wrists[1]

            # Original yellow wrist-to-wrist guide line.
            cv2.line(frame, (int(left[0]), int(left[1])),
                     (int(right[0]), int(right[1])), (0, 255, 255), 4)
            cv2.circle(frame, (int(left[0]), int(left[1])), 9, (0, 255, 255), -1)
            cv2.circle(frame, (int(right[0]), int(right[1])), 9, (0, 255, 255), -1)

            wrist_angle = math.degrees(math.atan2(
                right[1] - left[1], right[0] - left[0]
            ))
            # Wrist midpoint vertical position: high = accelerate, low = brake.
            midpoint_y = (left[1] + right[1]) / 2
            throttle = midpoint_y / h  # raw height; calibrated in the game
            status = "TWO HANDS DETECTED"
        else:
            status = "SHOW YOUR SECOND HAND"

    return wrist_angle, throttle, frame, status



def text(s, x, y, color=WHITE, font=SMALL, center=True):
    img = font.render(str(s), True, color)
    screen.blit(img, img.get_rect(center=(x, y)) if center else (x, y))


def box(color, rect, radius=8, width=0):
    pygame.draw.rect(screen, color, rect, width, border_radius=radius)


def project(x, dz, cam_x, curve, height=0.0):
    s = F / dz
    return (WIDTH / 2 + (x - cam_x + curve * dz * dz) * s,
            HORIZON + (CAM_H - height) * s, s)


def draw_world(dist, cam_x, curve):
    shift = clamp(curve * 40000, -90, 90)
    screen.blit(SKY, (-100 - shift, 0))
    screen.fill((118, 122, 118), (0, HORIZON, WIDTH, HEIGHT - HORIZON))

    step = 4.0
    first = int(dist // step)
    for i in range(first + 55, first - 3, -1):   # far to near
        z0 = max(i*step - dist + CAM_BACK, 2.5)
        z1 = max((i+1)*step - dist + CAM_BACK, 2.6)

        def strip(a, b, color):
            pts = [project(a, z0, cam_x, curve), project(b, z0, cam_x, curve),
                   project(b, z1, cam_x, curve), project(a, z1, cam_x, curve)]
            pygame.draw.polygon(screen, color, [(p[0], p[1]) for p in pts])

        strip(-8.5, 8.5, (150, 148, 142) if i % 2 else (160, 158, 150))  # footpath
        strip(-6.2, 6.2, (205, 60, 50) if i % 2 else WHITE)              # kerb
        strip(-5.8, 5.8, (66, 68, 72) if i % 2 else (70, 72, 76))        # asphalt
        strip(-5.45, -5.3, WHITE)
        strip(5.3, 5.45, WHITE)
        if i % 3 == 0:
            strip(-1.87, -1.73, WHITE)
            strip(1.73, 1.87, WHITE)

    for i in range(first + 55, first - 1, -1):   # scenery, far to near
        z0 = i*step - dist + CAM_BACK
        if z0 < 3:
            continue
        for side in (-1, 1):
            k = (i // 4) * 7 + (side > 0) * 3
            if i % 4 == 0:
                draw_building(side, k, z0, cam_x, curve)
            if i % 4 == 2 and z0 < 160:
                x, y, sc = project(side * 9.6, z0, cam_x, curve)
                screen.fill((90, 66, 45), (x - .12*sc, y - 2*sc, max(1, .24*sc), 2*sc))
                for dx, up, r, col in ((-.55, 2.4, .8, (38, 98, 52)), (.55, 2.5, .8, (52, 118, 56)),
                                       (0, 3.1, 1.0, (70, 140, 66))):
                    pygame.draw.circle(screen, col, (int(x + dx*sc), int(y - up*sc)),
                                       max(1, int(r*sc)))
            if i % 6 == 0:                        # street lamp
                x, y, sc = project(side * 7.2, z0, cam_x, curve)
                top, arm = y - 6.5*sc, x - side*1.6*sc
                width = max(1, int(.13*sc))
                pygame.draw.line(screen, (60, 64, 72), (x, y), (x, top), width)
                pygame.draw.line(screen, (60, 64, 72), (x, top), (arm, top - .25*sc), width)
                pygame.draw.ellipse(screen, (255, 236, 160),
                                    (arm - .35*sc, top - .35*sc, max(2, .7*sc), max(2, .3*sc)))


def make_sky():
    sky = pygame.Surface((WIDTH + 200, HORIZON))
    for y in range(HORIZON):
        t = y / HORIZON
        sky.fill((int(88 + 140*t), int(150 + 80*t), int(232 + 8*t)), (0, y, WIDTH + 200, 1))
    rng = random.Random(7)
    for _ in range(9):                            # clouds
        x, y = rng.randint(0, 1300), rng.randint(25, 100)
        for dx, dy, r in ((0, 0, 20), (24, -8, 26), (52, 0, 19)):
            pygame.draw.circle(sky, (242, 246, 252), (x+dx, y+dy), r)
    for color, low, high, wmax in (((160, 184, 212), 60, 160, 55), ((118, 143, 176), 30, 105, 75)):
        x = 0
        while x < WIDTH + 200:
            w, h = rng.randint(30, wmax), rng.randint(low, high)
            sky.fill(color, (x, HORIZON - h, w, h))
            if h > 110:
                pygame.draw.line(sky, color, (x + w//2, HORIZON-h), (x + w//2, HORIZON-h-22), 3)
            for yy in range(HORIZON - h + 7, HORIZON, 11):
                sky.fill(shade(color, 1.18), (x + 5, yy, max(1, w - 10), 3))
            x += w + rng.randint(0, 8)
    return sky


SIGNS = [(FONT_BIG.render(name, True, WHITE, bg).convert_alpha()) for name, bg in (
    ("  CHAI CORNER  ", (170, 70, 35)), ("  CITY MART  ", (30, 120, 80)),
    ("  MOBILE HUB  ", (40, 80, 170)), ("  SWEET HOUSE  ", (170, 40, 100)),
    ("  BOOK DEPOT  ", (90, 60, 140)))]


def draw_building(side, k, z, cam_x, curve):
    style = k % 3                                 # 0 glass tower, 1 shops, 2 flats
    inner, outer, z2 = side * 11.5, side * 20, z + 13.5
    tall = (20 + k % 4 * 4) if style == 0 else (8 + k % 3 * 2) if style == 1 else (12 + k % 3 * 3)
    base = [[(70, 130, 170), (80, 150, 145), (95, 110, 160)],
            [(226, 190, 135), (205, 125, 100), (232, 220, 195)],
            [(188, 196, 204), (214, 168, 150), (170, 185, 155)]][style][k % 7 % 3]
    haze = clamp((z - 60) / 170, 0, .8)

    def c(color, f=1.0):                          # shade + distance haze
        return tuple(int(clamp(v*f, 0, 255)*(1-haze) + h*haze)
                     for v, h in zip(color, (205, 220, 238)))

    def quad(color, xa, xb, za, zb, h0, h1):
        pts = [(xa, za, h0), (xb, zb, h0), (xb, zb, h1), (xa, za, h1)]
        pygame.draw.polygon(screen, color,
                            [project(x, d, cam_x, curve, h)[:2] for x, d, h in pts])

    quad(c(base, .7), inner, inner, z, z2, 0, tall)        # side wall
    quad(c(base), inner, outer, z, z, 0, tall)             # front wall
    quad(c(base, .5), inner, inner, z, z2, tall, tall+.6)  # parapet
    quad(c(base, .6), inner, outer, z, z, tall, tall+.6)
    if z > 150:
        return
    glass = (150, 205, 232) if style == 0 else (70, 100, 135)
    start = 4.4 if style == 1 else 1.0
    h = start
    while h + 1.5 < tall:
        for n in range(3):                        # windows on the road side
            d = z + .8 + n*4.3
            quad(c(glass, .8), inner, inner, d, d+3, h, h+2)
        for n in range(3):                        # windows on the front
            a = inner + side*(.6 + n*2.7)
            quad(c(glass, 1.08 if style == 0 else 1), a, a + side*2, z, z, h, h+2)
        if style == 2:                            # balconies
            quad(c((240, 240, 236)), inner, inner - side*.7, z+.5, z+.5, h-.25, h+.25)
            quad(c((225, 225, 220)), inner - side*.7, inner - side*.7, z+.5, z2-.5, h-.25, h+.35)
        h += 3.1
    if style == 1:                                # shopfront, awning, sign
        awning = c([(200, 55, 45), (35, 125, 95), (235, 160, 40)][k % 4 % 3])
        quad(c((45, 55, 70)), inner, inner, z+1, z2-1, 0, 2.6)
        quad(awning, inner, inner - side*1.3, z+1, z+1, 3.3, 2.7)
        quad(awning, inner - side*1.3, inner - side*1.3, z+1, z2-1, 2.3, 2.8)
        quad(c((45, 55, 70)), inner + side*.5, inner + side*7, z, z, 0, 2.6)
        x, y, sc = project(inner + side*3.9, z, cam_x, curve, 3.4)
        if 6 < sc < 140:
            sign = SIGNS[k % len(SIGNS)]
            w = int(6.4*sc)
            img = pygame.transform.smoothscale(sign, (w, max(1, w*sign.get_height()//sign.get_width())))
            screen.blit(img, img.get_rect(center=(x, y)))
    elif style == 0:                              # rooftop antenna
        quad(c((60, 65, 75)), inner + side*3, inner + side*3.3, z, z, tall, tall+5)


SPRITES = {}


def shade(c, f):
    return tuple(int(clamp(v*f, 0, 255)) for v in c)


def car_sprite(kind, color, braking):
    key = (kind, color, braking)
    if key in SPRITES:
        return SPRITES[key]
    s = pygame.Surface((440, 340), pygame.SRCALPHA)
    poly = lambda c, pts: pygame.draw.polygon(s, c, pts)
    rect = lambda c, r, rad=0: pygame.draw.rect(s, c, r, border_radius=rad)
    suv, sport = kind == "suv", kind == "sport"
    roof = 45 if suv else 105 if sport else 80

    pygame.draw.ellipse(s, (0, 0, 0, 100), (20, 285, 400, 50))
    for x in (38, 322):                                   # tyres with tread
        rect((18, 18, 20), (x, 230, 80, 90), 18)
        for y in range(250, 315, 13):
            pygame.draw.line(s, (55, 55, 60), (x+10, y), (x+70, y), 4)
    # cabin, glass and reflection
    poly(shade(color, .8), [(78, 170), (120, roof+8), (140, roof), (300, roof),
                            (320, roof+8), (362, 170)])
    poly((28, 42, 60), [(103, 165), (138, roof+17), (302, roof+17), (337, 165)])
    poly((75, 105, 135), [(150, roof+20), (205, roof+20), (150, 162), (118, 162)])
    for x in (38, 364):                                   # mirrors
        rect(shade(color, .7), (x, 145, 38, 25), 9)
    # body with rounded haunches and paint highlights
    poly(color, [(45, 195), (62, 166), (100, 155), (340, 155), (378, 166),
                 (395, 195), (398, 265), (375, 285), (65, 285), (42, 265)])
    poly(shade(color, 1.35), [(68, 170), (105, 160), (335, 160), (372, 170),
                              (340, 176), (100, 176)])
    poly(shade(color, .75), [(44, 235), (396, 235), (398, 265), (375, 285),
                             (65, 285), (42, 265)])
    tail = (255, 45, 35) if braking else (165, 20, 25)
    if sport:
        rect(tail, (60, 188, 320, 20), 9)                 # full-width LED bar
        for x in (125, 200):
            rect((30, 30, 34), (x + 8, 100, 10, 62))
        poly((24, 24, 28), [(65, 135), (375, 135), (360, 153), (80, 153)])
        poly(shade(color, 1.2), [(65, 132), (375, 132), (372, 139), (68, 139)])
    else:
        for x in (55, 303):
            rect((60, 10, 12), (x, 185, 82, 34), 10)
            rect(tail, (x+4, 189, 74, 20), 7)
            rect((255, 175, 40), (x+10, 211, 62, 5), 2)
    if suv:
        rect((40, 40, 44), (130, roof-12, 180, 9), 4)     # roof rail
    rect((235, 238, 240), (172, 222, 96, 32), 5)          # plate
    rect((45, 75, 140), (176, 226, 12, 24), 2)
    rect((30, 30, 34), (80, 260, 280, 32), 12)            # diffuser
    for x in (105, 300):
        pygame.draw.ellipse(s, (185, 190, 195), (x, 265, 36, 22))
        pygame.draw.ellipse(s, (20, 20, 22), (x+6, 269, 24, 14))
    SPRITES[key] = s
    return s


def draw_car(x, dz, cam_x, curve, color, braking=False, kind="sedan"):
    cx, gy, sc = project(x, dz, cam_x, curve)
    w = max(4, int(2.3 * sc))
    img = pygame.transform.smoothscale(car_sprite(kind, color, braking), (w, w*340//440))
    screen.blit(img, img.get_rect(midbottom=(cx, gy + .08*sc)))


def pedal(x, label, amount, color):
    box((35, 37, 42), (x, 590, 80, 145), 14)
    fill = int(137 * amount)
    if fill:
        box(color, (x + 4, 731 - fill, 72, fill), 10)
    for i in range(5):
        pygame.draw.line(screen, (175, 178, 185), (x+18, 610+i*22), (x+62, 610+i*22), 4)
    text(label, x + 40, 748)


def make_wheel():
    s = pygame.Surface((230, 230), pygame.SRCALPHA)
    pygame.draw.circle(s, (25, 25, 28), (115, 115), 110, 25)
    pygame.draw.circle(s, (80, 80, 86), (115, 115), 110, 3)
    for end in ((24, 115), (206, 115), (115, 206)):
        pygame.draw.line(s, (50, 50, 55), (115, 115), end, 20)
    pygame.draw.circle(s, (55, 55, 62), (115, 115), 38)
    pygame.draw.rect(s, YELLOW, (108, 6, 14, 22))
    return s


WHEEL = make_wheel()
SKY = make_sky()


class Game:
    def __init__(self):
        self.x = self.speed = self.dist = self.steer = 0.0
        self.gas = self.brake = self.curve = self.spawn = self.flash = 0.0
        self.health, self.score, self.fuel = 100, 0, 100.0
        self.traffic = []
        self.base = None
        self.hand_on, self.paused, self.over = True, False, ""
        self.frame, self.status = None, "STARTING CAMERA"

    def update(self, dt, keys):
        angle = height = None
        self.frame, self.status = None, "HAND CONTROL OFF"
        if self.hand_on:
            angle, height, self.frame, self.status = read_hands()
        if self.paused or self.over:
            return

        steer = gas = brake = 0.0
        if angle is not None:
            if self.base is None:
                self.base = (angle, height)
            tilt = (angle - self.base[0] + 180) % 360 - 180
            if abs(tilt) > 3:                      # dead zone
                steer = clamp((tilt - math.copysign(3, tilt)) / 37, -1, 1)
            lift = self.base[1] - height           # positive = hands raised
            gas = clamp((lift - .025) / .14, 0, 1)
            brake = clamp((-lift - .035) / .12, 0, 1)

        if keys[pygame.K_w] or keys[pygame.K_UP]:
            gas = 1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            gas, brake = 0.0, 1.0
        key_dir = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (
            keys[pygame.K_a] or keys[pygame.K_LEFT])
        if key_dir:
            steer = key_dir

        # Pedals ramp like real ones: brake bites faster than gas
        self.gas += (gas - self.gas) * min(1, dt * 6)
        self.brake += (brake - self.brake) * min(1, dt * 12)
        self.steer += (steer - self.steer) * min(1, dt * 8)

        v = self.speed                             # km/h
        accel = self.gas * 30 * max(0, 1 - (v / 180) ** 2) * (self.fuel > 0)
        accel -= self.brake * 75 + 2 + .00035 * v * v
        self.speed = max(0.0, v + accel * dt)

        metres = self.speed / 3.6 * dt
        old_km = int(self.dist // 1000)
        self.dist += metres
        self.curve += (math.sin(self.dist / 230) * .00045 - self.curve) * min(1, dt)
        grip = min(1, self.speed / 40)
        self.x += self.steer * 6.5 * grip * dt
        self.x -= self.curve * self.speed * grip * 30 * dt   # cornering drift
        if abs(self.x) > 5.0 and self.speed > 25:  # kerb scrapes slow you down
            self.speed = max(25, self.speed - 45 * dt)
        self.x = clamp(self.x, -6.0, 6.0)

        self.fuel = max(0, self.fuel - (.25 + self.gas * 1.1) * dt)
        if int(self.dist // 1000) > old_km:        # checkpoint
            self.fuel = min(100, self.fuel + 40)
            self.score += 500

        self.spawn -= metres
        if self.spawn <= 0:
            self.spawn = random.uniform(28, 50)
            lane = random.choice(LANES)
            self.traffic.append({"x": lane, "z": self.dist + 190, "lane": lane,
                                 "v": random.uniform(35, 65), "passed": False, "kind": random.choice(["sedan", "suv"]),
                                 "color": random.choice([(190, 40, 40), (225, 225, 230),
                                     (40, 80, 160), (240, 185, 30), (70, 75, 80)])})

        self.flash = max(0, self.flash - dt)
        for c in self.traffic[:]:
            c["z"] += c["v"] / 3.6 * dt
            gap = c["z"] - self.dist
            if abs(gap) < 3.8 and abs(c["x"] - self.x) < 1.85 and not self.flash:
                self.health -= 34
                self.flash = 1.5
                self.speed *= .35
                c["v"] += 30
            if gap < -4 and not c["passed"]:
                c["passed"] = True
                self.score += 100
            if gap < -7 or gap > 260:
                self.traffic.remove(c)

        if self.health <= 0:
            self.over = "CAR WRECKED"
        elif self.fuel <= 0 and self.speed < 1:
            self.over = "OUT OF FUEL"

    def draw(self):
        cam_x = self.x * .8
        draw_world(self.dist, cam_x, self.curve)
        cars = [(c["z"] - self.dist + CAM_BACK, c["x"], c["color"], False, c["kind"])
                for c in self.traffic]
        cars.append((CAM_BACK, self.x, (25, 105, 225), self.brake > .1, "sport"))
        for dz, x, color, braking, kind in sorted(cars, reverse=True):
            if dz > 3:
                draw_car(x, dz, cam_x, self.curve, color, braking, kind)

        wheel = pygame.transform.rotate(WHEEL, -self.steer * 110)
        screen.blit(wheel, wheel.get_rect(center=(140, 625)))
        pedal(985, "BRAKE", self.brake, RED)
        pedal(1090, "GAS", self.gas, GREEN)

        box((25, 27, 32), (460, 640, 280, 105), 18)            # dashboard
        text(int(self.speed), 530, 678, WHITE, FONT_BIG)
        text("km/h", 530, 718)
        gear = "N" if self.speed < 1 else min(6, int(self.speed // 30) + 1)
        text(f"GEAR {gear}", 660, 665, YELLOW, FONT)
        for y, label, value in ((695, "FUEL", self.fuel), (720, "CAR", self.health)):
            text(label, 615, y)
            box((60, 62, 68), (640, y - 6, 85, 12), 5)
            if value > 0:
                box(GREEN if value > 33 else RED, (640, y - 6, 85*value/100, 12), 5)

        box((25, 27, 32), (20, 18, 300, 66), 12)
        text(f"SCORE {self.score}", 170, 38, WHITE, FONT)
        text(f"{self.dist/1000:.2f} km  |  checkpoint every 1 km", 170, 66)

        box((25, 27, 32), (964, 14, 222, 190), 10)             # webcam
        if self.frame is not None:
            img = cv2.cvtColor(cv2.resize(self.frame, (210, 158)), cv2.COLOR_BGR2RGB)
            screen.blit(pygame.image.frombuffer(img.tobytes(), (210, 158), "RGB"), (970, 20))
        text(self.status, 1075, 192, YELLOW)

        if self.flash > 1.2:
            box(RED, (0, 0, WIDTH, HEIGHT), 0, 14)
        if self.paused or self.over:
            box(BLACK, (350, 290, 500, 160), 18)
            text(self.over or "PAUSED", 600, 345, YELLOW, FONT_BIG)
            text("R to restart" if self.over else "P to resume", 600, 405, WHITE, FONT)


def main():
    game = Game()
    running = True
    try:
        while running:
            dt = min(clock.tick(FPS) / 1000, .1)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        running = False
                    elif e.key == pygame.K_p:
                        game.paused = not game.paused
                    elif e.key == pygame.K_r and game.over:
                        game = Game()
                    elif e.key == pygame.K_SPACE:
                        game.base = None
                    elif e.key == pygame.K_g:
                        game.hand_on, game.base = not game.hand_on, None
            game.update(dt, pygame.key.get_pressed())
            game.draw()
            pygame.display.flip()
    finally:
        if cap is not None:
            cap.release()
        hands.close()
        pygame.quit()


if __name__ == "__main__":
    main()
