#!/usr/bin/env python3
"""
ROBOCOP VISION - a novelty AR HUD inspired by the 1987 film.

Uses your webcam as the "eyes". Detects faces with OpenCV, draws a green
targeting grid, locks a square onto the face, prints "FACE" bottom right and
streams data numbers down the left side. Everything tracks in real time.

Install:   pip install opencv-python numpy pillow
Run:       python robocop_vision.py
           python robocop_vision.py --font "C:/Windows/Fonts/BANKGOTH.TTF"
Quit:      press Q or ESC
"""

import argparse
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- settings
GREEN = (0, 255, 70)           # BGR for OpenCV drawing
GREEN_DIM = (0, 120, 35)
GREEN_RGB = (0, 255, 70)       # RGB for PIL drawing
GREEN_DIM_RGB = (0, 140, 40)

CAM_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
DETECT_SCALE = 0.5             # detect on a smaller frame for speed
SMOOTHING = 0.35               # 0..1, higher = snappier tracking
LOCK_TIME = 0.45               # seconds for the lock-on animation
LOSS_GRACE = 0.6               # seconds to hold the box after losing the face
GRID_STEP = 60                 # background grid spacing in pixels

FONT_CANDIDATES = [
    # Bank Gothic is a commercial font; if you own it, one of these will hit.
    "BankGothic Md BT.ttf", "BANKGOTH.TTF", "BankGothic-Medium.ttf",
    "bankgothic.ttf", "Bank Gothic Medium.ttf",
    # Free look-alikes as fallbacks.
    "Orbitron-Bold.ttf", "Orbitron.ttf", "ShareTechMono-Regular.ttf",
    "DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf", "Arial.ttf", "arial.ttf",
]
FONT_DIRS = [
    "", "C:/Windows/Fonts", os.path.expanduser("~/Library/Fonts"),
    "/Library/Fonts", "/System/Library/Fonts/Supplemental",
    "/usr/share/fonts", "/usr/share/fonts/truetype",
    "/usr/share/fonts/truetype/dejavu", os.path.expanduser("~/.fonts"),
    os.path.expanduser("~/.local/share/fonts"),
]


# ------------------------------------------------------------------- fonts
class FontManager:
    """Finds Bank Gothic (or the closest thing installed) and caches sizes."""

    def __init__(self, user_path=None):
        self.path = self._find(user_path)
        self.cache = {}
        if self.path:
            print(f"[font] using {self.path}")
        else:
            print("[font] no TTF found, using Pillow default. "
                  "Pass --font path/to/BANKGOTH.TTF for the real look.")

    @staticmethod
    def _find(user_path):
        if user_path and os.path.isfile(user_path):
            return user_path
        for d in FONT_DIRS:
            for name in FONT_CANDIDATES:
                p = os.path.join(d, name) if d else name
                if os.path.isfile(p):
                    return p
            # one level of recursion for Linux-style font trees
            if d and os.path.isdir(d):
                for root, _, files in os.walk(d):
                    lower = {f.lower(): f for f in files}
                    for name in FONT_CANDIDATES[:5]:
                        if name.lower() in lower:
                            return os.path.join(root, lower[name.lower()])
        return None

    def get(self, size):
        if size not in self.cache:
            try:
                if self.path:
                    self.cache[size] = ImageFont.truetype(self.path, size)
                else:
                    self.cache[size] = ImageFont.load_default(size)
            except Exception:
                self.cache[size] = ImageFont.load_default()
        return self.cache[size]


# --------------------------------------------------------------- HUD pieces
def green_vision(frame):
    """Convert the camera image into a dim, green-phosphor look."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=0.85, beta=-10)
    out = np.zeros_like(frame)
    out[:, :, 1] = gray                       # green
    out[:, :, 2] = (gray * 0.08).astype(np.uint8)
    out[:, :, 0] = (gray * 0.15).astype(np.uint8)
    return out


def scanlines(img):
    img[::3, :, :] = (img[::3, :, :] * 0.72).astype(np.uint8)


def vignette_mask(w, h):
    xs = cv2.getGaussianKernel(w, w * 0.55)
    ys = cv2.getGaussianKernel(h, h * 0.55)
    m = ys @ xs.T
    m = m / m.max()
    return (0.35 + 0.65 * m).astype(np.float32)[:, :, None]


def draw_background_grid(img, t):
    h, w = img.shape[:2]
    overlay = img.copy()
    for x in range(0, w, GRID_STEP):
        cv2.line(overlay, (x, 0), (x, h), GREEN_DIM, 1)
    for y in range(0, h, GRID_STEP):
        cv2.line(overlay, (0, y), (w, y), GREEN_DIM, 1)
    cv2.addWeighted(overlay, 0.28, img, 0.72, 0, img)
    # horizontal sweep line
    sy = int((t * 0.35 % 1.0) * h)
    cv2.line(img, (0, sy), (w, sy), GREEN, 1)


def draw_frame_border(img):
    h, w = img.shape[:2]
    m, L = 24, 60
    for (cx, cy, dx, dy) in [(m, m, 1, 1), (w - m, m, -1, 1),
                             (m, h - m, 1, -1), (w - m, h - m, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * L, cy), GREEN, 2)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), GREEN, 2)
    # center crosshair
    cx, cy = w // 2, h // 2
    cv2.line(img, (cx - 14, cy), (cx - 5, cy), GREEN_DIM, 1)
    cv2.line(img, (cx + 5, cy), (cx + 14, cy), GREEN_DIM, 1)
    cv2.line(img, (cx, cy - 14), (cx, cy - 5), GREEN_DIM, 1)
    cv2.line(img, (cx, cy + 5), (cx, cy + 14), GREEN_DIM, 1)


def draw_brackets(img, x, y, w, h, color, thick=3, frac=0.22):
    L = int(min(w, h) * frac)
    x2, y2 = x + w, y + h
    for (px, py, dx, dy) in [(x, y, 1, 1), (x2, y, -1, 1),
                             (x, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (px, py), (px + dx * L, py), color, thick)
        cv2.line(img, (px, py), (px, py + dy * L), color, thick)


def draw_target_grid(img, x, y, w, h, cells=6):
    """Square grid laid over the locked face."""
    overlay = img.copy()
    for i in range(1, cells):
        gx = x + int(w * i / cells)
        gy = y + int(h * i / cells)
        cv2.line(overlay, (gx, y), (gx, y + h), GREEN, 1)
        cv2.line(overlay, (x, gy), (x + w, gy), GREEN, 1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), GREEN, 1)
    # centre reticle
    cx, cy = x + w // 2, y + h // 2
    cv2.circle(img, (cx, cy), max(4, w // 30), GREEN, 1)
    cv2.line(img, (cx - 12, cy), (cx + 12, cy), GREEN, 1)
    cv2.line(img, (cx, cy - 12), (cx, cy + 12), GREEN, 1)
    # edge ticks
    for i in range(0, cells * 2 + 1):
        tx = x + int(w * i / (cells * 2))
        ty = y + int(h * i / (cells * 2))
        tl = 8 if i % 2 == 0 else 4
        cv2.line(img, (tx, y - tl), (tx, y), GREEN, 1)
        cv2.line(img, (tx, y + h), (tx, y + h + tl), GREEN, 1)
        cv2.line(img, (x - tl, ty), (x, ty), GREEN, 1)
        cv2.line(img, (x + w, ty), (x + w + tl, ty), GREEN, 1)


class DataStream:
    """Numbers scrolling down the left edge."""

    def __init__(self, rows=22):
        self.rows = rows
        self.lines = [self._make() for _ in range(rows)]
        self.last = time.time()

    @staticmethod
    def _make():
        return f"{random.randint(0, 999999):06d} {random.randint(0, 255):02X}"

    def update(self):
        now = time.time()
        if now - self.last > 0.06:
            self.last = now
            self.lines.pop(0)
            self.lines.append(self._make())
        return self.lines


class Tracker:
    """Smooths the detected face box and runs the lock-on animation."""

    def __init__(self):
        self.box = None            # smoothed (x, y, w, h) floats
        self.lock_start = None
        self.last_seen = 0.0

    def update(self, detection, now):
        if detection is not None:
            d = np.array(detection, dtype=np.float32)
            if self.box is None:
                self.box = d
                self.lock_start = now
            else:
                # if the face jumped far, treat as a new acquisition
                if np.linalg.norm(d[:2] - self.box[:2]) > self.box[2] * 1.5:
                    self.lock_start = now
                self.box = self.box + SMOOTHING * (d - self.box)
            self.last_seen = now
        elif self.box is not None and now - self.last_seen > LOSS_GRACE:
            self.box = None
            self.lock_start = None

    @property
    def locked(self):
        return self.box is not None

    def lock_progress(self, now):
        if self.lock_start is None:
            return 0.0
        return min(1.0, (now - self.lock_start) / LOCK_TIME)


def detect_face(gray_small, cascade):
    faces = cascade.detectMultiScale(
        gray_small, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    inv = 1.0 / DETECT_SCALE
    # make the box square, centered on the face
    side = max(w, h) * 1.15 * inv
    cx, cy = (x + w / 2) * inv, (y + h / 2) * inv
    return (cx - side / 2, cy - side / 2, side, side)


def find_cascade():
    """Locate the Haar face cascade. Newer OpenCV pip builds may not bundle
    it, so fall back to a local copy, downloading it once if needed."""
    name = "haarcascade_frontalface_default.xml"
    try:
        p = os.path.join(cv2.data.haarcascades, name)
        if os.path.isfile(p):
            return p
    except Exception:
        pass
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not os.path.isfile(local):
        url = ("https://raw.githubusercontent.com/opencv/opencv/4.x/"
               "data/haarcascades/" + name)
        print(f"[cascade] not bundled with OpenCV, downloading {name} ...")
        try:
            import urllib.request
            urllib.request.urlretrieve(url, local)
        except Exception as e:
            sys.exit(f"Could not download the face model ({e}).\n"
                     f"Download it manually from:\n  {url}\n"
                     f"and save it next to this script.")
    return local


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", help="path to BANKGOTH.TTF (or any .ttf)")
    ap.add_argument("--camera", type=int, default=CAM_INDEX)
    ap.add_argument("--no-mirror", action="store_true")
    args = ap.parse_args()

    fonts = FontManager(args.font)

    cascade_path = find_cascade()
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        sys.exit(f"Could not load face cascade at {cascade_path}")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        sys.exit("Could not open webcam. Check permissions / camera index.")

    cv2.namedWindow("ROBOCOP VISION", cv2.WINDOW_NORMAL)

    tracker = Tracker()
    stream = DataStream()
    vig = None
    start = time.time()
    fps, last_t = 0.0, time.time()
    frame_i = 0
    detection = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.no_mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        now = time.time()
        t = now - start

        # --- detection (every other frame keeps things smooth on slow PCs)
        if frame_i % 2 == 0:
            small = cv2.resize(frame, None, fx=DETECT_SCALE, fy=DETECT_SCALE)
            gs = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            detection = detect_face(gs, cascade)
        frame_i += 1
        tracker.update(detection, now)

        # --- base image
        img = green_vision(frame)
        if vig is None or vig.shape[:2] != (h, w):
            vig = vignette_mask(w, h)
        img = (img * vig).astype(np.uint8)
        scanlines(img)
        draw_background_grid(img, t)
        draw_frame_border(img)

        # --- text queue (rendered in one PIL pass at the end)
        texts = []  # (text, (x, y), size, rgb, anchor)

        # --- lock-on graphics
        if tracker.locked:
            bx, by, bw, bh = tracker.box
            p = tracker.lock_progress(now)
            ease = 1 - (1 - p) ** 3
            scale = 3.0 - 2.0 * ease          # big -> 1.0
            cx, cy = bx + bw / 2, by + bh / 2
            sw, sh = bw * scale, bh * scale
            ox, oy = int(cx - sw / 2), int(cy - sh / 2)
            draw_brackets(img, ox, oy, int(sw), int(sh), GREEN, thick=3)

            if p >= 1.0:
                ix, iy, iw, ih = int(bx), int(by), int(bw), int(bh)
                draw_target_grid(img, ix, iy, iw, ih)
                # blinking lock indicator
                if int(t * 4) % 2 == 0:
                    cv2.circle(img, (ix + iw - 10, iy - 14), 4, GREEN, -1)
                texts.append(("LOCK", (ix + iw - 22, iy - 14), 18,
                              GREEN_RGB, "rm"))
                texts.append((f"X {int(cx):04d}  Y {int(cy):04d}",
                              (ix, iy + ih + 22), 18, GREEN_RGB, "lm"))
                # FACE: bottom right
                texts.append(("FACE", (w - 50, h - 60), 54, GREEN_RGB, "rb"))
            else:
                texts.append(("ACQUIRING", (w - 50, h - 60), 34,
                              GREEN_DIM_RGB, "rb"))
        else:
            texts.append(("SCANNING", (w - 50, h - 60), 34,
                          GREEN_DIM_RGB, "rb"))

        # --- left data column
        lines = stream.update()
        top = 80
        step = (h - 2 * top) / stream.rows
        for i, ln in enumerate(lines):
            fade = 0.35 + 0.65 * (i / stream.rows)
            col = tuple(int(c * fade) for c in GREEN_RGB)
            texts.append((ln, (40, int(top + i * step)), 16, col, "lt"))

        # --- header / footer
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - last_t))
        last_t = now
        texts.append(("OCP  VISUAL SYSTEM  v1.0", (40, 30), 20,
                      GREEN_RGB, "lt"))
        texts.append((f"{fps:4.1f} FPS", (w - 40, 30), 18, GREEN_RGB, "rt"))
        texts.append(("DIRECTIVES: 1 SERVE THE PUBLIC TRUST  "
                      "2 PROTECT THE INNOCENT  3 UPHOLD THE LAW",
                      (40, h - 40), 14, GREEN_DIM_RGB, "lb"))

        # --- PIL text pass
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for text, xy, size, rgb, anchor in texts:
            draw.text(xy, text, font=fonts.get(size), fill=rgb, anchor=anchor)
        img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

        cv2.imshow("ROBOCOP VISION", img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
