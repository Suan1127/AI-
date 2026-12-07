"""Live demo: camera + gesture + virtual conveyor on one screen.
Keys (demo window or the terminal): q quit, 1 original, 2 pruned, 3 quant, 4 dynamic"""
import argparse
import time
from collections import deque

import cv2
import numpy as np

from engine import SPEED, CommandFilter, Conveyor, build_selector
from keys import Keys

W, H = 800, 480
STATE_COLOR = {"START": (80, 200, 80), "SLOW": (0, 190, 240), "STOP": (70, 70, 230)}
MODES = {ord("1"): "original", ord("2"): "pruned", ord("3"): "quant", ord("4"): "dynamic"}


def put(img, text, xy, scale=0.6, color=(235, 235, 235), th=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw(frame, r, filt, belt, mode, fps, fb_rate):
    ui = np.full((H, W, 3), 32, np.uint8)
    ui[20:320, 20:420] = cv2.resize(frame, (400, 300))
    c = STATE_COLOR[filt.command]
    x = 445
    put(ui, f"Mode: {mode}", (x, 42))
    put(ui, f"Gesture: {r.label or 'uncertain'}", (x, 80), 0.75, (255, 255, 255), 2)
    put(ui, f"Confidence: {r.conf * 100:5.1f}%", (x, 112))
    cv2.rectangle(ui, (x, 122), (x + 320, 136), (80, 80, 80), -1)
    cv2.rectangle(ui, (x, 122), (x + int(320 * r.conf), 136), (220, 170, 60), -1)
    put(ui, f"Used: {r.model}{' (re-inferred)' if r.fallback else ''}", (x, 166))
    put(ui, f"Inference: {r.ms:5.1f} ms   FPS: {fps:4.1f}", (x, 194))
    put(ui, f"Re-inference rate: {fb_rate * 100:4.1f}%", (x, 222))
    put(ui, f"Hold: {min(filt.count, filt.need)}/{filt.need}", (x, 250))
    cv2.rectangle(ui, (x, 265), (x + 320, 320), c, -1)
    put(ui, f"CONVEYOR: {filt.command}", (x + 15, 302), 0.9, (20, 20, 20), 2)
    # belt
    cv2.rectangle(ui, (20, 420), (W - 20, 445), (95, 95, 95), -1)
    for i in range(-1, 20):
        sx = int(20 + i * 40 + belt.offset % 40)
        if 20 <= sx <= W - 30:
            cv2.line(ui, (sx, 420), (sx + 10, 445), (55, 55, 55), 3)
    for i in range(4):
        bx = int((belt.offset + i * 190) % 760) + 20
        cv2.rectangle(ui, (bx, 365), (bx + 55, 419), (70, 140, 200), -1)
        cv2.rectangle(ui, (bx, 365), (bx + 55, 419), (40, 90, 140), 2)
    put(ui, f"belt speed {SPEED[filt.command]:.0f} px/s   simulation only", (20, 470), 0.45, (170, 170, 170))
    return ui


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--mode", default="dynamic", choices=["original", "pruned", "quant", "dynamic"])
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--color", default="rgb", choices=["rgb", "bgr"])
    a.add_argument("--fast-thr", type=float, default=0.9)
    a.add_argument("--full-thr", type=float, default=0.8)
    a.add_argument("--need", type=int, default=5, help="consecutive results before a command changes")
    a.add_argument("--headless", action="store_true")
    a.add_argument("--seconds", type=float, default=0, help="stop after this time (0: until q)")
    a.add_argument("--shot", help="save the last screen to this file")
    o = a.parse_args()

    def make(m):
        return build_selector(m, color=o.color, fast_thr=o.fast_thr, full_thr=o.full_thr)

    mode, sel = o.mode, make(o.mode)
    filt, belt = CommandFilter(o.need), Conveyor()
    cap = cv2.VideoCapture(o.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # measured 15 fps at 320x240 and 640x480 alike
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"camera {o.camera} could not be opened")
    start = last = time.perf_counter()
    dts, fbs, ms, n, ui = deque(maxlen=30), deque(maxlen=100), [], 0, None
    keys = Keys()
    keys.__enter__()
    print("keys: 1 original  2 pruned  3 quant  4 dynamic  q quit", flush=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera read failed")
                break
            r = sel(frame)
            now = time.perf_counter()
            dt, last = now - last, now
            dts.append(dt); fbs.append(r.fallback); ms.append(r.ms); n += 1
            if filt.update(r.label):
                print(f"{now - start:7.2f}s {r.label} ({r.conf:.2f}, {r.model}) -> {filt.command}", flush=True)
            belt.step(filt.command, dt)
            ui = draw(frame, r, filt, belt, mode, len(dts) / sum(dts), sum(fbs) / len(fbs))
            if not o.headless:
                cv2.imshow("RPS conveyor", ui)
            k = keys.get(None if o.headless else "RPS conveyor")
            if k == ord("q"):
                break
            if k in MODES and MODES[k] != mode:
                mode = MODES[k]
                sel = make(mode)
                print(f"mode -> {mode}", flush=True)
                fbs.clear(); dts.clear(); last = time.perf_counter()
            if o.seconds and now - start >= o.seconds:
                break
    finally:
        keys.__exit__()
        cap.release()
        if not o.headless:
            cv2.destroyAllWindows()
    if n:
        print(f"mode={mode} frames={n} fps={n / (last - start):.1f} infer_mean={np.mean(ms):.1f}ms "
              f"re-infer(last {len(fbs)})={np.mean(fbs) if fbs else 0:.2f}")
    if o.shot and ui is not None:
        cv2.imwrite(o.shot, ui)


if __name__ == "__main__":
    main()