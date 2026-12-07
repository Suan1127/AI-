"""Collect labelled test images. Keys (window or terminal): r rock, p paper, s scissors, n no hand, q quit.
Each key press saves one raw 640x480 frame to data/<label>/."""
import argparse
import os
import time

import cv2

from keys import Keys

KEYS = {ord("r"): "rock", ord("p"): "paper", ord("s"): "scissors", ord("n"): "none"}

a = argparse.ArgumentParser(description=__doc__)
a.add_argument("--out", default="data")
a.add_argument("--camera", type=int, default=0)
o = a.parse_args()
count = {}
for name in KEYS.values():
    os.makedirs(os.path.join(o.out, name), exist_ok=True)
    count[name] = len(os.listdir(os.path.join(o.out, name)))
cap = cv2.VideoCapture(o.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # measured 15 fps at 320x240 and 640x480 alike
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
keys = Keys()
keys.__enter__()
while True:
    ok, frame = cap.read()
    if not ok:
        print("camera read failed")
        break
    view = cv2.resize(frame, (640, 480))
    cv2.putText(view, "  ".join(f"{k}:{v}" for k, v in count.items()), (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("collect (r/p/s/n, q)", view)
    k = keys.get("collect (r/p/s/n, q)")
    if k == ord("q"):
        break
    if k in KEYS:
        name = KEYS[k]
        cv2.imwrite(os.path.join(o.out, name, f"{time.time_ns()}.png"), frame)
        count[name] += 1
        print(count, flush=True)
keys.__exit__()
cap.release()
cv2.destroyAllWindows()
print(count)