"""Latency / memory / accuracy of the three models and the dynamic mode.
  python benchmark.py                 latency by thread count, load memory
  python benchmark.py --data data     also accuracy on data/{rock,paper,scissors,none}/*.png"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import time

import cv2
import numpy as np

from engine import LABELS, MODEL_DIR, MODEL_FILES, Model

RSS = ("import sys;from engine import build_selector;"
       "r=lambda:int([l for l in open('/proc/self/status') if l.startswith('VmRSS')][0].split()[1])/1024;"
       "import tflite_runtime.interpreter;b=r();s=build_selector(sys.argv[1]);print(r()-b)")


def vc(*args):
    return subprocess.run(["vcgencmd", *args], capture_output=True, text=True).stdout.strip().split("=")[-1]


def cool_down(limit, timeout=180):
    """Wait until the SoC is below `limit` C so that configurations start from similar conditions."""
    end = time.time() + timeout
    while float(vc("measure_temp").split("'")[0]) > limit and time.time() < end:
        time.sleep(2)
    return vc("measure_temp").split("'")[0]


def latency(model, frame, runs):
    t = []
    for _ in range(runs + 20):
        a = time.perf_counter()
        model.probs(frame)
        t.append((time.perf_counter() - a) * 1e3)
    return np.array(t[20:])


def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def show(title, rows):
    print(f"\n## {title}\n| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r.values()) + " |")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--runs", type=int, default=300)
    a.add_argument("--data")
    a.add_argument("--cool", type=float, default=65, help="start each latency run below this temperature (C)")
    a.add_argument("--full-thr", type=float, default=0.8)
    a.add_argument("--out", default="results")
    o = a.parse_args()
    os.makedirs(o.out, exist_ok=True)
    frame = np.random.default_rng(0).integers(0, 255, (240, 320, 3), np.uint8)

    rows = []
    for name in MODEL_FILES:
        size = os.path.getsize(os.path.join(MODEL_DIR, MODEL_FILES[name])) / 1e6
        for th in (1, 2, 3, 4):
            m = Model(name, th)
            t0 = cool_down(o.cool)
            t = latency(m, frame, o.runs)
            # bits 0-3: under-voltage / capped / throttled / soft temperature limit right now
            now = int(vc("get_throttled"), 16) & 0xF
            t1 = vc("measure_temp").split("'")[0]
            rows.append(dict(model=name, size_MB=f"{size:.1f}", threads=th, mean_ms=f"{t.mean():.2f}",
                             p50_ms=f"{np.median(t):.2f}", p95_ms=f"{np.percentile(t, 95):.2f}",
                             max_ms=f"{t.max():.2f}", over_20ms=int((t > 20).sum()),
                             temp_C=f"{t0}->{t1}", throttled_now=hex(now)))
    show("Latency", rows)
    save(f"{o.out}/latency.csv", rows)

    rows = []
    for mode in [*MODEL_FILES, "dynamic"]:
        mb = subprocess.run([sys.executable, "-c", RSS, mode], capture_output=True, text=True, check=True).stdout
        rows.append(dict(mode=mode, added_RSS_MB=f"{float(mb):.1f}"))
    show("Memory added by loading", rows)
    save(f"{o.out}/memory.csv", rows)

    if not o.data:
        print("\nNo --data: accuracy not measured.")
        return
    imgs, y = [], []
    for lab in (*LABELS, "none"):
        for p in sorted(glob.glob(os.path.join(o.data, lab, "*.png"))):
            imgs.append(cv2.imread(p))
            y.append(LABELS.index(lab) if lab in LABELS else -1)
    y = np.array(y)
    hand = y >= 0
    if not hand.any():
        raise SystemExit("no labelled hand images found")
    print(f"\nimages: hand={hand.sum()} none={(~hand).sum()}")
    rows, P, T = [], {}, {}
    for color in ("rgb", "bgr"):
        for name in MODEL_FILES:
            m = Model(name, 2 if name == "quant" else 3, color)
            ps, ts = [], []
            for im in imgs:
                t = time.perf_counter()
                ps.append(m.probs(im))
                ts.append((time.perf_counter() - t) * 1e3)
            P[color, name], T[color, name] = np.array(ps), np.array(ts)
            rows.append(dict(color=color, model=name,
                             accuracy=f"{(P[color, name].argmax(1) == y)[hand].mean():.3f}",
                             mean_ms=f"{np.mean(ts):.2f}"))
    show("Accuracy (hand images, no threshold)", rows)
    save(f"{o.out}/accuracy.csv", rows)

    # command outcome: a hand image is right if accepted with the right label; a none image if rejected
    def outcome(pred, acc):
        d = dict(correct=f"{(acc & (pred == y))[hand].mean():.3f}", wrong=f"{(acc & (pred != y))[hand].mean():.3f}",
                 rejected=f"{(~acc)[hand].mean():.3f}")
        d["none_accepted"] = f"{acc[~hand].mean():.3f}" if (~hand).any() else "n/a"
        return d

    rows = []
    for color in ("rgb", "bgr"):
        for name in MODEL_FILES:
            p = P[color, name]
            rows.append(dict(color=color, mode=name, fast_thr="-", **outcome(p.argmax(1), p.max(1) >= o.full_thr),
                             reinfer="-", mean_ms=f"{T[color, name].mean():.2f}"))
        f, g = P[color, "quant"], P[color, "original"]
        for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
            fb = f.max(1) < thr
            pred = np.where(fb, g.argmax(1), f.argmax(1))
            acc = ~fb | (g.max(1) >= o.full_thr)
            ms = T[color, "quant"] + fb * T[color, "original"]
            rows.append(dict(color=color, mode="dynamic", fast_thr=thr, **outcome(pred, acc),
                             reinfer=f"{fb.mean():.3f}", mean_ms=f"{ms.mean():.2f}"))
    show(f"Command outcome per frame (full_thr={o.full_thr})", rows)
    save(f"{o.out}/commands.csv", rows)


if __name__ == "__main__":
    main()