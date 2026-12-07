"""Model loading, confidence-based model selection, command filter, conveyor simulation."""
import os
import time
from collections import namedtuple

import cv2
import numpy as np

LABELS = ("scissors", "rock", "paper")          # output order of the course models
COMMANDS = {"paper": "START", "rock": "STOP", "scissors": "SLOW"}
SPEED = {"START": 240.0, "SLOW": 70.0, "STOP": 0.0}   # pixels per second

MODEL_DIR = os.environ.get("RPS_MODEL_DIR", os.path.expanduser("~/camera_test"))
MODEL_FILES = {
    "original": "RPS_PreTrained_DenseNet.tflite",
    "pruned": "RPS_PreTrained_DenseNet_Pruning.tflite",
    "quant": "RPS_PreTrained_DenseNet_Pruned_Quant.tflite",
}

# label is None when the result must not change the command
Result = namedtuple("Result", "label conf model fallback ms")


class Model:
    def __init__(self, name, threads=1, color="rgb"):
        import tflite_runtime.interpreter as tflite
        self.name, self.color = name, color
        self.path = os.path.join(MODEL_DIR, MODEL_FILES[name])
        self.it = tflite.Interpreter(model_path=self.path, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.size = (int(self.inp["shape"][2]), int(self.inp["shape"][1]))
        self.probs(np.zeros((240, 320, 3), np.uint8))   # warm-up

    def probs(self, frame_bgr):
        img = frame_bgr if self.color == "bgr" else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.size)                # 0-255: scaling is inside the model
        self.it.set_tensor(self.inp["index"], img[None].astype(self.inp["dtype"]))
        self.it.invoke()
        return self.it.get_tensor(self.out["index"])[0].copy()


class SingleSelector:
    """One model; below the threshold the result is rejected."""
    def __init__(self, model, threshold=0.0):
        self.model, self.threshold = model, threshold

    def __call__(self, frame):
        t = time.perf_counter()
        p = self.model.probs(frame)
        k = int(np.argmax(p))
        ok = p[k] >= self.threshold
        return Result(LABELS[k] if ok else None, float(p[k]), self.model.name, False,
                      (time.perf_counter() - t) * 1e3)


class DynamicSelector:
    """Fast model first; below fast_thr re-infer with the full model; below full_thr reject."""
    def __init__(self, fast, full, fast_thr=0.9, full_thr=0.8):
        self.fast, self.full = fast, full
        self.fast_thr, self.full_thr = fast_thr, full_thr

    def __call__(self, frame):
        t = time.perf_counter()
        p = self.fast.probs(frame)
        k = int(np.argmax(p))
        if p[k] >= self.fast_thr:
            return Result(LABELS[k], float(p[k]), self.fast.name, False,
                          (time.perf_counter() - t) * 1e3)
        p = self.full.probs(frame)
        k = int(np.argmax(p))
        ok = p[k] >= self.full_thr
        return Result(LABELS[k] if ok else None, float(p[k]), self.full.name, True,
                      (time.perf_counter() - t) * 1e3)


class CommandFilter:
    """Change the command only after `need` consecutive identical accepted labels."""
    def __init__(self, need=5, initial="STOP"):
        self.need, self.command = need, initial
        self._label, self.count = None, 0

    def update(self, label):
        """Return True when the command changed."""
        if label is None:
            self._label, self.count = None, 0
            return False
        self.count = self.count + 1 if label == self._label else 1
        self._label = label
        new = COMMANDS[label]
        if self.count >= self.need and new != self.command:
            self.command = new
            return True
        return False


class Conveyor:
    def __init__(self):
        self.offset = 0.0

    def step(self, command, dt):
        self.offset += SPEED[command] * dt


def build_selector(mode, threads=None, color="rgb", fast_thr=0.9, full_thr=0.8):
    threads = {"original": 3, "pruned": 3, "quant": 2, **(threads or {})}   # fastest stable, see results/latency.csv
    if mode == "dynamic":
        return DynamicSelector(Model("quant", threads["quant"], color),
                               Model("original", threads["original"], color), fast_thr, full_thr)
    return SingleSelector(Model(mode, threads[mode], color), full_thr)