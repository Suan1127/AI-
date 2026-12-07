"""Logic tests without camera or model files: python test_engine.py"""
import numpy as np

from engine import CommandFilter, Conveyor, DynamicSelector


class Fake:
    def __init__(self, name, p):
        self.name, self.p, self.calls = name, np.array(p), 0

    def probs(self, _):
        self.calls += 1
        return self.p


# confident fast result: full model is not called
full = Fake("original", [0, 1, 0])
r = DynamicSelector(Fake("quant", [.02, .03, .95]), full, .9, .8)(None)
assert (r.label, r.model, r.fallback, full.calls) == ("paper", "quant", False, 0)
# low fast confidence: full model decides
full = Fake("original", [.05, .9, .05])
r = DynamicSelector(Fake("quant", [.3, .3, .4]), full, .9, .8)(None)
assert (r.label, r.model, r.fallback, full.calls) == ("rock", "original", True, 1)
# both low: rejected
r = DynamicSelector(Fake("quant", [.3, .3, .4]), Fake("original", [.5, .3, .2]), .9, .8)(None)
assert r.label is None and r.fallback

f = CommandFilter(need=3)
assert f.command == "STOP"
assert [f.update(x) for x in ("paper", "paper", "rock", "paper", "paper", None, "paper", "paper")] == [False] * 8
assert f.command == "STOP"                      # glitches and rejects reset the streak
assert f.update("paper") and f.command == "START"
assert [f.update("scissors") for _ in range(3)] == [False, False, True] and f.command == "SLOW"
assert [f.update("rock") for _ in range(3)][-1] and f.command == "STOP"

c = Conveyor()
c.step("STOP", 1); assert c.offset == 0
c.step("SLOW", 1); slow = c.offset
c.step("START", 1); assert c.offset - slow > slow > 0
print("all tests passed")