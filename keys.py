"""Key input from the OpenCV window or from the terminal that started the program (for SSH use)."""
import os
import select
import sys

import cv2


# same physical keys while the Korean input mode is on
HANGUL = {"\u3142": "q", "\u3131": "r", "\u3154": "p", "\u3134": "s", "\u315c": "n"}


class Keys:
    def __init__(self):
        self.old, self.queue = None, []

    def __enter__(self):
        if sys.stdin.isatty():
            import termios
            import tty
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)          # single keys without Enter; Ctrl+C still works
        return self

    def __exit__(self, *_):
        if self.old is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def get(self, window=None):
        """Return the pressed key code, or -1. Esc and closing `window` count as q."""
        k = -1
        if window:
            k = cv2.waitKey(1)
            try:
                closed = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:
                closed = True
            if closed:
                return ord("q")
        if k == -1 and self.old is not None:
            if select.select([self.fd], [], [], 0)[0]:
                text = os.read(self.fd, 64).decode(errors="ignore")
                if text == "\x1b" or not text.startswith("\x1b"):     # skip arrow keys etc.
                    self.queue += [ord(HANGUL.get(c, c)) for c in text]
            if self.queue:
                k = self.queue.pop(0)
        if k == -1:
            return -1
        k &= 0xFF
        return ord("q") if k == 27 else k
