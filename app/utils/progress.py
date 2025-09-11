# app/utils/progress.py
"""
Lightweight text progress bar (no external deps).
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass


@dataclass
class ProgressBar:
    total: int
    width: int = 40
    desc: str = ""
    enable: bool = True

    def __post_init__(self):
        self._start = time.time()
        self._count = 0
        if self.enable and self.total > 0:
            self._render()

    def update(self, n: int = 1):
        if not self.enable or self.total <= 0:
            return
        self._count += n
        if self._count > self.total:
            self._count = self.total
        self._render()

    def close(self):
        if not self.enable or self.total <= 0:
            return
        self._count = self.total
        self._render(final=True)
        sys.stderr.write("\n")
        sys.stderr.flush()

    def _render(self, final: bool = False):
        pct = 0.0 if self.total == 0 else self._count / self.total
        filled = int(self.width * pct)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.time() - self._start
        msg = f"\r{self.desc} [{bar}] {self._count}/{self.total} ({pct*100:5.1f}%) {elapsed:6.1f}s"
        sys.stderr.write(msg)
        if final:
            sys.stderr.write("\n")
        sys.stderr.flush()
