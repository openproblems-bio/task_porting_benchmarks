"""Tiny PASS/WARN/FAIL framework for structure checks (see SKILL.md section 4).

    from checklib import Checker
    c = Checker()
    c.group("processor")
    c.check(ok, "message")            # FAIL if not ok
    c.check(ok, "message", warn=True)  # WARN if not ok
    c.info("n cells 300")             # context line, never a GT value or score
    sys.exit(c.done())                # prints RESULT, returns 1 on any FAIL

One line per check, grouped by the component that would break; print structure only.
"""
import sys


class Checker:
    def __init__(self, stream=sys.stdout):
        self.fails = 0
        self.warns = 0
        self._group = "general"
        self._stream = stream

    def group(self, name):
        self._group = name

    def check(self, ok, msg, warn=False):
        ok = bool(ok)
        status = "PASS" if ok else ("WARN" if warn else "FAIL")
        if not ok:
            if warn:
                self.warns += 1
            else:
                self.fails += 1
        print(f"[{status}] {self._group}: {msg}", file=self._stream, flush=True)
        return ok

    def info(self, msg):
        print(f"       {msg}", file=self._stream, flush=True)

    def done(self):
        result = "FAIL" if self.fails else "OK"
        print(f"RESULT: {result} ({self.fails} FAIL, {self.warns} WARN)", file=self._stream, flush=True)
        return 1 if self.fails else 0
