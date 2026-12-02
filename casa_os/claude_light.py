"""Client of the remotely operated photometric instrument Claude-Light."""

import json
import time
import urllib.parse
import urllib.request


class ClaudeLightEndpoint:

    def __init__(self, timeout=25.0):
        self.timeout = timeout
        self.calls = []
        self._last = 0.0

    def __call__(self, op):
        gap = 1.0 - (time.time() - self._last)
        if gap > 0:
            time.sleep(gap)
        (r, g, b) = op["rgb"]
        q = urllib.parse.urlencode({"R": r, "G": g, "B": b})
        req = urllib.request.Request(
            "https://claude-light.cheme.cmu.edu/api?" + q,
            headers={"User-Agent": "CASA-OS-HIL/1.0 (research; scheduling systems study)"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            ok = True
        except Exception:
            (payload, ok) = (None, False)
        t1 = time.time()
        self._last = t1
        self.calls.append((op["id"], t0, t1, t1 - t0, ok))
        if not ok:
            return False
        return payload
