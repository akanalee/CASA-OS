"""Verification of execution logs against the laboratory specification (Supplementary Note 4.4); by default,
the logs of the ten CASA-OS campaigns of the hardware-in-the-loop study."""

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SDLS = ["suzuki", "buchwald", "perovskite", "hil"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="*", help="execution logs (run.jsonl)")
    ap.add_argument("--sdl", default="hil", choices=SDLS)
    a = ap.parse_args()
    import laboratories.hil
    from laboratories.common.fleet import load_platform
    from casa_os.verify import read_log, verify_log

    logs = a.logs or sorted(
        glob.glob(os.path.join(ROOT, "data", "hardware_in_the_loop", "execution_logs", "casa_os_*.jsonl"))
    )
    platform = load_platform(a.sdl)
    n_pass = 0
    for path in logs:
        r = verify_log(read_log(path), platform)
        ok = all(r["passed"].values())
        n_pass += ok
        print("%-28s %s" % (os.path.basename(path), "passed" if ok else "failed"))
        if not ok:
            print(json.dumps(r["failed"], indent=1))
        t = r["timing"]
        if t.get("operations"):
            print(
                "    %d operations; start - released start: mean %+.3f, max %+.3f min; "
                "completion - released completion: mean %+.3f, max %+.3f min"
                % (
                    t["operations"],
                    t["start_minus_released_mean_min"],
                    t["start_minus_released_max_min"],
                    t["completion_minus_released_mean_min"],
                    t["completion_minus_released_max_min"],
                )
            )
    print("%d of %d logs passed all checks" % (n_pass, len(logs)))


if __name__ == "__main__":
    main()
