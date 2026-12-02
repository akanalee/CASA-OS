"""Hardware-in-the-loop study of CASA-OS with the remotely operated photometric instrument Claude-Light
(Supplementary Table 14); without --go, an offline stand-in replaces the instrument."""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [11111, 22222, 33333, 44444, 55555, 66666, 77777, 88888, 99999, 10101]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--go", action="store_true", help="use the physical instrument (default: offline stand-in)"
    )
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--experiments", type=int, default=12, help="experiments per campaign")
    ap.add_argument(
        "--seconds-per-minute",
        type=float,
        default=60.0,
        help="wall-clock seconds per laboratory minute (60: real time)",
    )
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "hil"))
    a = ap.parse_args()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    env.pop("INSTRUMENT_EXECUTION_DEVIATION", None)
    for seed in a.seeds:
        out = os.path.join(a.out, "seed%d" % seed)
        os.makedirs(out, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "laboratories.hil.campaign",
            "--seed",
            str(seed),
            "--n",
            str(a.experiments),
            "--seconds-per-minute",
            repr(a.seconds_per_minute),
            "--out",
            out,
            "--wire",
            os.path.join(out, "wire.jsonl"),
        ]
        if a.go:
            cmd.append("--go")
        rc = subprocess.call(cmd, env=env, cwd=ROOT)
        print("seed %d  %s" % (seed, "done" if rc == 0 else "failed"), flush=True)


if __name__ == "__main__":
    main()
