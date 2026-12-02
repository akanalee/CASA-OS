"""The instruments of an emulated SDL served as SiLA 2 servers, for orchestrators that run as clients
in their own environment."""

from __future__ import annotations
import argparse
import io
import json
import os
import signal
import sys
import threading
import time
from laboratories.common.device import CampaignClock
from laboratories.common.fleet import InstrumentFleet


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", choices=("suzuki", "buchwald", "perovskite"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-scale", type=float, default=60.0)
    ap.add_argument("--endpoints", default="instruments.json")
    args = ap.parse_args()
    clock = CampaignClock(time_scale=args.time_scale)
    chem = __import__("laboratories.%s.chemistry" % args.case, fromlist=["x"])
    ledger = chem.SampleLedger()
    fleet = InstrumentFleet(args.case, clock, ledger=ledger, seed_salt=str(args.seed))
    cert_dir = os.path.abspath(args.endpoints) + ".certs"
    if not os.path.isdir(cert_dir):
        os.makedirs(cert_dir)
    cert_paths = {}
    for unit, (_h, _p, cert) in sorted(fleet.endpoints().items()):
        path = os.path.join(cert_dir, "%s.pem" % unit)
        with io.open(path, "wb") as fh:
            fh.write(cert if isinstance(cert, bytes) else bytes(cert or b""))
        cert_paths[unit] = path
    book = {
        "case": args.case,
        "seed": int(args.seed),
        "time_scale": float(args.time_scale),
        "started_at": time.time(),
        "clock_t0": clock.t0,
        "sequence": fleet.platform["sequence"],
        "stages": fleet.platform["stages"],
        "machine_stage": fleet.platform["machine_stage"],
        "tmax": fleet.platform["tmax"],
        "availability": fleet.platform["availability"],
        "instruments": {
            unit: {
                "host": host,
                "port": port,
                "cert_path": cert_paths[unit],
                "instrument_class": fleet.devices[unit].instrument_class,
                "stage": fleet.platform["machine_stage"][unit],
            }
            for (unit, (host, port, _cert)) in sorted(fleet.endpoints().items())
        },
    }
    tmp = args.endpoints + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as fh:
        json.dump(book, fh, indent=2, sort_keys=True)
    os.replace(tmp, args.endpoints)
    print(
        "%d instruments of %s served, %g s per laboratory minute"
        % (len(book["instruments"]), args.case, args.time_scale)
    )
    print("address book: %s" % os.path.abspath(args.endpoints))
    sys.stdout.flush()
    stop = threading.Event()

    def _bye(*_a):
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _bye)
        except (ValueError, OSError):
            pass
    try:
        while not stop.wait(1.0):
            pass
    finally:
        try:
            os.remove(args.endpoints)
        except OSError:
            pass
        fleet.stop()
        print("instruments stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
