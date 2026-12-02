"""The instruments of the hardware-in-the-loop SDL served as SiLA 2 servers, for orchestrators that run
as clients in their own environment."""

from __future__ import annotations
import argparse
import io
import json
import os
import signal
import time
from laboratories.common.device import CampaignClock
from laboratories.common.fleet import InstrumentFleet
from laboratories.hil.campaign import attach_transducer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-scale", type=float, default=60.0)
    ap.add_argument("--endpoints", default="instruments.json")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--wire", default=None)
    args = ap.parse_args()
    clock = CampaignClock(time_scale=args.time_scale)
    (transducer, kind, wire) = attach_transducer(
        offline=not args.go, seed=args.seed, wire_path=args.wire, clock=clock
    )
    print("photometer: %s" % kind, flush=True)
    print("calibration: %d points" % len(transducer.cal), flush=True)
    from laboratories.hil import chemistry as chem
    ledger = chem.SampleLedger()
    fleet = InstrumentFleet("hil", clock, ledger=ledger, seed_salt=str(args.seed))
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
        "case": "hil",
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
        "%d instruments up, %g s per laboratory minute; address book at %s"
        % (len(book["instruments"]), args.time_scale, os.path.abspath(args.endpoints)),
        flush=True,
    )
    stop = {"now": False}

    def _bye(*_a):
        stop["now"] = True

    signal.signal(signal.SIGINT, _bye)
    signal.signal(signal.SIGTERM, _bye)
    try:
        while not stop["now"]:
            time.sleep(0.5)
    finally:
        if wire is not None:
            wire.close()
        fleet.stop()
    print("stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
