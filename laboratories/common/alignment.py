"""Alignment of the CASA-OS clock with the laboratory clock."""

from __future__ import annotations


def check_clock_alignment(os_clock, lab_clock, tol_seconds: float = 2.0):
    a = float(os_clock.now_minutes())
    b = float(lab_clock.minute())
    drift_s = (a - b) * 60.0
    return (drift_s, abs(drift_s) <= tol_seconds)
