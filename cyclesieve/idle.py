"""Waits for a quiet machine before timing, and records whether it got one."""

from __future__ import annotations

import os
import subprocess
import time

LOAD_THRESHOLD = 2.0
POLL_SECONDS = 120
MAX_WAIT_SECONDS = 3600


def on_ac_power() -> bool | None:
    """True or False on machines with a battery report (macOS pmset), None elsewhere."""
    try:
        report = subprocess.run(["pmset", "-g", "batt"], check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    if "AC Power" in report:
        return True
    if "Battery Power" in report:
        return False
    return None


def wait_for_idle(log, threshold: float = LOAD_THRESHOLD, poll_seconds: float = POLL_SECONDS,
                  max_wait_seconds: float = MAX_WAIT_SECONDS) -> dict:
    """Polls until the 1-minute load is under `threshold` and the machine is not on battery.

    Never raises on timeout: the returned record says whether the gate passed, and reports
    must label timings taken without it as measured under load.
    """
    start = time.monotonic()
    while True:
        load = os.getloadavg()[0]
        power = on_ac_power()
        if load < threshold and power is not False:
            return {"idle_gate_passed": True, "load_1min": load, "ac_power": power,
                    "waited_seconds": time.monotonic() - start}
        waited = time.monotonic() - start
        if waited >= max_wait_seconds:
            log(f"machine never became idle (load {load:.2f}, AC power {power}); timing under load")
            return {"idle_gate_passed": False, "load_1min": load, "ac_power": power, "waited_seconds": waited}
        log(f"waiting for an idle machine: load {load:.2f}, AC power {power}")
        time.sleep(poll_seconds)
