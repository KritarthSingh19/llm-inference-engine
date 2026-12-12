"""Record what the GPU was doing while a benchmark ran: clocks, temperature, power, throttling.

The 0.5B engine's throughput varies between runs and sessions (BENCHMARKING §14.4) while the 1.5B's barely does.
Whether clocks, heat or power limits explain that is a question for data, so every benchmark run can carry a
record of the GPU's state during its timed section:

    with GpuMonitor() as mon:          # start before the warm-up, so nvidia-smi's start-up is not timed
        ... warm-up ...
        a = mon.now(); ... timed benchmark ...; b = mon.now()
    result["gpu_monitor"] = mon.summary(window=(a, b))   # only samples inside the timed section

One long-lived `nvidia-smi --query-gpu=... -lms <interval>` process prints a line per sample and a background
thread collects them - launching nvidia-smi once per sample would itself cost CPU time, which is exactly what the
0.5B runs are sensitive to. Without nvidia-smi (e.g. on the Mac) the summary says so and nothing else changes.
Standard library only.
"""
from __future__ import annotations

import atexit
import platform
import shutil
import statistics
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional

FIELDS = ["clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "utilization.gpu", "pstate"]
NUMERIC = ["clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "utilization.gpu"]
# Newer drivers call these "clocks_event_reasons"; older ones only know "clocks_throttle_reasons".
REASON_FIELDS = ["clocks_event_reasons.active", "clocks_throttle_reasons.active"]
REASON_BITS = {  # NVML clock-event reason bitmask
    0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
    0x10: "sync_boost", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting",
}


def _num(text: str) -> Optional[float]:
    text = text.strip()
    try:
        return float(text)
    except ValueError:          # "[N/A]", "[Not Supported]", ""
        return None


def parse_line(line: str, fields: List[str]) -> Optional[Dict[str, object]]:
    """One CSV line from nvidia-smi (noheader, nounits) -> {field: value}, or None if malformed."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) != len(fields):
        return None
    out: Dict[str, object] = {}
    for f, p in zip(fields, parts):
        if f == "pstate":
            out[f] = p
        elif f in REASON_FIELDS:
            try:
                out["reasons"] = int(p, 16)
            except ValueError:
                out["reasons"] = None
        else:
            out[f] = _num(p)
    return out


def decode_reasons(mask: int) -> List[str]:
    return [name for bit, name in sorted(REASON_BITS.items()) if mask & bit]


def summarize(samples: List[Dict[str, object]], interval_ms: int) -> Dict[str, object]:
    """min / median / max per numeric field, the performance states seen, and every throttle reason seen."""
    out: Dict[str, object] = {"available": True, "samples": len(samples), "interval_ms": interval_ms}
    for f in NUMERIC:
        vals = [s[f] for s in samples if isinstance(s.get(f), float)]
        if vals:
            out[f] = {"min": min(vals), "median": statistics.median(vals), "max": max(vals)}
    out["pstates"] = sorted({str(s["pstate"]) for s in samples if s.get("pstate")})
    masks = [s["reasons"] for s in samples if isinstance(s.get("reasons"), int)]
    if masks:
        seen: Dict[str, int] = {}
        for m in masks:
            for name in decode_reasons(m):
                seen[name] = seen.get(name, 0) + 1
        out["clock_reasons"] = {name: round(n / len(masks), 3) for name, n in seen.items()}  # share of samples
    return out


def windows_power_plan(run: Callable = subprocess.run) -> Optional[str]:
    """Active Windows power plan name (e.g. 'Balanced'), or None elsewhere / on failure."""
    if platform.system() != "Windows":
        return None
    try:
        out = run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out[out.find("(") + 1:out.rfind(")")] if "(" in out else (out.strip() or None)


class GpuMonitor:
    """Context manager sampling the GPU through one long-running nvidia-smi process."""

    def __init__(self, interval_ms: int = 500, gpu_index: int = 0,
                 popen: Callable = subprocess.Popen, run: Callable = subprocess.run,
                 which: Callable = shutil.which) -> None:
        self.interval_ms, self.gpu_index = interval_ms, gpu_index
        self._popen, self._run, self._which = popen, run, which
        self.samples: List[Dict[str, object]] = []
        self.reason: Optional[str] = None       # why monitoring is unavailable
        self.fields: List[str] = []
        self._proc = None
        self._thread: Optional[threading.Thread] = None
        self.power_plan: Optional[str] = None
        self._t0 = time.perf_counter()

    def _pick_fields(self) -> List[str]:
        for rf in REASON_FIELDS:                 # use the first reason field this driver accepts
            probe = self._run(["nvidia-smi", f"--id={self.gpu_index}", f"--query-gpu={rf}",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
            if probe.returncode == 0:
                return FIELDS + [rf]
        return list(FIELDS)

    def _reader(self) -> None:
        for line in self._proc.stdout:
            s = parse_line(line, self.fields)
            if s is not None:
                s["t"] = round(time.perf_counter() - self._t0, 3)
                self.samples.append(s)

    def __enter__(self) -> "GpuMonitor":
        self.power_plan = windows_power_plan(self._run)
        if not self._which("nvidia-smi"):
            self.reason = "nvidia-smi not found"
            return self
        try:
            self.fields = self._pick_fields()
            self._proc = self._popen(
                ["nvidia-smi", f"--id={self.gpu_index}", f"--query-gpu={','.join(self.fields)}",
                 "--format=csv,noheader,nounits", "-lms", str(self.interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except (OSError, subprocess.SubprocessError) as e:
            self.reason = f"could not start nvidia-smi: {e}"
            return self
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        atexit.register(self.__exit__, None, None, None)   # never leave nvidia-smi running after a crash
        return self

    def __exit__(self, *exc) -> None:
        """Stop sampling. Safe to call more than once."""
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=5)

    def now(self) -> float:
        """Seconds since monitoring started, on the same clock as the samples' `t`."""
        return time.perf_counter() - self._t0

    def summary(self, window: Optional[tuple] = None, keep_samples: bool = True) -> Dict[str, object]:
        """Summary of the samples taken inside `window` = (start, end) from now(), or of all samples."""
        samples = [s for s in list(self.samples)
                   if window is None or window[0] <= s["t"] <= window[1]]
        if self.reason:
            out: Dict[str, object] = {"available": False, "reason": self.reason}
        elif not samples:
            out = {"available": False, "reason": "nvidia-smi produced no samples in the timed window"}
        else:
            out = summarize(samples, self.interval_ms)
            if window is not None:
                out["window_s"] = [round(window[0], 3), round(window[1], 3)]
            if keep_samples:
                out["samples_raw"] = samples
        out["windows_power_plan"] = self.power_plan
        return out
