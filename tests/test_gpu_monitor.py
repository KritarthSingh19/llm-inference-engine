"""benchmarks/gpu_monitor.py with a fake nvidia-smi: parsing, summaries, windows, and the no-GPU case."""
import io
from types import SimpleNamespace

from benchmarks import gpu_monitor as gm

FIELDS = gm.FIELDS + ["clocks_event_reasons.active"]


def test_parse_line_handles_numbers_na_pstate_and_reason_mask():
    s = gm.parse_line("1785, 6000, 71, 48.53, 97, P0, 0x0000000000000004", FIELDS)
    assert s == {"clocks.sm": 1785.0, "clocks.mem": 6000.0, "temperature.gpu": 71.0, "power.draw": 48.53,
                 "utilization.gpu": 97.0, "pstate": "P0", "reasons": 4}
    na = gm.parse_line("1785, 6000, 71, [N/A], 97, P0, [Not Supported]", FIELDS)
    assert na["power.draw"] is None and na["reasons"] is None
    assert gm.parse_line("garbage", FIELDS) is None


def test_reason_bits_decode():
    assert gm.decode_reasons(0x0) == []
    assert gm.decode_reasons(0x4 | 0x40) == ["sw_power_cap", "hw_thermal_slowdown"]


def test_summary_statistics_and_reason_shares():
    samples = [{"clocks.sm": c, "clocks.mem": 6000.0, "temperature.gpu": t, "power.draw": None,
                "utilization.gpu": 95.0, "pstate": "P0", "reasons": r}
               for c, t, r in [(1785.0, 60.0, 0), (1700.0, 70.0, 0x20), (1500.0, 80.0, 0x20 | 0x4)]]
    out = gm.summarize(samples, 500)
    assert out["samples"] == 3 and out["clocks.sm"] == {"min": 1500.0, "median": 1700.0, "max": 1785.0}
    assert out["temperature.gpu"]["max"] == 80.0
    assert "power.draw" not in out                       # all N/A: left out, not reported as 0
    assert out["pstates"] == ["P0"]
    assert out["clock_reasons"] == {"sw_thermal_slowdown": 0.667, "sw_power_cap": 0.333}


class FakeProc:
    def __init__(self, lines):
        self.stdout = io.StringIO("".join(lines))
        self.terminated = 0

    def terminate(self):
        self.terminated += 1

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def make_monitor(lines, reason_ok=True, have_smi=True):
    procs, cmds = [], []

    def popen(cmd, **kw):
        cmds.append(cmd)
        procs.append(FakeProc(lines))
        return procs[-1]

    def run(cmd, **kw):
        ok = reason_ok and "clocks_event_reasons.active" in cmd[2]
        return SimpleNamespace(returncode=0 if ok else 6, stdout="")

    mon = gm.GpuMonitor(interval_ms=500, popen=popen, run=run,
                        which=lambda name: "/usr/bin/nvidia-smi" if have_smi else None)
    return mon, procs, cmds


def test_monitor_collects_samples_and_stops_its_process_once():
    lines = ["1785, 6000, 60, 40.0, 90, P0, 0x0\n", "1770, 6000, 61, 41.0, 95, P0, 0x0\n", "not a line\n"]
    mon, procs, cmds = make_monitor(lines)
    with mon:
        mon._thread.join(timeout=5)                       # the fake output is finite: wait for the reader
    mon.__exit__(None, None, None)                        # a second stop is harmless
    assert procs[0].terminated == 1
    assert "-lms" in cmds[0] and "500" in cmds[0]
    out = mon.summary()
    assert out["available"] and out["samples"] == 2 and out["clocks.sm"]["max"] == 1785.0
    assert len(out["samples_raw"]) == 2 and all("t" in s for s in out["samples_raw"])


def test_window_keeps_only_samples_inside_it():
    mon, _, _ = make_monitor([])
    mon.reason = None
    mon.samples = [{"t": t, "clocks.sm": float(c), "pstate": "P0"} for t, c in [(0.2, 100), (1.0, 200), (2.5, 300)]]
    out = mon.summary(window=(0.5, 2.0))
    assert out["samples"] == 1 and out["clocks.sm"]["median"] == 200.0 and out["window_s"] == [0.5, 2.0]
    assert mon.summary(window=(3.0, 4.0))["available"] is False


def test_falls_back_to_the_old_reason_field_name():
    mon, _, cmds = make_monitor(["1785, 6000, 60, 40.0, 90, P0, 0x0\n"], reason_ok=False)
    with mon:
        pass
    # neither reason field accepted by the fake driver -> sampling continues without it
    assert mon.fields == gm.FIELDS


def test_without_nvidia_smi_the_summary_says_so():
    mon, procs, _ = make_monitor([], have_smi=False)
    with mon:
        pass
    assert procs == [] and mon.summary() == {"available": False, "reason": "nvidia-smi not found",
                                             "windows_power_plan": mon.power_plan}


def test_uses_the_old_reason_field_on_older_drivers():
    procs = []

    def run(cmd, **kw):                     # only the old name is accepted
        return SimpleNamespace(returncode=0 if "clocks_throttle_reasons.active" in cmd[2] else 6, stdout="")

    mon = gm.GpuMonitor(popen=lambda cmd, **kw: procs.append(FakeProc(["1785, 6000, 60, 40.0, 90, P0, 0x20\n"]))
                        or procs[-1], run=run, which=lambda n: "nvidia-smi")
    with mon:
        mon._thread.join(timeout=5)
    assert mon.fields[-1] == "clocks_throttle_reasons.active"
    assert mon.summary()["clock_reasons"] == {"sw_thermal_slowdown": 1.0}
