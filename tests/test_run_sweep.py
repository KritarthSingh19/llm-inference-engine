"""scripts/run_sweep.py: the run list, its order, and the guards. Nothing is actually benchmarked."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_sweep as rs  # noqa: E402


def test_schedule_interleaves_repeats_in_rounds():
    order = [label for label, *_ in rs.schedule(["block"])]
    assert order == ["engine bs8", "engine bs16", "engine bs32"] * 3
    assert len(rs.schedule(["conc"])) == 14                       # 7 concurrencies x engine and HF, 1 round
    assert len(rs.schedule(["block", "int8"], repeats=1)) == 6
    assert [label for label, *_ in rs.schedule(["repeat"])] == ["0.5B fp32", "1.5B int8"] * 6


def test_each_run_changes_one_setting_from_the_default():
    runs = {label: args for label, _, args, _ in rs.schedule(["block", "conc", "int8"], repeats=1)}
    assert runs["engine bs8"] == ["--max-num-seqs", "32", "--dtype", "float32", "--block-size", "8"]
    assert runs["engine c4"] == ["--max-num-seqs", "4", "--dtype", "float32"]
    assert runs["HF static c64"] == ["--mode", "static", "--batch-size", "64", "--dtype", "float32"]
    assert runs["1.5B fp16 kv0.1"][-4:] == ["--kv-gib", "0.1", "--model", rs.M15]


class Fake:
    """Stands in for subprocess.run: answers git, nvidia-smi and the process list; records benchmark calls.

    `python_after` = number of benchmark runs after which another Python process "appears".
    """
    def __init__(self, git="", gpu="200", fail=(), python_after=None):
        self.git, self.gpu, self.fail, self.calls = git, gpu, set(fail), []
        self.python_after = python_after

    def __call__(self, cmd, **kw):
        if cmd[0] == "git":
            return SimpleNamespace(stdout=self.git, returncode=0)
        if cmd[0] == "nvidia-smi":
            return SimpleNamespace(stdout=self.gpu, returncode=0)
        if cmd[0] in ("tasklist", "ps"):
            other = self.python_after is not None and len(self.calls) >= self.python_after
            line = ('"python.exe","4242","Console","1","1,000 K"' if cmd[0] == "tasklist" else "4242 python3")
            return SimpleNamespace(stdout=line if other else "", returncode=0)
        self.calls.append(cmd)
        return SimpleNamespace(returncode=1 if " ".join(cmd[3:]) in self.fail else 0)


def test_guards_and_failures(monkeypatch, capsys):
    monkeypatch.setattr(rs.shutil, "which", lambda name: "/usr/bin/" + name)
    fake = Fake()
    assert rs.main(["--plan", "block", "--dry-run"], run=fake) == 0 and fake.calls == []

    fake = Fake(git=" M engine/model.py")
    assert rs.main(["--plan", "block"], run=fake) == 2 and fake.calls == []        # dirty tree

    fake = Fake(gpu="2048")
    assert rs.main(["--plan", "block"], run=fake) == 2 and fake.calls == []        # GPU busy
    assert "2048 MiB in use" in capsys.readouterr().out

    fake = Fake(fail={"--max-num-seqs 32 --dtype float32 --block-size 8"})
    assert rs.main(["--plan", "block", "--repeats", "1"], run=fake) == 1           # one failure, sweep continues
    assert len(fake.calls) == 3 and fake.calls[0][:3] == [sys.executable, "-m", "benchmarks.engine_bench"]
    assert "1 failed (engine bs8)" in capsys.readouterr().out


def test_process_list_parsing_on_both_platforms():
    win = SimpleNamespace(stdout='"System","4","Services","0","100 K"\n"python.exe","10","Console","1","9 K"\n'
                                 '"pythonw.exe","11","Console","1","9 K"\n"python.exe","12","Console","1","9 K"\n',
                          returncode=0)
    assert rs.other_pythons(lambda *a, **k: win, system="Windows", mine={12}) == \
        ["python.exe (pid 10)", "pythonw.exe (pid 11)"]
    unix = SimpleNamespace(stdout="  1 launchd\n 20 /usr/bin/python3.12\n 21 Python\n 22 bash\n", returncode=0)
    assert rs.other_pythons(lambda *a, **k: unix, system="Darwin", mine={21}) == ["python3.12 (pid 20)"]


def test_other_python_blocks_the_start_and_stops_a_running_sweep(monkeypatch, capsys):
    monkeypatch.setattr(rs.shutil, "which", lambda name: "/usr/bin/" + name)
    fake = Fake(python_after=0)
    assert rs.main(["--plan", "block", "--repeats", "1"], run=fake) == 2 and fake.calls == []
    assert "other Python processes are running" in capsys.readouterr().out

    fake = Fake(python_after=2)                          # appears after the second run
    assert rs.main(["--plan", "block", "--repeats", "1"], run=fake) == 3 and len(fake.calls) == 2
    assert "Stopped before run 3" in capsys.readouterr().out

    fake = Fake(python_after=0)
    assert rs.main(["--plan", "block", "--repeats", "1", "--force"], run=fake) == 0 and len(fake.calls) == 3


def test_headline_and_int8small_plans():
    labels = [label for label, *_ in rs.schedule(["headline", "int8small"])]
    assert labels == ["HF static c8", "HF static c32", "engine c8", "engine c32"] * 3 + ["0.5B fp32", "0.5B int8"] * 3
