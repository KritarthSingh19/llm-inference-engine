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
    """Stands in for subprocess.run: answers git and nvidia-smi, records benchmark calls."""
    def __init__(self, git="", gpu="200", fail=()):
        self.git, self.gpu, self.fail, self.calls = git, gpu, set(fail), []

    def __call__(self, cmd, **kw):
        if cmd[0] == "git":
            return SimpleNamespace(stdout=self.git, returncode=0)
        if cmd[0] == "nvidia-smi":
            return SimpleNamespace(stdout=self.gpu, returncode=0)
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
