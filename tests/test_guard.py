"""Run: python tests/test_guard.py   (no pytest needed, ~30 s)"""
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lora_guard as lg  # noqa: E402


def test_parse():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "a.log")
    ign = re.compile(lg.DEFAULT_IGNORE, re.I)
    open(p, "w").write("x: 5/100 [00:10<03:00,  2.50s/it, lr: 1e-4]\r x: 6/100 [00:12<03:00,  4.00it/s]")
    assert lg.last_progress(p, ign) == (6, 100, 0.25)
    open(p, "a").write("\nGenerating Samples:  1/6 [02:00<10:00, 120.00s/it]")
    assert lg.last_progress(p, ign) is None, "sample bars must be ignored"
    print("parse ok")


def test_restart():
    d = tempfile.mkdtemp()
    state, log = os.path.join(d, "ckpt"), os.path.join(d, "train.log")
    cmd = [sys.executable, os.path.join(HERE, "fake_trainer.py"), state, "80", "40"]
    rc = lg.run_guarded(cmd, log=log, check_every=0.3, patience=1.5, warmup_steps=5,
                        baseline_samples=3, retries=2, restart_wait=0.5,
                        expect=state + ".done")
    text = open(log, encoding="utf-8").read()
    assert rc == 0, rc
    assert "restart 1/2" in text, "should have restarted once"
    assert "restart 2/2" not in text, "second run is fast; no second restart"
    print("restart ok")


def test_crash():
    d = tempfile.mkdtemp()
    state, log = os.path.join(d, "ckpt"), os.path.join(d, "train.log")
    cmd = [sys.executable, os.path.join(HERE, "fake_trainer.py"), state, "40", "25", "crash"]
    assert lg.run_guarded(cmd, log=log, check_every=0.3, retries=1, restart_wait=0.2) == 1
    os.remove(state); os.remove(state + ".ran")
    rc = lg.run_guarded(cmd, log=log, check_every=0.3, retries=1, restart_wait=0.2,
                        retry_on_crash=True, expect=state + ".done")
    assert rc == 0, rc
    print("crash retry ok")


if __name__ == "__main__":
    test_parse()
    test_restart()
    test_crash()
    print("all tests passed")
