"""离线验证权重缓存、续传与回退。"""

from hashlib import sha256
from pathlib import Path
import subprocess

import pytest

from scripts.fetch_weights import fetch


META = dict(name="sample", revision="abcd", size=6, sha256=sha256(b"abcdef").hexdigest())


def test_resume_and_cache(tmp_path, monkeypatch):
    part = tmp_path / "B1.safetensors.part"
    part.write_bytes(b"abc")
    calls = []

    def curl(cmd):
        calls.append(cmd[-1])
        assert cmd[cmd.index("-C") + 1] == "-"
        with Path(cmd[cmd.index("-o") + 1]).open("ab") as out:
            out.write(b"def")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", curl)
    fetch(tmp_path, "B1", META)
    fetch(tmp_path, "B1", META)
    assert len(calls) == 1 and calls[0].startswith("https://modelscope.cn/")
    assert not part.exists()
    assert (tmp_path / "B1.safetensors").read_bytes() == b"abcdef"


@pytest.mark.parametrize("code", [22, 0])
def test_failed_or_corrupt_mirror(tmp_path, monkeypatch, code):
    def curl(cmd):
        part = Path(cmd[cmd.index("-o") + 1])
        if "modelscope.cn" in cmd[-1]:
            if code == 0:
                part.write_bytes(b"badbad")
            return subprocess.CompletedProcess(cmd, code)
        assert cmd[-1].startswith("https://huggingface.co/timm/sample/resolve/abcd/")
        assert not part.exists()
        part.write_bytes(b"abcdef")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", curl)
    fetch(tmp_path, "B1", META)
    assert (tmp_path / "B1.safetensors").read_bytes() == b"abcdef"


def test_interrupt_keeps_partial_only(tmp_path, monkeypatch):
    def curl(cmd):
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"abc")
        return subprocess.CompletedProcess(cmd, 18)

    monkeypatch.setattr(subprocess, "run", curl)
    with pytest.raises(RuntimeError, match="no verified weights"):
        fetch(tmp_path, "B1", META)
    assert not (tmp_path / "B1.safetensors").exists()
    assert (tmp_path / "B1.safetensors.part").read_bytes() == b"abc"


def test_restart_if_range_not_supported(tmp_path, monkeypatch):
    part = tmp_path / "B1.safetensors.part"
    part.write_bytes(b"abc")

    def curl(cmd):
        assert cmd[-1].startswith("https://modelscope.cn/")
        if part.exists():
            return subprocess.CompletedProcess(cmd, 33)
        part.write_bytes(b"abcdef")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", curl)
    fetch(tmp_path, "B1", META)
    assert (tmp_path / "B1.safetensors").read_bytes() == b"abcdef"
