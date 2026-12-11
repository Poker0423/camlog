"""The pre-publication audit scanner (scripts/publish_audit.py) on a tiny throw-away git repository.

Identifying strings are built at run time, so this file itself stays clean for the hygiene scan.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def audit() -> ModuleType:
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("publish_audit", ROOT / "scripts" / "publish_audit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["publish_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


def _kinds(mod: ModuleType, text: str, names: tuple[str, ...] = (), binary: bool = False) -> dict[str, list[str]]:
    a = mod.Audit(*mod.name_pattern(list(names)))
    a.scan("f.txt", text, binary)
    return {k: sorted(t.strings) for k, t in a.tallies.items()}


def test_patterns_flag_identifying_text_and_spare_benign_text(audit: ModuleType) -> None:
    ip, mail = "10.1.2" + ".3", "someone" + "@" + "corp.io"
    remote = "git" + "@my-alias:owner/repo.git"
    text = "\n".join([f"server {ip}", "bind 0.0.0.0", f"mail {mail}", "s" + "sh -p 2222 u@box",
                      remote, "cd /" + "mnt/somebody/x", "HOME=/" + "root", "cfg ~/" + ".sshrc", "nas" + ".lan"])
    kinds = _kinds(audit, text)
    assert kinds["ipv4 (other)"] == [ip] and kinds["ipv4 (loopback/any)"] == ["0.0.0.0"]
    assert kinds["e-mail (other)"] == [mail]
    assert kinds["ssh port"] and kinds["ssh host alias"] == ["git@my-alias:"]
    assert sorted(kinds["machine path"]) == sorted(["/" + "mnt/somebody", "/" + "root", "~/" + ".sshrc"])
    assert kinds["private host name"] == ["nas" + ".lan"]
    benign = "version 1.2.3\nkey opus" + "@high: 0.2\ngit" + "@github.com:o/r.git\n/home/camlog/.cache\n"
    assert set(_kinds(audit, benign)) == {"e-mail (noreply/placeholder)"}  # counted apart, not a finding


def test_run_time_names_are_word_bounded_and_binary_hits_kept_apart(audit: ModuleType) -> None:
    names = ("Alice_Dir", "abc")
    kinds = _kinds(audit, "see alice_dir and abc, not abcd or xabc", names)
    assert kinds == {"name: Alice_Dir": ["Alice_Dir"], "name: abc": ["abc"]}
    assert set(_kinds(audit, "abc", names, binary=True)) == {"name: abc (binary)"}
    assert audit.name_pattern(["ab", " "]) == ([], None)


def test_main_scans_tree_history_and_messages_and_hides_names(audit: ModuleType, tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path,
                       check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "run.sh").write_text("cd ${ROOT:-/" + "mnt/somebody/data}  # zed\n")
    git("add", "."), git("commit", "-q", "-m", "queue for zed")
    (tmp_path / "run.sh").write_text("cd ${ROOT:-.}\n")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\0\0zed-host\0")
    git("add", "."), git("commit", "-q", "-m", "clean up")
    out = tmp_path / "out" / "audit.json"
    assert audit.main(["--root", str(tmp_path), "--name", "zed", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    tree, hist = report["tree"]["patterns"], report["history"]["patterns"]
    assert "machine path" not in tree and tree["name: name#0 (binary)"]["files"] == 1
    assert hist["machine path"]["files"] == 1 and hist["machine path"]["example_files"][0].startswith("run.sh@")
    assert hist["name: name#0"]["commit_messages"] == 1  # "queue for zed"
    assert report["history"]["commits"] == 2 and "zed" not in out.read_text()
