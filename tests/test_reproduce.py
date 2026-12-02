"""Reproduction tooling on tiny synthetic fixtures: label-free agent results, the reproduce-small check, the
download script's verification and the Makefile. No dataset, no network, no GPU."""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from camlog import reproduce, results
from camlog.model import Net
from camlog.synth import render

REPO = Path(__file__).resolve().parents[1]
OPTIONS = ["sony_slog3", "arri_logc3", "canon_clog3", "not_log", "undetermined"]


# ---------------------------------------------------------------- results: export without labels, restore
def _item(iid: str, task: str, primary: str, accept: list[str] | None = None) -> dict:
    return {"item_id": iid, "clip_id": iid.split("__")[0], "task": task, "twin_of": None,
            "gold": {"primary": primary, "accept": accept or [primary], "brand": "sony"},
            "meta": {"subset": "real", "source_class": "R-main", "removed_option": "x"}}


def _record(it: dict, choice: str | None, top2: list[str] | None, parsed: dict | None = None) -> dict:
    accept = results.gold_accept(it["task"], it["gold"], OPTIONS)
    return {"model": "m", "tier": "cc_full", "item_id": it["item_id"], "clip_id": it["clip_id"], "task": it["task"],
            "rotation": 0, "options": OPTIONS, "gold": it["gold"], "accept_ids": accept, "twin_of": None,
            "raw": json.dumps(parsed) if parsed else "garbled", "parsed": parsed, "error": None,
            "choice_id": choice, "top2_ids": top2,
            "correct": (choice in accept) if choice else None,
            "top2_hit": any(t in accept for t in top2 or []) if choice else None,
            "usage": {"input_tokens": 10, "output_tokens": 5, "server_tool_use": {"web_search_requests": 0}},
            "item_meta": {"subset": "real", "source_class": "R-main"}}


@pytest.fixture()
def agent_run() -> tuple[dict, list[dict]]:
    items = [_item("R1__curve", "curve", "sony_slog3"), _item("R2__curve", "curve", "not_log"),
             _item("R1__curve_absent", "curve_absent", "undetermined")]
    recs = [_record(items[0], "sony_slog3", ["sony_slog3", "arri_logc3"], {"choice": "A", "evidence": ["x"]}),
            _record(items[1], "arri_logc3", ["arri_logc3", "not_log"], {"choice": "B"}),
            _record(items[2], None, None)]
    return {it["item_id"]: it for it in items}, recs


def test_export_drops_every_label_field(agent_run):
    _, recs = agent_run
    out = [results.strip_record(r) for r in recs]
    for r in out:
        assert not set(results.LABEL_FIELDS) & set(r)
        assert r["usage"] == {"input_tokens": 10, "output_tokens": 5}
    assert "raw" not in out[0]                       # parsed holds the reply
    assert out[2]["raw"] == "garbled"                # unparsed reply: the raw text is the only output


def test_restore_round_trip_and_correctness(agent_run):
    items, recs = agent_run
    restored = [results.restore_record(results.strip_record(r), items) for r in recs]
    assert results.compare(recs, restored) == []
    assert [r["correct"] for r in restored] == [True, False, None]
    assert [r["top2_hit"] for r in restored] == [True, True, None]
    assert restored[0]["item_meta"] == {"subset": "real", "source_class": "R-main"}


def test_compare_reports_a_changed_answer(agent_run):
    items, recs = agent_run
    restored = [results.restore_record(results.strip_record(r), items) for r in recs]
    restored[1]["choice_id"] = "not_log"
    assert len(results.compare(recs, restored)) == 1
    assert "record count" in results.compare(recs, restored[:2])[0]


def test_restore_needs_the_item(agent_run):
    _, recs = agent_run
    with pytest.raises(KeyError, match="R1__curve"):
        results.restore_record(results.strip_record(recs[0]), {})


def test_gold_accept_matches_official_runner():
    runner = pytest.importorskip("cameralogbench.eval.runner")
    for task, gold in [("curve", {"primary": "sony_slog3", "accept": ["sony_slog3", "arri_logc3"]}),
                       ("camera", {"primary": "sony_slog3", "accept": [], "brand": "sony"}),
                       ("curve", {"primary": "dji_dlogm", "accept": None})]:
        assert results.gold_accept(task, gold, OPTIONS) == runner.gold_accept(task, gold, OPTIONS)


CURVES = ["sony_slog3", "arri_logc3", "canon_clog3", "not_log"]


def _full_run(golds: list[str], seed: int = 0) -> tuple[dict, list[dict]]:
    """A run in the benchmark's shape: every clip gets a curve item (all options), each Log clip also a
    curve_absent item whose options lack its gold curve. Records come in a shuffled completion order with
    timestamps, as the runner writes them."""
    items, recs = {}, []
    for k, g in enumerate(golds):
        cid = f"R{k:03d}"
        it = _item(f"{cid}__curve", "curve", g)
        items[it["item_id"]] = it
        for rot in (0, 1):
            recs.append(dict(_record(it, "sony_slog3", ["sony_slog3", "not_log"], {"choice": "A"}), rotation=rot))
        if g != "not_log":
            ab = dict(_item(f"{cid}__curve_absent", "curve_absent", "undetermined"), twin_of=it["item_id"])
            items[ab["item_id"]] = ab
            opts = [o for o in OPTIONS if o != g]
            for rot in (0, 1):
                r = _record(ab, "undetermined", ["undetermined", "not_log"], {"choice": "B"})
                accept = results.gold_accept("curve_absent", ab["gold"], opts)
                recs.append(dict(r, rotation=rot, options=opts, twin_of=ab["twin_of"], accept_ids=accept,
                                 request_hash=f"h{k}{rot}{g}", correct=True, top2_hit=True))
    order = np.random.default_rng(seed).permutation(len(recs))
    recs = [dict(recs[i], ts=f"2026-12-01T00:{n // 60:02d}:{n % 60:02d}") for n, i in enumerate(order)]
    return items, recs


def test_export_round_trip_restores_original_order():
    items, recs = _full_run([CURVES[k % 4] for k in range(24)])
    plain, doc = results.export(recs)
    restored = results.restore(plain, doc, items)
    assert results.compare(recs, restored) == []
    assert [r["ts"] for r in restored] == [r["ts"] for r in recs]
    assert sum(r["task"] == "curve_absent" for r in restored) == 36


def test_export_plaintext_does_not_depend_on_the_labels():
    """The leak the plaintext must not have: which clips are Log (curve_absent records exist), which curve was
    removed (their options / request_hash), or where those calls ran (record order, timestamps)."""
    golds_a = [CURVES[k % 4] for k in range(24)]
    golds_b = ["not_log"] * 12 + ["canon_clog3"] * 12
    plain_a, doc_a = results.export(_full_run(golds_a, seed=0)[1])
    plain_b, doc_b = results.export(_full_run(golds_b, seed=1)[1])
    assert plain_a == plain_b
    assert {r["task"] for r in plain_a} == {"curve"}
    assert all(r["options"] == OPTIONS for r in plain_a)
    for r in plain_a:
        assert not (set(results.LABEL_FIELDS) | set(results.SEALED_PLAIN_FIELDS)) & set(r)
    text = json.dumps(doc_a)
    assert "curve_absent" not in text and "R001" not in text and "canon_clog3" not in text


def test_restore_rejects_other_labels():
    items, recs = _full_run([CURVES[k % 4] for k in range(24)])
    plain, doc = results.export(recs)
    wrong = json.loads(json.dumps(items))
    wrong["R005__curve"]["gold"]["primary"] = "sony_slog3"   # one label differs -> other key
    with pytest.raises(ValueError, match="cannot decrypt"):
        results.restore(plain, doc, wrong)
    with pytest.raises(KeyError, match="R000__curve"):
        results.restore(plain, doc, {k: v for k, v in items.items() if k != "R000__curve"})


def test_cli_restore_with_wrong_annotations_is_an_error_message_not_a_traceback(tmp_path, capsys):
    items, recs = _full_run([CURVES[k % 4] for k in range(24)])
    orig, exp, ann = tmp_path / "orig.jsonl", tmp_path / "exp.jsonl", tmp_path / "ann.jsonl"
    orig.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert results.main(["export", str(orig), "--out", str(exp)]) == 0
    items["R005__curve"]["gold"]["primary"] = "sony_slog3"
    ann.write_text("".join(json.dumps(it) + "\n" for it in items.values()))
    assert results.main(["restore", str(exp), "--annotations", str(ann), "--out", str(tmp_path / "r.jsonl")]) == 2
    assert "error: cannot decrypt" in capsys.readouterr().err and not (tmp_path / "r.jsonl").exists()


def test_export_refuses_a_guessable_key():
    _, recs = _full_run(["sony_slog3"] * (results.MIN_KEY_ITEMS - 1))
    with pytest.raises(ValueError, match="at least"):
        results.export(recs)


def test_cli_export_restore_verify(tmp_path):
    items, recs = _full_run([CURVES[k % 4] for k in range(24)])
    orig, exp, ann = tmp_path / "orig.jsonl", tmp_path / "exp.jsonl", tmp_path / "ann.jsonl"
    orig.write_text("".join(json.dumps(r) + "\n" for r in recs))
    ann.write_text("".join(json.dumps(it) + "\n" for it in items.values()))
    assert results.main(["export", str(orig), "--out", str(exp)]) == 0
    assert "gold" not in exp.read_text() and "curve_absent" not in exp.read_text()
    assert results.sealed_path(exp).is_file()
    assert results.main(["verify", str(orig), str(exp), "--annotations", str(ann)]) == 0
    out = tmp_path / "r.jsonl"
    assert results.main(["restore", str(exp), "--annotations", str(ann), "--out", str(out)]) == 0
    restored = [json.loads(line) for line in out.read_text().splitlines()]
    assert results.compare(recs, restored) == []


def test_shipped_results_hold_no_label_dependent_records():
    """results/agent/*.jsonl as committed: curve records only, one shared full option list, no annotation field,
    no timestamp, fixed order, and the sealed part next to each file."""
    files = sorted((REPO / "results" / "agent").glob("*.jsonl"))
    assert files
    for f in files:
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
        assert {r["task"] for r in rows} == {"curve"}, f
        assert len({frozenset(r["options"]) for r in rows}) == 1, f
        assert not any((set(results.LABEL_FIELDS) | set(results.SEALED_PLAIN_FIELDS)) & set(r) for r in rows), f
        assert rows == sorted(rows, key=results._plain_order), f
        assert json.loads(results.sealed_path(f).read_text())["format"] == results.SEALED_FORMAT


# ---------------------------------------------------------------- reproduce: comparison logic
def _rows(preds: list[str], golds: list[str]) -> list[dict]:
    return [{"item_id": f"R{i}__curve", "gold": g, "accept": [g], "pred": p, "top2": [p, "not_log"]}
            for i, (p, g) in enumerate(zip(preds, golds, strict=True))]


GOLDS = ["sony_slog3"] * 30 + ["arri_logc3"] * 30 + ["not_log"] * 10


def test_compare_identical_passes_and_flips_fail():
    base = _rows(["sony_slog3"] * 10 + ["arri_logc3"] * 50 + ["not_log"] * 10, GOLDS)
    exp = reproduce.expectation(base, "test", {"metric_abs": 0.02, "min_agreement": 0.97})
    assert reproduce.compare(base, exp)["ok"]
    one = [dict(r) for r in base]
    one[0]["pred"] = "canon_clog3"                       # 1 of 60 Log clips: within 0.02, agreement 69/70
    r = reproduce.compare(one, exp)
    assert r["ok"] and r["agreement"] == pytest.approx(69 / 70, abs=1e-4)
    many = [dict(r, pred="canon_clog3") if i < 6 else r for i, r in enumerate(base)]
    r = reproduce.compare(many, exp)
    assert not r["ok"]
    assert any(p.startswith("acc:") for p in r["problems"]) and any("agreement" in p for p in r["problems"])


def test_compare_flags_a_different_split():
    base = _rows(["sony_slog3"] * 70, GOLDS)
    exp = reproduce.expectation(base, "test", reproduce.FORMULA_TOL)
    r = reproduce.compare(base[:-1], exp)
    assert not r["ok"] and any(p.startswith("n_not_log") for p in r["problems"])


def test_check_split_hashes(tmp_path):
    for f in reproduce.SPLIT_FILES:
        (tmp_path / f).write_text(f)
    exp = {"sha256": {f: reproduce.sha256(tmp_path / f) for f in reproduce.SPLIT_FILES}}
    assert reproduce.check_split(tmp_path, exp)["ok"]
    (tmp_path / "real_dev.jsonl").write_text("changed")
    assert not reproduce.check_split(tmp_path, exp)["ok"]


def test_repo_expected_files_are_complete():
    exp = REPO / "tests" / "expected"
    split = json.loads((exp / "split.json").read_text())
    assert set(split["sha256"]) == set(reproduce.SPLIT_FILES)
    formula = json.loads((exp / "formula_dev.json").read_text())
    ckpts = json.loads((exp / "specialist_dev.json").read_text())["checkpoints"]
    assert {v["run"] for v in ckpts.values()} == set(reproduce.SEED_RUNS)
    for e in [formula, *ckpts.values()]:
        assert e["source"].startswith("runs/")
        assert set(reproduce.COUNTS) <= set(e["metrics"]) and "acc" in e["metrics"]
        assert set(e["preds"]) == set(formula["preds"]) and len(e["preds"]) == sum(
            e["metrics"][k] for k in reproduce.COUNTS)
        assert set(e["tolerance"]) == {"metric_abs", "min_agreement"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", k) for k in ckpts)


# ---------------------------------------------------------------- reproduce: end to end on a fake dataset
@pytest.fixture()
def fake_dataset(tmp_path) -> tuple[Path, Path]:
    """Two curve clips of three random frames each, plus one non-curve item that must be ignored."""
    rng = np.random.default_rng(0)
    rows = []
    for c, gold in enumerate(["sony_slog3", "not_log"]):
        paths = []
        for k in range(3):
            p = f"frames/real/C{c}/p{k}.png"
            (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tmp_path / p), rng.integers(0, 256, (54, 96, 3), dtype=np.uint8))
            paths.append(p)
        rows.append({"item_id": f"C{c}__curve", "clip_id": f"C{c}", "task": "curve",
                     "input": {"image_webp": paths[1], "frames_webp": paths},
                     "gold": {"primary": gold, "accept": [gold]}, "meta": {"source_class": "R-main"}})
    rows.append({"item_id": "C0__camera", "clip_id": "C0", "task": "camera", "input": {"image_webp": paths[1]},
                 "gold": {"primary": "sony"}})
    ann = tmp_path / "real_dev.jsonl"
    ann.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path, ann


def _tiny_ckpt(path: Path, seed: int) -> Path:
    torch.manual_seed(seed)
    net = Net(len(render.CLASSES), "hist")
    torch.save({"model": net.state_dict(), "classes": render.CLASSES, "branches": "hist"}, path)
    return path


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_specialist_then_check(tmp_path, fake_dataset, capsys, precision):
    root, ann = fake_dataset
    ck = _tiny_ckpt(tmp_path / "a.pt", 0)
    out = tmp_path / "spec"
    assert reproduce.main(["specialist", "--ckpt", str(ck), "--annotations", str(ann), "--data-root", str(root),
                           "--out", str(out), "--precision", precision]) == 0
    rows = [json.loads(line) for line in (out / "preds_real_dev.jsonl").read_text().splitlines()]
    assert [r["item_id"] for r in rows] == ["C0__curve", "C1__curve"]
    assert json.loads((out / "metrics.json").read_text())["precision"] == precision

    exp = tmp_path / "expected"
    exp.mkdir()
    entry = reproduce.expectation(rows, "runs/fake", reproduce.SPECIALIST_TOL, run="fake")
    (exp / "specialist_dev.json").write_text(json.dumps({"checkpoints": {reproduce.sha256(ck): entry}}))
    args = ["check", "--expected", str(exp), "--specialist", str(out / "preds_real_dev.jsonl")]
    assert reproduce.main([*args, "--ckpt", str(ck), "--report", str(tmp_path / "r.json")]) == 0
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["ok"] and report["not_checked"] == ["split", "formula"]
    assert "not checked: split, formula" in capsys.readouterr().out
    other = _tiny_ckpt(tmp_path / "b.pt", 1)
    assert reproduce.main([*args, "--ckpt", str(other)]) == 1
    assert "not one of the recorded checkpoints" in capsys.readouterr().out


# ---------------------------------------------------------------- scripts/download_data.py
@pytest.fixture(scope="module")
def dl():
    spec = importlib.util.spec_from_file_location("download_data", REPO / "scripts" / "download_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_folder_of(dl):
    assert dl.folder_of("README.md") == "."
    assert dl.folder_of("annotations/real.jsonl") == "annotations"
    assert dl.folder_of("frames/real/R001/p25.webp") == "frames/real"


def test_verify_counts_frames_and_sizes(dl, tmp_path, monkeypatch):
    root = tmp_path / "CameraLogBench"
    (root / "frames/real/R1").mkdir(parents=True)
    (root / "annotations").mkdir()
    (root / "README.md").write_text("x")
    (root / "frames/real/R1/p50.webp").write_bytes(b"1234")
    (root / "annotations/real.jsonl").write_text(json.dumps({"input": {"image_webp": "frames/real/R1/p50.webp"}}))
    (tmp_path / ".cache").mkdir()                                      # Hugging Face metadata: ignored
    monkeypatch.setattr(dl, "EXPECTED", {".": 1, "annotations": 1, "frames/real": 1})
    remote = {"README.md": 1, "annotations/real.jsonl": (root / "annotations/real.jsonl").stat().st_size,
              "frames/real/R1/p50.webp": 4}
    assert dl.verify(root, remote) == []
    assert dl.verify(root, {**remote, "frames/real/R1/p50.webp": 5})[0].startswith("1 files differ in size")
    assert dl.verify(root, {**remote, "frames/real/R2/p50.webp": 4})[0].startswith("1 files missing")
    (root / "frames/real/R1/p50.webp").unlink()
    problems = dl.verify(root, None)
    assert any("frames/real: 0 files" in p for p in problems) and any("missing" in p for p in problems)


def test_data_root_must_be_named_camerlogbench(dl, tmp_path):
    with pytest.raises(SystemExit):
        dl.main(["--data-root", str(tmp_path / "bench"), "--verify-only", "--offline"])


# ---------------------------------------------------------------- Makefile
@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_makefile_targets_parse():
    out = subprocess.run(["make", "-n", "-C", str(REPO), "reproduce-small", "train", "analysis", "CKPT=x.pt"],
                         capture_output=True, text=True, check=True).stdout
    assert "camlog.reproduce check" in out and "--seed 2" in out and "camlog.analysis" in out
    guard = subprocess.run(["make", "-C", str(REPO), "agent-test"], capture_output=True, text=True)
    assert guard.returncode != 0 and "costs quota" in guard.stdout


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_reproduce_small_without_checkpoint_still_checks_split_and_formula(tmp_path):
    """No CKPT: the recipe skips the specialist part instead of failing before the split / formula checks.
    PYTHON=echo runs the recipe's shell logic for real while every python step only prints itself."""
    def run(ckpt: Path) -> str:
        return subprocess.run(["make", "-s", "-C", str(REPO), "reproduce-small", "PYTHON=echo PY",
                               f"SMALL={tmp_path / 'small'}", f"CKPT={ckpt}"],
                              capture_output=True, text=True, check=True).stdout
    out = run(tmp_path / "missing.pt")
    assert "PY -m cameralogbench.evidence" in out and "the specialist part is skipped" in out
    check = next(line for line in out.splitlines() if "camlog.reproduce check" in line)
    assert "--split-dir" in check and "--formula" in check and "--specialist" not in check
    ckpt = tmp_path / "c.pt"
    ckpt.write_bytes(b"")
    out = run(ckpt)
    assert "PY -m camlog.reproduce specialist" in out and "skipped" not in out


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_analysis_names_its_missing_inputs_instead_of_a_traceback(tmp_path):
    """Found in the fresh-clone audit: without the baseline / specialist runs, `make analysis` used to end in a
    FileNotFoundError traceback. Now it lists the missing files and the targets that create them."""
    def run() -> subprocess.CompletedProcess:
        return subprocess.run(["make", "-s", "-C", str(REPO), "analysis", "figures", "PYTHON=echo PY",
                               f"RUNS={tmp_path}"], capture_output=True, text=True)
    res = run()
    assert res.returncode != 0 and "PY -m camlog.analysis" not in res.stdout
    assert "missing inputs:" in res.stdout and "make baseline" in res.stdout and "make train eval" in res.stdout
    inputs = [tmp_path / "test/test__formula.jsonl"] + [tmp_path / f"model/{r}/preds_real_{s}.jsonl"
                                                      for r in ("camera_both", "camera_both_s1", "camera_both_s2")
                                                      for s in ("dev", "test")]
    for f in inputs:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")
    res = run()
    assert res.returncode == 0 and "missing" not in res.stdout and "PY -m camlog.analysis" in res.stdout


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_setup_resolves_in_one_pip_call_and_data_bench_skips_the_hdris():
    def dry(*args: str) -> list[str]:
        out = subprocess.run(["make", "-n", "-C", str(REPO), *args], capture_output=True, text=True, check=True)
        return [c for c in out.stdout.replace("\\\n", " ").splitlines() if "pip install" in c or "download" in c]
    setup = dry("setup")
    assert len(setup) == 1 and "-e" in setup[0] and "cameralogbench @ git+" in setup[0]
    cpu = dry("setup", "TORCH_INDEX=https://download.pytorch.org/whl/cpu")
    assert len(cpu) == 2 and "--index-url https://download.pytorch.org/whl/cpu torch torchvision" in cpu[0]
    (bench,) = dry("data-bench")
    assert "scripts/download_data.py" in bench and "--hdri-root" not in bench


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_report_tables_builds_a_missing_split_first(tmp_path):
    """Found in the fresh-clone audit: after `make reproduce-small` (whose split goes to SMALL), report-tables
    failed on the missing SPLITS/real_test.jsonl."""
    def dry() -> str:
        return subprocess.run(["make", "-n", "-C", str(REPO), "report-tables", f"SPLITS={tmp_path}"],
                              capture_output=True, text=True, check=True).stdout
    assert "camlog.split" in dry()
    (tmp_path / "real_test.jsonl").write_text("")
    assert "camlog.split" not in dry()


def test_verify_only_reports_a_hub_error_without_a_traceback(dl, tmp_path, monkeypatch, capsys):
    def rate_limited(revision, only):
        raise OSError("429 Too Many Requests for url: https://huggingface.co/api/datasets/...")

    monkeypatch.setattr(dl, "remote_files", rate_limited)
    rc = dl.main(["--data-root", str(tmp_path / "CameraLogBench"), "--verify-only"])
    err = capsys.readouterr().err
    assert rc == 2 and "429 Too Many Requests" in err and "--offline" in err


def test_a_split_only_check_gives_no_reproduce_small_verdict(tmp_path, capsys):
    split, exp = tmp_path / "splits", tmp_path / "expected"
    split.mkdir()
    exp.mkdir()
    for f in reproduce.SPLIT_FILES:
        (split / f).write_text(f)
    (exp / "split.json").write_text(json.dumps({"sha256": {f: reproduce.sha256(split / f)
                                                           for f in reproduce.SPLIT_FILES}}))
    assert reproduce.main(["check", "--split-dir", str(split), "--expected", str(exp)]) == 0
    out = capsys.readouterr().out
    assert "split check: PASS" in out and "reproduce-small" not in out
