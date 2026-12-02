"""CPU check that a fresh checkout reproduces the recorded numbers on a small slice (``make reproduce-small``).

Three checks, each against a JSON file of expected numbers in ``tests/expected/``:

- ``split``: ``camlog.split`` rebuilt from the user's annotations gives byte-identical ``real_dev`` /
  ``real_test`` files (same dataset revision, same split).
- ``formula``: the training-free formula baseline (``cameralogbench.evidence``) on ``real_dev`` gives the same
  answers as the recorded run.
- ``specialist``: CPU inference of a checkpoint on ``real_dev`` matches the recorded GPU evaluation of the same
  checkpoint (identified by its SHA-256). The recorded run used bfloat16 autocast on the GPU; the CPU run uses
  bfloat16 autocast too (``--precision bf16``, the default), because in float32 one checkpoint changes 4 of
  84 answers. With bf16 on both sides the answers matched exactly on all three seeds (docs/REPRODUCE.md).

    python -m camlog.reproduce specialist --ckpt camera_both.pt --annotations splits/real_dev.jsonl \
        --data-root data/CameraLogBench --out runs/reproduce_small/specialist
    python -m camlog.reproduce check --expected tests/expected --split-dir runs/reproduce_small/splits \
        --formula runs/reproduce_small/dev__formula.jsonl \
        --specialist runs/reproduce_small/specialist/preds_real_dev.jsonl --ckpt camera_both.pt
    python -m camlog.reproduce expected --runs runs --splits splits --out tests/expected   # maintainers only

``expected`` regenerates the expected files from the recorded runs (``runs/``); every number in them is read
from the file named in its ``source`` field.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

# Metrics compared between a fresh run and the recorded one (keys of ``camlog.train.summarise``).
METRICS = ("acc", "top2", "macro_acc", "not_log_detected", "said_not_log")
COUNTS = ("n_log", "n_not_log")
SPLIT_FILES = ("real_dev.jsonl", "real_test.jsonl")
SEED_RUNS = ("camera_both", "camera_both_s1", "camera_both_s2")

# Tolerances: at most one flipped clip per metric (1/65 Log clips = 0.0154) and >= 98 % / 97 % identical answers.
# Both checks matched exactly here; the slack only absorbs library-version drift (OpenCV decoding, oneDNN vs cuDNN
# bf16 rounding on near-tied clips).
FORMULA_TOL = {"metric_abs": 0.016, "min_agreement": 0.98}
SPECIALIST_TOL = {"metric_abs": 0.016, "min_agreement": 0.97}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def formula_rows(path: Path) -> list[dict]:
    """Runner-format formula results -> rows in the shape ``camlog.train.summarise`` reads (curve task only)."""
    return [{"item_id": r["item_id"], "gold": r["gold"]["primary"], "accept": r["accept_ids"],
             "pred": r.get("choice_id"), "top2": r.get("top2_ids") or []}
            for r in _jsonl(path) if r["task"] == "curve" and not r.get("dry_run")]


def summarise(rows: list[dict]) -> dict:
    """The compared metrics of a list of prediction rows (``camlog.train.summarise``, numbers only)."""
    from camlog.train import summarise as _summarise

    s = _summarise(rows)
    return {k: s[k] for k in COUNTS + METRICS if k in s}


def expectation(rows: list[dict], source: str, tolerance: dict, **extra) -> dict:
    """An expected-numbers record: metrics, every item's predicted label (model output only) and provenance."""
    return {"source": source, **extra, "metrics": summarise(rows),
            "preds": {r["item_id"]: r["pred"] for r in rows}, "tolerance": tolerance}


def compare(rows: list[dict], expected: dict) -> dict:
    """Fresh prediction rows vs an expected record -> {ok, problems, metrics, agreement}."""
    got = summarise(rows)
    exp, tol = expected["metrics"], expected["tolerance"]
    problems = []
    for k in COUNTS:
        if got.get(k) != exp.get(k):
            problems.append(f"{k}: got {got.get(k)}, expected {exp.get(k)} (different split or dataset?)")
    for k in METRICS:
        if k not in exp:
            continue
        if k not in got:
            problems.append(f"{k}: missing")
        elif abs(got[k] - exp[k]) > tol["metric_abs"] + 1e-9:
            problems.append(f"{k}: got {got[k]:.4f}, expected {exp[k]:.4f} +- {tol['metric_abs']}")
    preds = {r["item_id"]: r["pred"] for r in rows}
    common = sorted(set(preds) & set(expected["preds"]))
    agreement = sum(preds[i] == expected["preds"][i] for i in common) / len(expected["preds"])
    if agreement < tol["min_agreement"]:
        problems.append(f"agreement with the recorded predictions {agreement:.3f} < {tol['min_agreement']} "
                        f"({len(common)} of {len(expected['preds'])} items present)")
    return {"ok": not problems, "problems": problems, "metrics": got, "expected": exp,
            "agreement": round(agreement, 4), "n_items": len(expected["preds"])}


def check_split(split_dir: Path, expected: dict) -> dict:
    """SHA-256 of the rebuilt split files vs the recorded ones."""
    got = {f: sha256(split_dir / f) if (split_dir / f).is_file() else None for f in SPLIT_FILES}
    problems = [f"{f}: sha256 {got[f]} != expected {expected['sha256'][f]}" for f in SPLIT_FILES
                if got[f] != expected["sha256"][f]]
    return {"ok": not problems, "problems": problems, "sha256": got}


# ---------------------------------------------------------------- commands
def cmd_specialist(a: argparse.Namespace) -> int:
    """Inference of one checkpoint on --device: writes preds_<name>.jsonl and metrics.json like camlog.train."""
    import torch

    from camlog.model import load_checkpoint
    from camlog.train import predict_items

    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    net, _ = load_checkpoint(a.ckpt, a.device)
    rows = predict_items(net, str(a.annotations), str(a.data_root), torch.device(a.device),
                         bf16=a.precision == "bf16")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"preds_{a.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    m = {"ckpt_sha256": sha256(a.ckpt), "device": a.device, "precision": a.precision,
         "seconds": round(time.time() - t0, 1), a.name: summarise(rows)}
    (a.out / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m))
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    exp_dir: Path = a.expected
    report: dict = {}
    if a.split_dir:
        report["split"] = check_split(a.split_dir, json.loads((exp_dir / "split.json").read_text()))
    if a.formula:
        report["formula"] = compare(formula_rows(a.formula), json.loads((exp_dir / "formula_dev.json").read_text()))
    if a.specialist:
        by_ckpt = json.loads((exp_dir / "specialist_dev.json").read_text())["checkpoints"]
        digest = sha256(a.ckpt)
        if digest not in by_ckpt:
            report["specialist"] = {"ok": False, "problems": [
                f"{a.ckpt}: sha256 {digest} is not one of the recorded checkpoints "
                f"({', '.join(v['run'] for v in by_ckpt.values())})"]}
        else:
            report["specialist"] = {"run": by_ckpt[digest]["run"],
                                    **compare(_jsonl(a.specialist), by_ckpt[digest])}
    ok = bool(report) and all(r["ok"] for r in report.values())
    for name, r in report.items():
        extra = f" agreement {r['agreement']:.3f} over {r['n_items']} clips" if "agreement" in r else ""
        print(f"[{'PASS' if r['ok'] else 'FAIL'}] {name}{extra}")
        if "metrics" in r:
            for k in METRICS:
                if k in r["expected"]:
                    print(f"    {k:18s} got {r['metrics'].get(k, float('nan')):.4f}  expected {r['expected'][k]:.4f}")
        for p in r["problems"]:
            print(f"    {p}")
    # A partial run (e.g. no checkpoint at hand) passes on what it checked but says what it did not.
    not_checked = [n for n in ("split", "formula", "specialist") if n not in report]
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps({"ok": ok, "not_checked": not_checked, **report}, indent=1))
    if set(report) == {"split"}:      # `make split`: only the split was asked for, so no reproduce-small verdict
        print(f"split check: {'PASS' if ok else 'FAIL'}")
    else:
        note = f" (not checked: {', '.join(not_checked)})" if not_checked else ""
        print(f"reproduce-small: {'PASS' if ok else 'FAIL'}{note}")
    return 0 if ok else 1


def cmd_expected(a: argparse.Namespace) -> int:
    """Write tests/expected/{split,formula_dev,specialist_dev}.json from the recorded runs."""
    runs, out = a.runs, a.out
    out.mkdir(parents=True, exist_ok=True)
    split = {"source": "splits/ (python -m camlog.split, seed 20261201)",
             "sha256": {f: sha256(a.splits / f) for f in SPLIT_FILES}}
    dev_ids = {it["item_id"] for it in _jsonl(a.splits / "real_dev.jsonl") if it["task"] == "curve"}
    rows = [r for r in formula_rows(runs / "baseline/real__formula.jsonl") if r["item_id"] in dev_ids]
    formula = expectation(rows, "runs/baseline/real__formula.jsonl, real_dev curve items", FORMULA_TOL)
    ckpts = {}
    for name in SEED_RUNS:
        d = runs / "model" / name
        rows = _jsonl(d / "preds_real_dev.jsonl")
        recorded = json.loads((d / "metrics.json").read_text())["real_dev"]
        e = expectation(rows, f"runs/model/{name}/preds_real_dev.jsonl", SPECIALIST_TOL, run=name)
        mismatch = {k: (e["metrics"][k], recorded[k]) for k in e["metrics"] if e["metrics"][k] != recorded.get(k)}
        if mismatch:
            raise SystemExit(f"{name}: preds disagree with metrics.json: {mismatch}")
        ckpts[sha256(d / "ckpt.pt")] = e
    files = {"split.json": split, "formula_dev.json": formula,
             "specialist_dev.json": {"note": "keyed by the checkpoint's sha256; recorded on the GPU (bf16 autocast)",
                                     "checkpoints": ckpts}}
    for fname, obj in files.items():
        (out / fname).write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n")
        print(out / fname)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("specialist", help="run one checkpoint on an annotations file")
    s.add_argument("--ckpt", type=Path, required=True)
    s.add_argument("--annotations", type=Path, required=True)
    s.add_argument("--data-root", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--name", default="real_dev", help="split name used in the output file names")
    s.add_argument("--device", default="cpu")
    s.add_argument("--precision", choices=["bf16", "fp32"], default="bf16",
                   help="bf16 autocast (default; as the recorded GPU runs) or plain float32")
    s.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    c = sub.add_parser("check", help="compare fresh outputs with tests/expected")
    c.add_argument("--expected", type=Path, default=Path("tests/expected"))
    c.add_argument("--split-dir", type=Path)
    c.add_argument("--formula", type=Path, help="runner-format formula results on real_dev")
    c.add_argument("--specialist", type=Path, help="preds_real_dev.jsonl written by the specialist command")
    c.add_argument("--ckpt", type=Path, help="the checkpoint the specialist predictions came from")
    c.add_argument("--report", type=Path, help="write the comparison as JSON here")
    e = sub.add_parser("expected", help="regenerate tests/expected from the recorded runs (maintainers)")
    e.add_argument("--runs", type=Path, required=True)
    e.add_argument("--splits", type=Path, required=True)
    e.add_argument("--out", type=Path, default=Path("tests/expected"))
    a = ap.parse_args(argv)
    if a.cmd == "check" and a.specialist and not a.ckpt:
        ap.error("--specialist needs --ckpt")
    return {"specialist": cmd_specialist, "check": cmd_check, "expected": cmd_expected}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
