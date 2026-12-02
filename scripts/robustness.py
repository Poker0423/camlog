"""Robustness of the frozen specialist to delivery degradations (dev slice and synthetic sets only).

    python scripts/robustness.py evaluate --runs runs --data-root data/CameraLogBench --splits splits
        # -> runs/robustness/results.json (GPU if >= 12 GB free, else CPU; ~10 min on an RTX 5090)
    python scripts/robustness.py report --results runs/robustness/results.json
        # -> docs/tables/robustness.md, docs/stats/robustness.json, docs/figures/robustness.{png,svg}
    python scripts/robustness.py report --results runs/robustness/results.json --check   # exit 1 if stale

``evaluate`` runs the five seed checkpoints of the frozen config (``runs/model/camera_both``, ``_s1`` ... ``_s4``)
on real_dev, synth_scene and reencode, once clean and once per level of each degradation in
``camlog.degrade.LEVELS`` (JPEG, H.264, downscaling, noise, exposure, a display contrast curve), one knob at a
time. A degradation is applied to the full-resolution frame, before the model's own resize to 384x216, exactly
where a re-delivered file would differ. Every random draw has a fixed seed (``--seed``), so a rerun gives the same
frames. Clips are scored like ``camlog.train.predict_items`` (mean of the frames' log-softmax, bfloat16 autocast,
one forward pass per clip), so the clean condition must reproduce the recorded ``preds_<set>.jsonl``; the
agreement is stored and printed. The test slice is never read: a set whose name or file contains "test" is refused.

``report`` turns the stored predictions into Log accuracy, not-Log recall, the share of Log clips called
"not Log" and the share of clips whose answer changed from the clean one, each as mean and sample sd over the
five seeds (training noise only, not clip-sampling error).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from camlog import degrade  # noqa: E402

TABLE = ROOT / "docs" / "tables" / "robustness.md"
STATS = ROOT / "docs" / "stats" / "robustness.json"
FIGURES = ROOT / "docs" / "figures"
RESULTS = Path("runs") / "robustness" / "results.json"
SETS = ("real_dev", "synth_scene", "reencode")
KINDS = tuple(degrade.LEVELS)
MIN_FREE_GB = 12.0
TITLE = {"jpeg": "JPEG re-save", "h264": "H.264 intra frame", "downscale": "Downscaling", "noise": "Code-value noise",
         "exposure": "Exposure shift", "contrast": "Display contrast curve"}


def _seed_spread():
    spec = importlib.util.spec_from_file_location("seed_spread", Path(__file__).with_name("seed_spread.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ss = _seed_spread()


def label(kind: str, level: float | None) -> str:
    """Short display label of one condition (``clean`` for the neutral level)."""
    if level is None or level == degrade.NEUTRAL[kind]:
        return "clean"
    return {"jpeg": f"q{level:g}", "h264": f"CRF {level:g}", "downscale": f"1/{level:g}", "noise": f"sd {level:g}",
            "exposure": f"{level:+g} EV", "contrast": f"{level:g}"}[kind]


def conditions(kinds: tuple[str, ...] = KINDS) -> list[tuple[str, float | None]]:
    """("clean", None) followed by every (degradation, level) of ``camlog.degrade.LEVELS`` for ``kinds``."""
    return [("clean", None)] + [(k, v) for k in kinds for v in degrade.LEVELS[k]]


def cond_key(kind: str, level: float | None) -> str:
    return "clean" if kind == "clean" else f"{kind}:{level:g}"


# ---------------------------------------------------------------------------------------------------- evaluate
def guard(name: str, path: Path) -> None:
    """Refuse anything that looks like the test slice: this study is dev / synthetic only."""
    if "test" in name.lower() or "test" in path.name.lower():
        raise SystemExit(f"{name}={path}: refusing a test-slice input; robustness uses real_dev and synthetic sets")


def load_items(path: Path) -> list[dict]:
    """The ``curve`` items of an annotations file."""
    return [it for it in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
            if it["task"] == "curve"]


def frame_paths(it: dict) -> list[str]:
    inp = it["input"]
    return inp.get("frames_webp") or [inp["image_webp"]]


def pick_device(requested: str) -> str:
    """``auto``: CUDA if a device has at least MIN_FREE_GB free (the GPU is shared), else CPU."""
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free / 2**30 >= MIN_FREE_GB:
            return "cuda"
        print(f"only {free / 2**30:.1f} GB free on the GPU (< {MIN_FREE_GB:g}); using the CPU", file=sys.stderr)
    return "cpu"


def degraded_inputs(frames: dict[str, np.ndarray], curve_of: dict[str, str], kind: str, level: float | None,
                    seed: int, workers: int) -> dict[str, np.ndarray]:
    """{frame path: [3,H,W] uint8 model input} for one condition: degrade at full resolution, then the model's
    area resize (``camlog.model.load_frame``). Noise is seeded per (seed, frame, level), independent of order."""
    import cv2

    from camlog.model import H, W

    cond = cond_key(kind, level)

    def one(path: str) -> tuple[str, np.ndarray]:
        img = frames[path]
        if kind != "clean":
            curve = curve_of[path]
            if kind == "exposure" and curve not in degrade.exposure_curves():
                pass                                           # no transfer function (e.g. undetermined): as is
            else:
                rng = np.random.default_rng([seed, zlib.crc32(path.encode()), zlib.crc32(cond.encode())])
                img = degrade.apply(img, kind, level, curve=curve, rng=rng)
        small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        return path, np.ascontiguousarray(small.transpose(2, 0, 1))

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one, list(frames)))


def predict(net, items: list[dict], inputs: dict[str, np.ndarray], device: str, classes: list[str]) -> list[list]:
    """[top-1, top-2] per item, scored like ``camlog.train.predict_items`` (one bf16 forward pass per clip)."""
    import torch
    import torch.nn.functional as F

    from camlog.train import _autocast

    out = []
    dev = torch.device(device)
    with torch.no_grad():
        for it in items:
            q = torch.from_numpy(np.stack([inputs[p] for p in frame_paths(it)])).to(dev).float()
            with _autocast(dev, True):
                logp = F.log_softmax(net(q).float(), 1)
            order = torch.argsort(logp.mean(0), descending=True)[:2].tolist()
            out.append([classes[order[0]], classes[order[1]]])
    return out


def evaluate(a: argparse.Namespace) -> int:
    import cv2
    import torch

    from camlog.model import load_checkpoint
    from camlog.synth.render import CLASSES

    t0 = time.time()
    runs = list(a.models or ss.RUNS)
    specs = dict(s.split("=", 1) for s in a.sets) if a.sets else {
        "real_dev": str(Path(a.splits) / "real_dev.jsonl"),
        "synth_scene": str(Path(a.data_root) / "annotations" / "synth_scene.jsonl"),
        "reencode": str(Path(a.data_root) / "annotations" / "reencode.jsonl")}
    for name, p in specs.items():
        guard(name, Path(p))
    items = {name: load_items(Path(p)) for name, p in specs.items()}
    curve_of: dict[str, str] = {}
    for its in items.values():
        for it in its:
            for p in frame_paths(it):
                curve_of[p] = it["gold"]["primary"]
    print(f"loading {len(curve_of)} frames of {sum(map(len, items.values()))} clips", file=sys.stderr, flush=True)

    def read(p: str) -> tuple[str, np.ndarray]:
        bgr = cv2.imread(str(Path(a.data_root) / p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(Path(a.data_root) / p)
        return p, np.ascontiguousarray(bgr[..., ::-1])

    with ThreadPoolExecutor(a.workers) as pool:
        frames = dict(pool.map(read, sorted(curve_of)))
    device = pick_device(a.device)
    kinds = tuple(a.kinds)
    if "h264" in kinds and not degrade.has_ffmpeg():
        raise SystemExit("the h264 sweep needs an ffmpeg binary with libx264 on PATH")
    nets = {}
    for r in runs:
        net, ck_classes = load_checkpoint(Path(a.runs) / "model" / r / "ckpt.pt", device)
        if list(ck_classes) != CLASSES:
            raise SystemExit(f"{r}: checkpoint classes differ from camlog.synth.render.CLASSES")
        nets[r] = net.to(memory_format=torch.channels_last)

    preds: dict[str, dict] = {}
    for kind, level in conditions(kinds):
        tc = time.time()
        inputs = degraded_inputs(frames, curve_of, kind, level, a.seed, a.workers)
        key = cond_key(kind, level)
        preds[key] = {r: {s: predict(net, items[s], inputs, device, CLASSES) for s in items} for r, net in nets.items()}
        print(f"{key:14s} {time.time() - tc:5.1f} s", file=sys.stderr, flush=True)

    agreement = {}
    for r in runs:
        agreement[r] = {}
        for s in items:
            rec = Path(a.runs) / "model" / r / f"preds_{s}.jsonl"
            if rec.is_file():
                old = {row["item_id"]: row["pred"] for row in map(json.loads, rec.read_text().splitlines())}
                new = [p[0] for p in preds["clean"][r][s]]
                agreement[r][s] = [sum(old.get(it["item_id"]) == n for it, n in zip(items[s], new, strict=True)),
                                   len(new)]
    print("clean vs recorded predictions (agree / clips):", json.dumps(agreement), file=sys.stderr)
    no_curve = {s: sum(it["gold"]["primary"] not in degrade.exposure_curves() for it in its)
                for s, its in items.items()}
    res = {"meta": {"runs": runs, "seeds": [ss.SEED_OF.get(r) for r in runs], "device": device, "bf16": True,
                    "seed": a.seed, "levels": {k: list(degrade.LEVELS[k]) for k in kinds},
                    "sets": {s: {"annotations": Path(p).name, "clips": len(items[s]),
                                 "frames": sum(len(frame_paths(it)) for it in items[s]),
                                 "exposure_unchanged_clips": no_curve[s]} for s, p in specs.items()},
                    "clean_agreement_with_recorded": agreement, "minutes": round((time.time() - t0) / 60, 1)},
           "items": {s: [{"item_id": it["item_id"], "gold": it["gold"]["primary"],
                          "accept": it["gold"].get("accept") or [it["gold"]["primary"]]} for it in its]
                     for s, its in items.items()},
           "preds": preds}
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite or a new --out (recorded outputs are never replaced)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(f"wrote {out} ({res['meta']['minutes']} min on {device})", file=sys.stderr)
    return 0


# ------------------------------------------------------------------------------------------------------ report
def summaries(res: dict, key: str, s: str) -> list[dict]:
    """``camlog.train.summarise`` of one condition and set, per run."""
    from camlog.train import summarise

    out = []
    for r in res["meta"]["runs"]:
        rows = [{**it, "pred": p[0], "top2": p} for it, p in zip(res["items"][s], res["preds"][key][r][s],
                                                                    strict=True)]
        out.append(summarise(rows))
    return out


def changed(res: dict, key: str, s: str) -> list[float]:
    """Per run: the share of clips (Log and not-Log) whose top-1 answer differs from the clean one."""
    return [float(np.mean([p[0] != c[0] for p, c in zip(res["preds"][key][r][s], res["preds"]["clean"][r][s],
                                                         strict=True)])) for r in res["meta"]["runs"]]


def analyse(res: dict) -> dict:
    """{sets: {set: {n_log, n_not_log, kinds: {kind: [row per level, clean first]}}}} with seed spreads."""
    out: dict = {"runs": res["meta"]["runs"], "seeds": res["meta"]["seeds"], "seed": res["meta"]["seed"],
                 "device": res["meta"]["device"], "levels": res["meta"]["levels"],
                 "clean_agreement_with_recorded": res["meta"]["clean_agreement_with_recorded"], "sets": {}}
    agree = [v for r in out["clean_agreement_with_recorded"].values() for v in r.values()]
    out["clean_agreement_total"] = [sum(v[0] for v in agree), sum(v[1] for v in agree)]
    for s in res["items"]:
        clean = summaries(res, "clean", s)
        d = {"n_log": clean[0]["n_log"], "n_not_log": clean[0].get("n_not_log", 0),
             "exposure_unchanged_clips": res["meta"]["sets"][s]["exposure_unchanged_clips"], "kinds": {}}
        for kind in res["meta"]["levels"]:
            rows = []
            for level in [None] + res["meta"]["levels"][kind]:
                key = "clean" if level is None else cond_key(kind, level)
                sm = clean if level is None else summaries(res, key, s)
                row = {"level": "clean" if level is None else f"{level:g}", "label": label(kind, level)}
                if d["n_log"]:
                    row["acc"] = ss.spread([ss.exact(m, "acc") for m in sm])
                    row["said_not_log"] = ss.spread([round(m["said_not_log"] * m["n_log"]) / m["n_log"] for m in sm])
                if d["n_not_log"]:
                    row["not_log_recall"] = ss.spread([ss.exact(m, "not_log_detected") for m in sm])
                row["changed"] = ss.spread(changed(res, key, s))
                rows.append(row)
            d["kinds"][kind] = rows
        out["sets"][s] = d
    return out


def _pm(sp: dict | None) -> str:
    return "n/a" if sp is None else f"{sp['mean']:.3f} ± {sp['sd']:.3f}"


def render(st: dict) -> str:
    """The markdown table: one section per set, one row per (degradation, level)."""
    n = len(st["runs"])
    ok, tot = st["clean_agreement_total"]
    lines = ["# Specialist robustness to delivery degradations (dev slice and synthetic sets only)", "",
             "Generated by `scripts/robustness.py report` from `runs/robustness/results.json` (written by "
             f"`scripts/robustness.py evaluate`). {n} seed checkpoints of the frozen config "
             f"(`{'`, `'.join(st['runs'])}`), "
             f"one degradation at a time, applied to the full-resolution frame before the model's resize; fixed "
             f"random seed {st['seed']}. Values are mean ± sample sd over the {n} seeds (training noise only, not "
             "clip-sampling error). The test slice was not used.", "",
             f"Clean condition vs the recorded predictions (`runs/model/<run>/preds_<set>.jsonl`): {ok} of {tot} "
             "clip answers identical.", "",
             "Columns: **Log acc** over Log clips with a formula class; **not-Log recall**: share of not-Log clips "
             "answered \"not Log\"; **Log → not Log**: share of Log clips answered \"not Log\"; **changed**: share of "
             "all clips whose answer differs from the clean answer of the same seed."]
    for s, d in st["sets"].items():
        lines += ["", f"## {s} ({d['n_log']} Log / {d['n_not_log']} not-Log clips)", "",
                  "| degradation | level | Log acc | not-Log recall | Log → not Log | changed |",
                  "|---|---|---|---|---|---|"]
        clean = next(iter(d["kinds"].values()))[0]
        lines.append(f"| none | clean | {_pm(clean.get('acc'))} | {_pm(clean.get('not_log_recall'))} | "
                     f"{_pm(clean.get('said_not_log'))} | 0 |")
        for kind, rows in d["kinds"].items():
            for row in rows[1:]:
                lines.append(f"| {TITLE[kind]} | {row['label']} | {_pm(row.get('acc'))} | "
                             f"{_pm(row.get('not_log_recall'))} | {_pm(row.get('said_not_log'))} | "
                             f"{_pm(row['changed'])} |")
        if d["exposure_unchanged_clips"]:
            lines += ["", f"{d['exposure_unchanged_clips']} clip(s) have a gold answer without a transfer function "
                      "(e.g. undetermined) and are left unchanged by the exposure shift."]
    lines += ["", "Levels: JPEG quality (OpenCV, 4:2:0); x264 CRF of one intra frame (yuv420p); delivery width "
              "1/2, 1/4, 1/8 (1/8 of 1920 px is below the model's 384 px input); white Gaussian noise sd in 8-bit "
              "code values; exposure in stops through the clip's gold transfer function (BT.709 for not-Log); "
              "blend weight of a tanh S-curve (mid-tone gain 1.66 at 1). Definitions: `camlog/degrade.py`."]
    return "\n".join(lines) + "\n"


TICK = {"jpeg": lambda r: r["label"].lstrip("q"), "h264": lambda r: r["label"].replace("CRF ", ""),
        "downscale": lambda r: r["label"], "noise": lambda r: r["label"].replace("sd ", ""),
        "exposure": lambda r: "0" if r["label"] == "clean" else r["label"].replace(" EV", "").replace("-", "−"),
        "contrast": lambda r: r["label"]}
UNIT = {"jpeg": "JPEG quality", "h264": "x264 CRF", "downscale": "delivered width", "noise": "sd (8-bit codes)",
        "exposure": "stops (EV)", "contrast": "S-curve weight"}
SERIES = {"real_dev": ("#2a78d6", "o"), "synth_scene": ("#f47230", "s"), "reencode": ("#00b894", "^")}


def figure(st: dict, out: Path) -> None:
    """Small multiples: one column per degradation, Log accuracy (top row) and not-Log recall (bottom row), the
    three sets as lines with a +-1 sd band over seeds; y shared along each row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from camlog.figures import GRID, INK, INK2, SURFACE, _save, _style

    kinds = list(st["levels"])
    fig, axes = plt.subplots(2, len(kinds), figsize=(1.75 * len(kinds) + 0.6, 4.4), facecolor=SURFACE,
                             sharey="row")
    metrics = (("acc", "Log accuracy"), ("not_log_recall", "not-Log recall"))
    lo_hi: dict[str, list[float]] = {m: [1.0, 0.0] for m, _ in metrics}
    for j, kind in enumerate(kinds):
        for i, (m, ylab) in enumerate(metrics):
            ax = axes[i, j]
            _style(ax)
            ax.xaxis.grid(False)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8)
            for s, d in st["sets"].items():
                rows = d["kinds"][kind]
                if kind == "exposure":       # put clean (0 EV) in the middle of the sweep
                    rows = sorted(rows, key=lambda r: 0.0 if r["level"] == "clean" else float(r["level"]))
                if m not in rows[0]:
                    continue
                color, marker = SERIES.get(s, (INK2, "o"))
                x = np.arange(len(rows))
                mean = np.array([r[m]["mean"] for r in rows])
                sd = np.array([r[m]["sd"] for r in rows])
                lo_hi[m] = [min(lo_hi[m][0], float((mean - sd).min())), max(lo_hi[m][1], float((mean + sd).max()))]
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
                ax.plot(x, mean, "-", color=color, linewidth=2, label=s)
                ax.plot(x, mean, marker, color=color, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.set_xticks(np.arange(len(rows)), [TICK[kind](r) for r in rows], fontsize=7.5)
            if i == 0:
                ax.set_title(TITLE[kind], color=INK, fontsize=9.5, loc="left")
            else:
                ax.set_xlabel(UNIT[kind], color=INK2, fontsize=8)
            if j == 0:
                ax.set_ylabel(ylab, color=INK2, fontsize=9)
    step = 0.05
    for i, (m, _) in enumerate(metrics):      # one y range per row (shared), fitted to the data, within [0, 1]
        lo = max(0.0, np.floor(lo_hi[m][0] / step) * step - (step if m == "acc" else 0))
        axes[i, 0].set_ylim(0.0 if m == "acc" else lo, min(1.0, np.ceil(lo_hi[m][1] / step) * step) + 0.005)
    n = len(st["runs"])
    fig.suptitle(f"Specialist under delivery degradations: mean of {n} seeds, band = ±1 sd (dev and synthetic "
                 "sets only)", color=INK, fontsize=10.5, x=0.01, ha="left", y=1.0)
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=len(labs), frameon=False,
               fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, "robustness")


def report(a: argparse.Namespace) -> int:
    res = json.loads(Path(a.results).read_text())
    for s in res["items"]:
        guard(s, Path(res["meta"]["sets"][s]["annotations"]))
    st = analyse(res)
    want = {a.table: render(st), a.stats: json.dumps(st, indent=1) + "\n"}
    if a.check:
        stale = [str(p) for p, text in want.items() if not p.is_file() or p.read_text() != text]
        for p in stale:
            print(f"{p} differs from {a.results} (run scripts/robustness.py report)")
        return 1 if stale else 0
    for p, text in want.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    figure(st, a.figures)
    print(f"wrote {a.table}, {a.stats}, {a.figures}/robustness.{{png,svg}}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate", help="run the seed checkpoints on every condition (GPU or CPU)")
    ev.add_argument("--runs", default=os.environ.get("CAMLOG_RUNS", "runs"), help="directory with model/<run>/ckpt.pt")
    ev.add_argument("--data-root", default=os.environ.get("CAMLOG_DATA_ROOT", "data/CameraLogBench"))
    ev.add_argument("--splits", default="splits", help="directory with real_dev.jsonl")
    ev.add_argument("--models", nargs="+", default=None,
                    help="run names under <runs>/model (default: the five seeds of the frozen config); "
                         "scripts/v2_dev.py uses this for the v2 variants")
    ev.add_argument("--sets", nargs="*", default=None,
                    help="name=annotations.jsonl (default: real_dev, synth_scene, reencode)")
    ev.add_argument("--device", default="auto",
                    help=f"auto (CUDA with >= {MIN_FREE_GB:g} GB free, else cpu), cuda, cpu")
    ev.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS, help="degradations to sweep")
    ev.add_argument("--seed", type=int, default=0, help="seed of the noise draws")
    ev.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ev.add_argument("--out", default=str(RESULTS))
    ev.add_argument("--overwrite", action="store_true", help="replace an existing --out")
    rp = sub.add_parser("report", help="tables, statistics and figure from results.json")
    rp.add_argument("--results", default=str(RESULTS))
    rp.add_argument("--table", type=Path, default=TABLE)
    rp.add_argument("--stats", type=Path, default=STATS)
    rp.add_argument("--figures", type=Path, default=FIGURES)
    rp.add_argument("--check", action="store_true", help="do not write; exit 1 if table or stats are out of date")
    a = ap.parse_args(argv)
    return evaluate(a) if a.cmd == "evaluate" else report(a)


if __name__ == "__main__":
    sys.exit(main())
