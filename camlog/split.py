"""Split the official ``real`` subset into a development slice and a held-out test slice.

The benchmark ships test data only. Everything we tune (prompts, tools, model selection, thresholds) is
tuned on ``real_dev``; ``real_test`` is evaluated once at the end. The split is by clip, stratified by the
gold curve, and a graded "not Log" negative always goes to the side of the clip it was graded from.

    python -m camlog.split --annotations data/CameraLogBench/annotations/real.jsonl --out-dir splits
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dev-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args(argv)

    items = [json.loads(line) for line in open(a.annotations, encoding="utf-8") if line.strip()]
    by_clip = collections.defaultdict(list)
    for it in items:
        by_clip[it["clip_id"]].append(it)
    curve_of, graded_from = {}, {}
    for cid, its in by_clip.items():
        main_item = next(it for it in its if it["task"] == "curve")
        src = (main_item.get("meta") or {}).get("graded_from")
        if src:
            graded_from[cid] = src
        else:
            curve_of[cid] = main_item["gold"]["primary"]

    rng = random.Random(a.seed)
    by_curve = collections.defaultdict(list)
    for cid, cur in sorted(curve_of.items()):
        by_curve[cur].append(cid)
    dev = set()
    for _cur, cids in sorted(by_curve.items()):
        rng.shuffle(cids)
        dev.update(cids[:max(1, round(len(cids) * a.dev_fraction))])
    for cid, src in graded_from.items():
        if src in dev:
            dev.add(cid)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts = {"real_dev": [it for it in items if it["clip_id"] in dev],
             "real_test": [it for it in items if it["clip_id"] not in dev]}
    for name, its in parts.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for it in its:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    summary = {"seed": a.seed, "dev_fraction": a.dev_fraction}
    for name, its in parts.items():
        clips = {it["clip_id"] for it in its}
        summary[name] = {"clips": len(clips), "items": len(its),
                         "log_clips_per_curve": dict(collections.Counter(curve_of[c] for c in clips if c in curve_of)),
                         "graded_negatives": sum(c in graded_from for c in clips)}
    (out / "split_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
