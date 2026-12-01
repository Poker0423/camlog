"""Print a markdown summary of everything under runs/: specialist ablations and agent arms (dev slice)."""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path


def models(root: Path) -> list[str]:
    L = ["", "## Specialist model (trained on synthetic renders only)", "",
         "| run | synth val (formula / exposure / camera) | real dev acc | top-2 | macro acc | not-Log detected "
         "| official synth scenes acc |",
         "|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(str(root / "runs/model/*/metrics.json"))):
        m = json.load(open(f))
        sv = " / ".join(f"{m['synth_val'][a]['acc']:.2f}" for a in ("formula", "exposure", "camera"))
        rd, ss = m.get("real_dev", {}), m.get("synth_scene", {})
        L.append(f"| {Path(f).parent.name} | {sv} | {rd.get('acc')} | {rd.get('top2')} | {rd.get('macro_acc')} | "
                 f"{rd.get('not_log_detected')} | {ss.get('acc')} |")
    return L


def agents(root: Path) -> list[str]:
    recs = {}
    for f in sorted(glob.glob(str(root / "runs/agent/dev__*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("error"):
                continue
            recs[(r["model"], r.get("effort"), r["tier"], r["item_id"], r["rotation"])] = r   # latest wins
    g = collections.defaultdict(list)
    for (model, effort, tier, _, _), r in recs.items():
        g[(model, effort, tier)].append(r)
    L = ["", "## Agent arms on the dev slice "
         "(cc_ = Claude Code, cx_ = Codex, os_ = open-weight model via function calling)", "",
         "| model | effort | arm | Log clips: acc | top-2 | not-Log detected | correct option removed: abstained "
         "| answers | tool calls / question |",
         "|---|---|---|---|---|---|---|---|---|"]
    for (model, effort, tier), rs in sorted(g.items(), key=lambda kv: tuple(map(str, kv[0]))):
        log = [r for r in rs if r["task"] == "curve" and r["gold"]["primary"] != "not_log"]
        neg = [r for r in rs if r["task"] == "curve" and r["gold"]["primary"] == "not_log"]
        ab = [r for r in rs if r["task"] == "curve_absent"]

        def mean(xs: list) -> str:
            return f"{sum(xs) / len(xs):.3f}" if xs else "-"

        L.append(f"| {model} | {effort} | {tier} | {mean([bool(r['correct']) for r in log])} | "
                 f"{mean([bool(r['top2_hit']) for r in log])} | {mean([bool(r['correct']) for r in neg])} | "
                 f"{mean([r['choice_id'] == 'undetermined' for r in ab])} | {len(rs)} | "
                 f"{mean([len(r.get('tool_calls') or []) for r in rs])} |")
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    default = Path("/mnt/qiankun/camlog") if Path("/mnt/qiankun/camlog").is_dir() else Path(".")
    ap.add_argument("--root", type=Path, default=default,
                    help="directory that holds runs/ (default: /mnt/qiankun/camlog if present, else the cwd)")
    root = ap.parse_args(argv).root
    print(chr(10).join(["", "# Summary (dev slice only; the held-out test slice has not been touched)"]
                       + models(root) + agents(root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
