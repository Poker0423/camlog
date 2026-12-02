"""Report figures from the JSON written by ``camlog.analysis`` (static PNG + SVG, light surface).

    python -m camlog.figures runs/analysis/test.json --out docs/figures
    python -m camlog.figures runs/analysis/dev.json --split dev --prefix dev_ --out docs/figures

A stats file written with ``camlog.analysis --usage`` also gets ``usage``: latency, tool calls and input tokens
per agent system.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE = "#2a78d6"
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
LABEL = {"formula:formula": "Formula baseline", "specialist:seeds": "Specialist (3 seeds)",
         "specialist:camera_both": "Specialist (seed 0)",
         "opus:view": "Opus · view only", "opus:full": "Opus · measurement tools",
         "opus:expert": "Opus · tools + specialist",
         "sol:view": "Sol · view only", "sol:full": "Sol · measurement tools",
         "sol:expert": "Sol · tools + specialist"}
SHORT = {"apple_log": "Apple Log", "apple_log2": "Apple Log 2", "arri_logc3": "LogC3", "arri_logc4": "LogC4",
         "bmd_film_gen5": "BMD Film 5", "canon_clog2": "C-Log2", "canon_clog3": "C-Log3", "dji_dlog": "D-Log",
         "dji_dlogm": "D-Log M", "fuji_flog2": "F-Log2", "fuji_flog2c": "F-Log2 C", "kine_log3": "Kine Log3",
         "nikon_nlog": "N-Log", "red_log3g10": "Log3G10", "sony_slog3": "S-Log3", "not_log": "not Log",
         "undetermined": "undetermined", "ERR": "error"}


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def accuracy(res: dict, out: Path, systems: list[str], prefix: str = "", split: str = "test") -> None:
    S = [s for s in systems if s in res["systems"]][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(S) + 1.1), facecolor=SURFACE)
    _style(ax)
    for i, s in enumerate(S):
        m, lo, hi = res["systems"][s]["log_acc"]
        ax.plot([lo, hi], [i, i], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(m, i, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(hi + 0.008, i, f"{m:.3f}", va="center", fontsize=9, color=INK)
    chance = 1 / 16
    ax.axvline(chance, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_ylim(-0.8, len(S) - 0.5)
    ax.text(chance + 0.003, -0.7, "chance (1/16)", fontsize=8, color=INK2, va="bottom")
    ax.set_yticks(range(len(S)), [LABEL.get(s, s) for s in S], color=INK, fontsize=9)
    ax.set_xlim(0, max(res["systems"][s]["log_acc"][2] for s in S) + 0.06)
    ax.set_xlabel("Accuracy on Log clips (95 % bootstrap CI)", color=INK2, fontsize=9)
    ax.set_title(f"Real {split} slice, {res['n_log']} Log clips", color=INK, fontsize=11, loc="left")
    _save(fig, out, prefix + "accuracy_ci")


def differences(res: dict, out: Path, prefix: str = "") -> None:
    P = list(res["pairs"].items())[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(P) + 1.1), facecolor=SURFACE)
    _style(ax)
    # Holm-adjusted p (camlog.analysis.holm) when the stats have it; older stats files only have the raw p.
    holm = all("p_holm" in d for _, d in P)
    for i, (_k, d) in enumerate(P):
        p, name = (d["p_holm"], "p_Holm") if holm else (d["p"], "p")
        sig = p < 0.05 if holm else d["lo"] > 0 or d["hi"] < 0
        c = BLUE if sig else INK2
        ax.plot([d["lo"], d["hi"]], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.plot(d["diff"], i, "o", color=c if sig else SURFACE, markersize=8, markeredgecolor=c,
                markeredgewidth=2)
        p_txt = f"{name}<0.001" if p < 0.001 else f"{name}={p:.3f}"
        # right of the CI, and never across the zero line
        ax.text(max(d["hi"], 0) + 0.006, i, f"{d['diff']:+.3f}  " + p_txt, va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK, linewidth=1)
    names = [" − ".join(LABEL.get(x, x) for x in k.split(" - ")) for k, _ in P]
    ax.set_yticks(range(len(P)), names, color=INK, fontsize=8.5)
    hi = max(max(d["hi"], 0) for _, d in P)
    ax.set_xlim(min(-0.08, min(d["lo"] for _, d in P) - 0.01), hi + (0.13 if holm else 0.1))
    filled = "Holm-adjusted p < 0.05" if holm else "CI excludes 0"
    ax.set_xlabel(f"Paired difference in Log accuracy (95 % CI; filled = {filled})", color=INK2, fontsize=9)
    ax.set_title("Which differences are real", color=INK, fontsize=11, loc="left")
    _save(fig, out, prefix + "paired_differences")


def confusions(res: dict, out: Path, systems: list[str], prefix: str = "") -> None:
    S = [s for s in systems if s in res["systems"]]
    golds = sorted({k.split("|")[0] for s in S for k in res["systems"][s]["confusion"]},
                   key=lambda g: (g == "not_log", g))
    preds = sorted({k.split("|")[1] for s in S for k in res["systems"][s]["confusion"]},
                   key=lambda p: (p in ("not_log", "undetermined", "ERR"), p))
    cols = 2
    rows = (len(S) + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.4 * rows), facecolor=SURFACE)
    for ax, s in zip(np.atleast_1d(axes).ravel(), S, strict=False):
        conf = res["systems"][s]["confusion"]
        M = np.array([[conf.get(f"{g}|{p}", 0) for p in preds] for g in golds], float)
        M = M / np.maximum(M.sum(1, keepdims=True), 1)
        ax.imshow(M, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
        for i in range(len(golds)):
            for j in range(len(preds)):
                if M[i, j] >= 0.15:
                    ax.text(j, i, f"{M[i, j]:.0%}"[:-1], ha="center", va="center", fontsize=6.5,
                            color="#ffffff" if M[i, j] > 0.5 else INK)
                if golds[i] == preds[j]:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor=INK2, linewidth=.6))
        ax.set_xticks(range(len(preds)), [SHORT.get(p, p) for p in preds], rotation=60, ha="right", fontsize=7,
                      color=INK2)
        ax.set_yticks(range(len(golds)), [SHORT.get(g, g) for g in golds], fontsize=7, color=INK2)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        acc = res["systems"][s]["log_acc"][0]
        ax.set_title(f"{LABEL.get(s, s)} (Log acc {acc:.3f})", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("predicted", color=INK2, fontsize=8)
        ax.set_ylabel("gold", color=INK2, fontsize=8)
    for ax in np.atleast_1d(axes).ravel()[len(S):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices, row-normalised (% of each gold curve's answers; outlined = correct)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, out, prefix + "confusions")


def usage(res: dict, out: Path, systems: list[str], prefix: str = "") -> None:
    """Median and quartiles per agent system of latency, tool calls and input tokens (one axis per measure)."""
    U = res["usage"]
    S = [s for s in systems if s in U][::-1]
    panels = [("latency_s", "Latency per call (s)", 1.0), ("tool_calls", "Tool calls per call", 1.0),
              ("input_tokens", "Input tokens per call (k)", 1e-3)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 0.42 * len(S) + 1.3), facecolor=SURFACE, sharey=True)
    for ax, (key, xlabel, scale) in zip(axes, panels, strict=True):
        _style(ax)
        for i, s in enumerate(S):
            d = U[s][key]
            if d is None:
                continue
            ax.plot([d["q25"] * scale, d["q75"] * scale], [i, i], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot(d["median"] * scale, i, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE,
                    markeredgewidth=2)
            ax.text(d["q75"] * scale, i + 0.28, f"{d['median'] * scale:.0f}", ha="right", fontsize=8, color=INK)
        ax.set_xlim(0, max(U[s][key]["q75"] * scale for s in S if U[s][key]) * 1.15)
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    axes[0].set_yticks(range(len(S)), [LABEL.get(s, s) for s in S], color=INK, fontsize=9)
    axes[0].set_ylim(-0.6, len(S) - 0.3)
    fig.suptitle("Cost of an answer: median (dot) and quartiles (bar) over calls; latency excludes retried calls "
                 "and usage-cap waits", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, out, prefix + "usage")


DEFAULT = ["formula:formula", "specialist:seeds", "opus:view", "opus:full", "opus:expert",
           "sol:view", "sol:full", "sol:expert"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stats", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--prefix", default="", help="file-name prefix, e.g. dev_")
    ap.add_argument("--split", default="test", help="slice name for the figure titles")
    a = ap.parse_args(argv)
    res = json.loads(a.stats.read_text())
    accuracy(res, a.out, DEFAULT, a.prefix, a.split)
    differences(res, a.out, a.prefix)
    confusions(res, a.out, [s for s in DEFAULT if s != "formula:formula"], a.prefix)
    if res.get("usage"):
        usage(res, a.out, DEFAULT, a.prefix)
    print("figures ->", a.out)


if __name__ == "__main__":
    main()
