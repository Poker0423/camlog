"""Error of the renderer's lookup-table encoding against the published formulas (cited in docs/architecture.md).

``camlog.synth.render.Renderer.encode`` replaces each vendor formula (``cameralogbench.curves.encode``) by a dense
table in asinh-warped linear light, interpolated linearly in float32. This script compares the two on a dense grid
over the table's whole input range and reports, per curve, the worst absolute error in 10-bit code values (only
where the formula's code value lies in [0, 1], i.e. where it can survive quantisation) and where it occurs,
separately for non-negative light and for the small negative values that sensor noise produces near black.

    python scripts/lut_error.py --out runs/analysis/lut_error.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cameralogbench import curves

from camlog.synth import render


def measure(points: int) -> dict:
    """Per-curve max |LUT - formula| (10-bit code values) on ``points`` grid samples in asinh space."""
    ren = render.Renderer("cpu", "formula")
    u = np.linspace(render._U0, render._U1, points)
    x = np.sinh(u) / render._K                                       # same warp as the table, but much finer
    lin = torch.tensor(x, dtype=torch.float32).view(1, 1, 1, -1).expand(1, 3, 1, -1).contiguous()
    out = {}
    for i, cid in enumerate(render.LOG_CLASSES):
        got = ren.encode(lin, torch.tensor([i]))[0, 0, 0].double().numpy()
        ref = np.asarray(curves.encode(cid, lin[0, 0, 0].double().numpy()), dtype=np.float64)
        ok = (ref >= 0) & (ref <= 1)
        err = np.abs(got - ref) * 1023
        err[~ok] = 0
        row = {}
        for side, mask in (("nonneg", x >= 0), ("negative", x < 0)):
            e = np.where(mask, err, 0.0)
            j = int(np.argmax(e))
            row[f"max_err_{side}_cv10"] = round(float(e[j]), 4)
            row[f"at_linear_{side}"] = float(f"{x[j]:.4g}")
        row["p99_err_cv10"] = round(float(np.percentile(err[ok], 99)), 5)
        row["code_at_xmax"] = round(float(ref[-1]), 4)
        out[cid] = row
    res = {"grid_points": points, "lut_knots": render._N, "x_range": [render._XMIN, render._XMAX],
           "quantisation_step_cv10": round(1023 / 255, 3), "curves": out}
    for side in ("nonneg", "negative"):
        worst = max(out, key=lambda c: out[c][f"max_err_{side}_cv10"])
        res[f"worst_{side}"] = {"curve": worst, "max_err_cv10": out[worst][f"max_err_{side}_cv10"],
                                "at_linear": out[worst][f"at_linear_{side}"]}
    res["curves_code_at_xmax_below_1"] = sorted(c for c in out if out[c]["code_at_xmax"] < 1)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/analysis/lut_error.json"))
    ap.add_argument("--points", type=int, default=20_000_001)
    a = ap.parse_args(argv)
    res = measure(a.points)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "curves"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
