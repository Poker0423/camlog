"""Training sources: Poly Haven HDRIs (CC0) -> scene-linear perspective crops.

Two steps, both resumable:

    python -m camlog.synth.sources fetch --out data_train/hdri \\
        --exclude-annotations data/CameraLogBench/annotations/synth_scene.jsonl
    python -m camlog.synth.sources crops --hdri data_train/hdri --out data_train/crops

``fetch`` downloads the 2k .hdr panoramas (linear Rec.709), skipping every asset the benchmark's own
synthetic test set was built from, so that set stays a clean test.
``crops`` cuts random pinhole views (yaw, pitch, field of view) out of each panorama, scales each one so its
log-average luminance is 0.18, and stores them as float16 arrays: ``train.npy`` / ``val.npy`` (split by
panorama, never by crop) plus the source id of every crop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np

API = "https://api.polyhaven.com"
UA = {"User-Agent": "camlog-research/0.1"}
H, W = 216, 384
LUMA = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)  # BGR order


def _get(url: str, timeout: int = 120) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _fetch_one(asset: str, out: Path) -> dict:
    dst = out / f"{asset}.hdr"
    info = json.loads(_get(f"{API}/files/{asset}"))["hdri"]["2k"]["hdr"]
    if not (dst.is_file() and dst.stat().st_size == info["size"]):
        for attempt in range(4):
            try:
                data = _get(info["url"], 300)
                if len(data) == info["size"]:
                    tmp = dst.with_suffix(".part")
                    tmp.write_bytes(data)
                    tmp.rename(dst)
                    break
            except Exception:  # noqa: BLE001 - retried
                if attempt == 3:
                    raise
    return {"asset": asset, "file": dst.name, "size": info["size"], "licence": "CC0", "url": info["url"]}


def fetch(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assets = sorted(json.loads(_get(f"{API}/assets?t=hdris")))
    excluded = set()
    for ann in a.exclude_annotations or []:
        used = {(json.loads(line).get("meta") or {}).get("scene_source", "")
                for line in open(ann, encoding="utf-8") if line.strip()}
        excluded |= {x for x in assets if any(x in u for u in used)}
    todo = [x for x in assets if x not in excluded][: a.max or None]
    print(f"{len(assets)} HDRIs listed, {len(excluded)} used by the benchmark and skipped, fetching {len(todo)}",
          flush=True)
    rows, failed = [], []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_fetch_one, x, out): x for x in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as e:  # noqa: BLE001
                failed.append((futs[f], repr(e)))
            if i % 50 == 0:
                print(f"{i}/{len(todo)} ok={len(rows)} failed={len(failed)}", flush=True)
    rows.sort(key=lambda r: r["asset"])
    (out / "sources.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "excluded.json").write_text(json.dumps(sorted(excluded)))
    print(f"done: {len(rows)} files, {len(failed)} failed {failed[:5]}", flush=True)


def _view(pano: np.ndarray, yaw: float, pitch: float, hfov: float, h: int = H, w: int = W) -> np.ndarray:
    """Pinhole view (h x w, default the training size H x W) of an equirectangular panorama; angles in radians."""
    ph, pw = pano.shape[:2]
    f = (w / 2) / math.tan(hfov / 2)
    xs, ys = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    d = np.stack([xs, -ys, np.full_like(xs, f, dtype=np.float64)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    cp, sp = math.cos(pitch), math.sin(pitch)
    y = d[..., 1] * cp + d[..., 2] * sp
    z = -d[..., 1] * sp + d[..., 2] * cp
    lon = np.arctan2(d[..., 0], z) + yaw
    lat = np.arcsin(np.clip(y, -1, 1))
    mx = ((lon / (2 * math.pi) + 0.5) % 1.0) * pw - 0.5
    my = (0.5 - lat / math.pi) * ph - 0.5
    return cv2.remap(pano, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _crops_one(args) -> tuple[str, np.ndarray | None]:
    path, k = args
    asset = Path(path).stem
    pano = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if pano is None or pano.ndim != 3:
        return asset, None
    pano = np.nan_to_num(pano[..., :3].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    rng = np.random.default_rng(int(hashlib.sha1(asset.encode()).hexdigest()[:8], 16))
    out = []
    for _ in range(k * 6):
        if len(out) == k:
            break
        v = _view(pano, rng.uniform(-math.pi, math.pi), float(np.clip(rng.normal(0, 0.2), -0.5, 0.5)),
                  math.radians(rng.uniform(45, 90)))
        lum = np.maximum(v @ LUMA, 1e-6)
        ll = np.log(lum)
        if ll.std() < 0.25:          # featureless view (clear sky, blank wall)
            continue
        v = v * (0.18 / math.exp(float(ll.mean())))
        out.append(np.clip(v[..., ::-1], -100, 6e4).astype(np.float16))  # RGB
    return asset, (np.stack(out) if out else None)


def crops(a: argparse.Namespace) -> None:
    files = sorted(str(p) for p in Path(a.hdri).glob("*.hdr"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = {"train": ([], []), "val": ([], [])}
    with Pool(a.workers) as pool:
        for i, (asset, arr) in enumerate(pool.imap_unordered(_crops_one, [(f, a.per_pano) for f in files]), 1):
            if arr is not None:
                side = "val" if int(hashlib.sha1(asset.encode()).hexdigest(), 16) % 10 == 0 else "train"
                parts[side][0].append(arr)
                parts[side][1].extend([asset] * len(arr))
            if i % 100 == 0:
                print(f"{i}/{len(files)}", flush=True)
    for side, (arrs, ids) in parts.items():
        order = np.argsort(np.array(ids), kind="stable")
        data = np.concatenate(arrs)[order]
        np.save(out / f"{side}.npy", data)
        (out / f"{side}_sources.json").write_text(json.dumps([ids[j] for j in order]))
        print(side, data.shape, len(set(ids)), "panoramas", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    f.add_argument("--exclude-annotations", nargs="*")
    f.add_argument("--max", type=int, default=0)
    f.add_argument("--workers", type=int, default=8)
    c = sub.add_parser("crops")
    c.add_argument("--hdri", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--per-pano", type=int, default=12)
    c.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(argv)
    {"fetch": fetch, "crops": crops}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
