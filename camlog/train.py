"""Train the specialist on synthetic renders only, then evaluate it.

    python -m camlog.train --crops data_train/crops --arm camera --out runs/model/camera \
        --eval real_dev=splits/real_dev.jsonl synth_scene=data/CameraLogBench/annotations/synth_scene.jsonl \
        --data-root data/CameraLogBench

Training data is generated on the GPU for every batch (``camlog.synth.render``), so no image is seen twice.
No real footage and no benchmark image is used for training. Evaluation sets are given as name=annotations;
a clip with several frames is scored by the mean of its frames' log-probabilities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from camlog.model import Net, load_checkpoint, load_frame
from camlog.synth.augment import Augment
from camlog.synth.render import ARMS, CLASSES, LOG_CLASSES, Renderer


def _autocast(device: torch.device, bf16: bool | None = None):
    """bfloat16 autocast; by default on CUDA only (as in the recorded runs), so the CPU runs in float32."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" if bf16 is None else bf16)


def crop_subset(sources: list[str], fraction: float) -> np.ndarray:
    """Indices of the training crops that come from a fixed ``fraction`` of the source panoramas.

    The subset is drawn by panorama, not by crop, because crops of one panorama are strongly correlated: a
    25 % subset should mean a quarter of the scenes. Panoramas are ranked by the SHA-1 of their id, so the subset
    is deterministic, independent of ``--seed`` (the seed then only changes the optimisation, as in the seed
    repeats) and nested (the 25 % panoramas are part of the 50 % ones). At least one panorama is kept.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"crop fraction must be in (0, 1], got {fraction}")
    panos = sorted(set(sources), key=lambda s: hashlib.sha1(s.encode()).hexdigest())
    keep = set(panos[:max(1, round(fraction * len(panos)))])
    return np.array([i for i, s in enumerate(sources) if s in keep], dtype=np.int64)


def batch(crops: np.ndarray, n: int, rng: np.random.Generator, device) -> torch.Tensor:
    idx = np.sort(rng.choice(len(crops), n, replace=False))
    x = torch.from_numpy(crops[idx]).to(device).permute(0, 3, 1, 2).float()
    flip = torch.from_numpy(rng.random(n) < 0.5).to(device)
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)


@torch.no_grad()
def eval_synth(net: Net, crops: np.ndarray, arm: str, device, seed: int = 1234) -> dict:
    """Accuracy on held-out panoramas rendered with a fixed seed: every val crop once per class."""
    ren, g = Renderer(device, arm), torch.Generator(device=device).manual_seed(seed)
    hit = np.zeros(len(CLASSES))
    tot = np.zeros(len(CLASSES))
    for i in range(0, len(crops), 64):
        x = torch.from_numpy(crops[i:i + 64]).to(device).permute(0, 3, 1, 2).float()
        for c in range(len(CLASSES)):
            cls = torch.full((len(x),), c, device=device, dtype=torch.long)
            q = ren(x, cls, g)
            with _autocast(torch.device(device)):
                pred = net(q).argmax(1)
            hit[c] += (pred == cls).sum().item()
            tot[c] += len(x)
    return {"acc": float(hit.sum() / tot.sum()),
            "per_class": {CLASSES[c]: round(hit[c] / tot[c], 3) for c in range(len(CLASSES))}}


@torch.no_grad()
def clip_log_probs(net: Net, annotations: str, data_root: str, device,
                   bf16: bool | None = None) -> list[tuple[dict, np.ndarray]]:
    """(annotation item, mean over its frames of the log-softmax) for every clip of the `curve` task.

    The softmax of that mean is the clip decision of ``predict_items``. Scaling it by 1/T before the softmax is
    exactly temperature scaling of every frame's logits (the per-frame normalisers are constant over classes),
    which is why ``camlog.calibration`` works from these vectors.
    """
    device = torch.device(device)
    out = []
    items = [json.loads(line) for line in open(annotations, encoding="utf-8") if line.strip()]
    for it in items:
        if it["task"] != "curve":
            continue
        inp = it["input"]
        paths = inp.get("frames_webp") or [inp["image_webp"]]
        q = torch.from_numpy(np.stack([load_frame(Path(data_root) / p) for p in paths])).to(device).float()
        with _autocast(device, bf16):
            logp = F.log_softmax(net(q).float(), 1)
        out.append((it, logp.mean(0).cpu().numpy()))
    return out


@torch.no_grad()
def predict_items(net: Net, annotations: str, data_root: str, device, bf16: bool | None = None) -> list[dict]:
    """One row per clip of the `curve` task: gold, class probabilities, top-2.

    The forward pass runs under bfloat16 autocast on CUDA (how the recorded evaluations were made) and in
    float32 elsewhere, unless ``bf16`` says otherwise. The precision matters: on the CPU in float32 the
    recorded seed-1 checkpoint changes 4 of its 84 real_dev answers, whereas CPU bf16 reproduces the recorded
    GPU answers of all three seeds (see docs/REPRODUCE.md).
    """
    rows = []
    for it, z in clip_log_probs(net, annotations, data_root, device, bf16):
        p = F.softmax(torch.from_numpy(z), 0).numpy()
        order = np.argsort(-p)
        rows.append({"item_id": it["item_id"], "clip_id": it.get("clip_id"), "gold": it["gold"]["primary"],
                     "accept": it["gold"].get("accept") or [it["gold"]["primary"]],
                     "pred": CLASSES[order[0]], "top2": [CLASSES[order[0]], CLASSES[order[1]]],
                     "probs": {CLASSES[i]: round(float(p[i]), 4) for i in range(len(CLASSES))},
                     "source_class": (it.get("meta") or {}).get("source_class")})
    return rows


def summarise(rows: list[dict]) -> dict:
    """Accuracy over Log items whose gold has a class (D-Log M has none), and detection of 'not Log'."""
    log = [r for r in rows if r["gold"] in LOG_CLASSES]
    neg = [r for r in rows if r["gold"] == "not_log"]
    out = {"n_log": len(log), "n_not_log": len(neg)}
    if log:
        ok = [r["pred"] in r["accept"] for r in log]
        out["acc"] = round(float(np.mean(ok)), 4)
        out["top2"] = round(float(np.mean([any(t in r["accept"] for t in r["top2"]) for r in log])), 4)
        per = {}
        for r, o in zip(log, ok, strict=False):
            per.setdefault(r["gold"], []).append(o)
        out["macro_acc"] = round(float(np.mean([np.mean(v) for v in per.values()])), 4)
        out["per_class"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per.items())}
        out["said_not_log"] = round(float(np.mean([r["pred"] == "not_log" for r in log])), 4)
    if neg:
        out["not_log_detected"] = round(float(np.mean([r["pred"] == "not_log" for r in neg])), 4)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--arm", default="camera", choices=ARMS)
    ap.add_argument("--branches", default="both", choices=["both", "image", "hist"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop-fraction", type=float, default=1.0,
                    help="train on this fraction of the source panoramas (deterministic, nested; needs "
                         "train_sources.json next to train.npy); the step count is unchanged")
    ap.add_argument("--codec-aug", type=float, default=0.0,
                    help="v2: probability of a Y'CbCr / 4:2:0 / JPEG-DCT round trip per training render")
    ap.add_argument("--optics-aug", type=float, default=0.0,
                    help="v2: probability of lens blur, vignetting and veiling glare per training render")
    ap.add_argument("--graded-negatives", type=float, default=0.0,
                    help="v2: probability of a matte grade (lifted blacks, lowered whites) per not-Log render")
    ap.add_argument("--eval", nargs="*", default=[], help="name=annotations.jsonl")
    ap.add_argument("--data-root", default="data/CameraLogBench")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--device", default="cuda", help="torch device; training is only practical on a GPU")
    a = ap.parse_args(argv)

    device = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = Net(len(CLASSES), a.branches).to(device).to(memory_format=torch.channels_last)
    val = np.load(Path(a.crops) / "val.npy")
    log = {"args": vars(a), "classes": CLASSES, "curve": []}

    if a.eval_only:
        # The network comes from the checkpoint (its branches, not --branches), loaded with weights_only=True.
        net, ck_classes = load_checkpoint(out / "ckpt.pt", device)
        if list(ck_classes) != CLASSES:
            raise SystemExit(f"{out / 'ckpt.pt'}: its classes differ from camlog.synth.render.CLASSES")
        net = net.to(memory_format=torch.channels_last)
        # Re-evaluating must not erase how the model was trained: keep the recorded args, curve and any
        # evaluation set that is not re-run, and record this pass's args separately.
        if (out / "metrics.json").is_file():
            log = {**json.loads((out / "metrics.json").read_text()), "classes": CLASSES}
        log["eval_args"] = vars(a)
    else:
        train = np.load(Path(a.crops) / "train.npy", mmap_mode="r" if a.crop_fraction < 1 else None)
        if a.crop_fraction < 1:
            sources = json.loads((Path(a.crops) / "train_sources.json").read_text())
            if len(sources) != len(train):
                raise SystemExit(f"train_sources.json lists {len(sources)} crops, train.npy has {len(train)}")
            idx = crop_subset(sources, a.crop_fraction)
            train = np.ascontiguousarray(train[idx])
            log["crop_subset"] = {"n_crops": len(idx), "n_panoramas": len({sources[i] for i in idx}),
                                  "of_crops": len(sources), "of_panoramas": len(set(sources))}
            print("crop subset", json.dumps(log["crop_subset"]), flush=True)
        print(f"train crops {train.shape}, val crops {val.shape}, classes {len(CLASSES)}, arm {a.arm}", flush=True)
        # The v2 changes apply to the training renders only; the synthetic validation (eval_synth) keeps the
        # clean v1 renders so that its numbers stay comparable across variants.
        aug = Augment(a.codec_aug, a.optics_aug, a.graded_negatives)
        if aug.active():
            print("augment", json.dumps(aug.as_dict()), flush=True)
        ren = Renderer(device, a.arm, aug)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        warm = 500
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
        g = torch.Generator(device=device).manual_seed(a.seed)
        t0, run_loss, run_acc, run_n = time.time(), 0.0, 0.0, 0
        for step in range(1, a.steps + 1):
            x = batch(train, a.batch, rng, device)
            cls = torch.randint(0, len(CLASSES), (a.batch,), device=device, generator=g)
            q = ren(x, cls, g).contiguous(memory_format=torch.channels_last)
            net.train()
            with _autocast(device):
                logits = net(q)
            loss = F.cross_entropy(logits.float(), cls, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item()
            run_acc += (logits.argmax(1) == cls).float().mean().item()
            run_n += 1                     # steps since the last log row (fewer than 500 in a final partial window)
            if step % 500 == 0 or step == a.steps:
                net.eval()
                row = {"step": step, "loss": round(run_loss / run_n, 4), "train_acc": round(run_acc / run_n, 4),
                       "min": round((time.time() - t0) / 60, 1)}
                if step % 2500 == 0 or step == a.steps:
                    row["val_acc"] = round(eval_synth(net, val, a.arm, device)["acc"], 4)
                log["curve"].append(row)
                print(json.dumps(row), flush=True)
                run_loss, run_acc, run_n = 0.0, 0.0, 0
        torch.save({"model": net.state_dict(), "classes": CLASSES, "branches": a.branches, "arm": a.arm,
                    "steps": a.steps, "augment": aug.as_dict()}, out / "ckpt.pt")

    net.eval()
    log["synth_val"] = {arm: eval_synth(net, val, arm, device) for arm in ARMS}
    print("synth_val", json.dumps({k: v["acc"] for k, v in log["synth_val"].items()}), flush=True)
    for spec in a.eval:
        name, ann = spec.split("=", 1)
        rows = predict_items(net, ann, a.data_root, device)
        (out / f"preds_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        log[name] = summarise(rows)
        print(name, json.dumps(log[name]), flush=True)
    (out / "metrics.json").write_text(json.dumps(log, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
