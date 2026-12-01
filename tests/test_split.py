"""camlog.split: deterministic, stratified by gold curve, at least one dev clip per curve."""
import json

from camlog import split


def write_annotations(path, per_curve: dict[str, int]) -> None:
    items = []
    for c, (curve, n) in enumerate(per_curve.items()):
        for k in range(n):
            cid = f"R{c}{k:02d}"
            items += [{"item_id": f"{cid}__{t}", "clip_id": cid, "task": t, "gold": {"primary": curve}, "meta": {}}
                      for t in ("curve", "camera")]
    path.write_text("".join(json.dumps(i) + "\n" for i in items))


def dev_clips(out) -> set[str]:
    return {json.loads(line)["clip_id"] for line in (out / "real_dev.jsonl").read_text().splitlines()}


def test_same_seed_gives_the_same_split_and_another_seed_a_different_one(tmp_path):
    ann = tmp_path / "real.jsonl"
    write_annotations(ann, {"sony_slog3": 10, "arri_logc3": 10, "dji_dlog": 10})
    runs = {}
    for name, seed in (("a", "1"), ("b", "1"), ("c", "2")):
        split.main(["--annotations", str(ann), "--out-dir", str(tmp_path / name), "--seed", seed])
        runs[name] = [(tmp_path / name / f"real_{part}.jsonl").read_bytes() for part in ("dev", "test")]
    assert runs["a"] == runs["b"]
    assert dev_clips(tmp_path / "a") != dev_clips(tmp_path / "c")


def test_small_strata_still_get_one_dev_clip_and_the_summary_counts_them(tmp_path):
    ann = tmp_path / "real.jsonl"
    write_annotations(ann, {"sony_slog3": 20, "kine_log3": 2, "apple_log": 1})
    split.main(["--annotations", str(ann), "--out-dir", str(tmp_path), "--dev-fraction", "0.2"])
    s = json.loads((tmp_path / "split_summary.json").read_text())
    assert s["real_dev"]["log_clips_per_curve"] == {"sony_slog3": 4, "kine_log3": 1, "apple_log": 1}
    assert s["real_test"]["log_clips_per_curve"] == {"sony_slog3": 16, "kine_log3": 1}
    assert s["real_dev"]["items"] == 2 * 6 and s["real_dev"]["clips"] == 6
    clips = dev_clips(tmp_path)
    dev_items = [json.loads(line) for line in (tmp_path / "real_dev.jsonl").read_text().splitlines()]
    assert all(it["clip_id"] in clips for it in dev_items)                   # all tasks of a clip stay together
