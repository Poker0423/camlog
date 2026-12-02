#!/usr/bin/env python
"""Download the data camlog needs, then verify it.

1. CameraLogBench (questions, answers and frames, about 3.3 GB; the 276 GB of original videos are skipped)
   from the Hugging Face dataset ``mediatech-tech/MediaStormBench`` at a pinned revision, into ``--data-root``.
   Verification: the file list and every file size are compared with the Hugging Face listing of that revision,
   and the per-folder file counts with the ones this project was run on (``EXPECTED``).
2. Poly Haven HDRIs (CC0) for training, fetched and cut into crops by ``camlog.synth.sources``. Assets that
   the benchmark's synthetic test scenes were built from are skipped.

    python scripts/download_data.py --data-root data/CameraLogBench \\
        --hdri-root data_train/hdri --crops-root data_train/crops
    python scripts/download_data.py --data-root data/CameraLogBench --verify-only     # check an existing copy
    python scripts/download_data.py --data-root data/CameraLogBench --verify-only --offline   # ... without network

The data is never part of this repository: CameraLogBench is CC BY-NC 4.0 and is not redistributed here.
Needs ``huggingface_hub`` (``pip install -e '.[data]'``).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ID = "mediatech-tech/MediaStormBench"
SUBDIR = "CameraLogBench"
# Revision of the dataset every recorded number in this repository was computed on (2026-11-30 download).
REVISION = "234a74607d82869c740eec0021584da5f4963eba"
VIDEOS = f"{SUBDIR}/videos/*"
# Files per folder under CameraLogBench/ at REVISION, videos excluded ("." = top level).
EXPECTED = {".": 4, "annotations": 5, "frames/real": 1221, "frames/real_chart": 30, "frames/reencode": 84,
            "frames/synth_chart": 53, "frames/synth_scene": 600}
LICENCE_NOTICE = """\
CameraLogBench (MediaStorm, arXiv:2611.32172) is licensed CC BY-NC 4.0: non-commercial use only, with
attribution. Licence text: {root}/LICENSE
Do not commit it to a repository or redistribute it, and keep benchmark data out of training corpora
(canary GUID in its README)."""


def folder_of(rel: str) -> str:
    """'frames/real/R001/p25.webp' -> 'frames/real'; 'annotations/real.jsonl' -> 'annotations'; 'README.md' -> '.'"""
    parts = rel.split("/")
    if len(parts) == 1:
        return "."
    return "/".join(parts[:2]) if parts[0] == "frames" else parts[0]


def local_files(root: Path) -> dict[str, int]:
    """{path relative to the dataset root: size} of every file, skipping Hugging Face's .cache folder."""
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in sorted(root.rglob("*"))
            if p.is_file() and ".cache" not in p.relative_to(root).parts}


def remote_files(revision: str, only: str | None = None) -> dict[str, int]:
    """{path relative to CameraLogBench/: size} from the Hugging Face listing of `revision` (videos excluded)."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile

    out = {}
    for e in HfApi().list_repo_tree(REPO_ID, path_in_repo=SUBDIR, repo_type="dataset", revision=revision,
                                    recursive=True):
        if isinstance(e, RepoFile) and not fnmatch.fnmatch(e.path, VIDEOS):
            rel = e.path[len(SUBDIR) + 1:]
            if only is None or fnmatch.fnmatch(rel, only):
                out[rel] = e.size
    return out


def missing_frames(root: Path) -> list[str]:
    """Frame paths named in the annotation files that are not on disk."""
    miss = []
    for ann in sorted((root / "annotations").glob("*.jsonl")):
        for line in ann.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            inp = json.loads(line).get("input") or {}
            for p in (inp.get("frames_webp") or []) + ([inp["image_webp"]] if inp.get("image_webp") else []):
                if not (root / p).is_file():
                    miss.append(p)
    return sorted(set(miss))


def verify(root: Path, remote: dict[str, int] | None, only: str | None = None) -> list[str]:
    """Problems with the copy at `root` (empty list = OK).

    Checks the per-folder counts in EXPECTED (unless `only` restricts the download), that every frame the
    annotations name exists and, if `remote` is given, that the file list and sizes match the remote listing.
    """
    have = local_files(root)
    if only is not None:
        have = {k: v for k, v in have.items() if fnmatch.fnmatch(k, only)}
    problems = []
    if only is None:
        counts = Counter(folder_of(k) for k in have)
        for folder, n in EXPECTED.items():
            if counts.get(folder, 0) != n:
                problems.append(f"{folder}: {counts.get(folder, 0)} files, expected {n}")
        extra = sorted(set(counts) - set(EXPECTED))
        if extra:
            problems.append(f"unexpected folders: {extra}")
        if (root / "annotations").is_dir():
            miss = missing_frames(root)
            if miss:
                problems.append(f"{len(miss)} frames named in the annotations are missing, e.g. {miss[0]}")
    if remote is not None:
        gone = sorted(set(remote) - set(have))
        if gone:
            problems.append(f"{len(gone)} files missing, e.g. {gone[0]}")
        wrong = sorted(k for k in set(remote) & set(have) if remote[k] != have[k])
        if wrong:
            problems.append(f"{len(wrong)} files differ in size from Hugging Face, e.g. {wrong[0]}")
    return problems


def download(root: Path, revision: str, only: str | None) -> None:
    """snapshot_download of CameraLogBench/ (no videos) at `revision`; resumable, skips files already present."""
    from huggingface_hub import snapshot_download

    allow = [f"{SUBDIR}/{only}"] if only else [f"{SUBDIR}/*"]
    snapshot_download(REPO_ID, repo_type="dataset", revision=revision, allow_patterns=allow,
                      ignore_patterns=[VIDEOS], local_dir=root.parent)


def fetch_hdris(data_root: Path, hdri_root: Path, crops_root: Path | None, workers: int) -> None:
    """Poly Haven HDRIs via camlog.synth.sources (benchmark scene sources excluded), then the training crops."""
    from camlog.synth import sources

    sources.main(["fetch", "--out", str(hdri_root), "--workers", str(workers),
                  "--exclude-annotations", str(data_root / "annotations" / "synth_scene.jsonl")])
    if crops_root is not None and (crops_root / "train.npy").is_file():
        print(f"{crops_root}/train.npy exists; not recutting the crops (delete it to rebuild)")
    elif crops_root is not None:
        sources.main(["crops", "--hdri", str(hdri_root), "--out", str(crops_root)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path("data/CameraLogBench"),
                    help="dataset root (the folder holding annotations/ and frames/); must be named "
                         f"{SUBDIR} (default data/{SUBDIR})")
    ap.add_argument("--revision", default=REVISION, help="Hugging Face dataset revision (default: the pinned one)")
    ap.add_argument("--verify-only", action="store_true", help="do not download, only verify the copy")
    ap.add_argument("--offline", action="store_true", help="skip the comparison with the Hugging Face listing")
    ap.add_argument("--only", metavar="GLOB", help="restrict to files matching GLOB relative to the dataset root, "
                                                   "e.g. 'annotations/*' (for a quick test)")
    ap.add_argument("--hdri-root", type=Path, help="also fetch the Poly Haven HDRIs here")
    ap.add_argument("--crops-root", type=Path, help="and cut the training crops here (needs --hdri-root)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    root: Path = a.data_root
    if root.name != SUBDIR:
        ap.error(f"--data-root must be a folder named {SUBDIR} (Hugging Face writes the files under that name)")
    if a.crops_root and not a.hdri_root:
        ap.error("--crops-root needs --hdri-root")

    if not a.verify_only:
        print(f"downloading {REPO_ID}/{SUBDIR} @ {a.revision[:12]} (videos skipped) -> {root}", flush=True)
        download(root, a.revision, a.only)
    try:
        remote = None if a.offline else remote_files(a.revision, a.only)
    except OSError as ex:          # huggingface_hub's HTTP errors (429 rate limit, no network) are OSErrors
        print(f"error: cannot list {REPO_ID} @ {a.revision[:12]} on the Hugging Face Hub ({type(ex).__name__}: "
              f"{str(ex).splitlines()[0] if str(ex) else ''}).\nRate-limited or offline: set HF_TOKEN and retry, "
              "or add --offline to check the local copy without the remote size comparison.", file=sys.stderr)
        return 2
    problems = verify(root, remote, a.only)
    n = len(local_files(root))
    for p in problems:
        print(f"[FAIL] {p}", file=sys.stderr)
    if problems:
        return 1
    print(f"[OK] {root}: {n} files" + ("" if remote is None else f", sizes match Hugging Face ({len(remote)} files)"))
    print(LICENCE_NOTICE.format(root=root))
    if a.hdri_root:
        fetch_hdris(root, a.hdri_root, a.crops_root, a.workers)
        print("Poly Haven HDRIs are CC0 (https://polyhaven.com/license).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
