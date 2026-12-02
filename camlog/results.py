"""Ship recorded agent results without the benchmark's labels, and restore them for analysis.

The agent runs (``camlog.agent_cli``) write the official runner's record format, which embeds the benchmark's
gold labels (``gold``, ``accept_ids``, ``item_meta`` ...) next to the model's answer. CameraLogBench is CC BY-NC
4.0 and is not redistributed with this repository, so ``export`` writes two files:

- ``NAME.jsonl`` (plaintext, browsable): the records whose content does not depend on the labels (the ``curve``
  task: every clip gets one, with the full option list), without any annotation field. They are sorted into a
  fixed order and carry no timestamp, because the completion order and time of the calls would show where the
  label-dependent calls of a clip ran in between.
- ``NAME.sealed`` (AES-256-GCM): everything that would reveal a label. That is the ``curve_absent`` records (the
  benchmark removes the clip's true curve from their options, and only Log clips get one, so their options, their
  ``request_hash``, their image hashes and their mere presence all encode the gold curve), plus each record's
  original position and timestamp. The key is the SHA-256 of the gold curves of the clips in ``NAME.jsonl``, so
  anyone with the dataset can derive it and nobody without the labels can.

``restore`` derives the key from the user's copy of the annotations, decrypts, adds the label fields back and
returns the records in their original order; ``verify`` checks that the round trip gives back the original.

    python -m camlog.results export runs/test/test__opus_med.jsonl --out results/agent/test__opus_med.jsonl
    python -m camlog.results restore results/agent/test__opus_med.jsonl \
        --annotations data/CameraLogBench/annotations/real.jsonl --out runs/test/test__opus_med.jsonl
    python -m camlog.results verify runs/test/test__opus_med.jsonl results/agent/test__opus_med.jsonl \
        --annotations data/CameraLogBench/annotations/real.jsonl
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import hmac
import json
import sys
from collections.abc import Iterable
from pathlib import Path

# Fields copied from the annotations or derived from them (correctness needs the gold label).
LABEL_FIELDS = ("gold", "accept_ids", "twin_of", "item_meta", "correct", "top2_hit")
# The runner keeps only these keys of an item's ``meta`` (cameralogbench.eval.runner.make_record).
ITEM_META_KEYS = ("subset", "source_class")
# Tasks whose records depend on the label: a curve_absent item exists only for a Log clip, and its options are
# the curve options minus the clip's gold curve.
SEALED_TASKS = ("curve_absent",)
# Plaintext-record fields moved into the sealed part (call timing would locate the sealed calls between them).
SEALED_PLAIN_FIELDS = ("ts",)
# The key hashes the gold curve of every plaintext clip; with fewer clips, guessing all labels gets feasible.
MIN_KEY_ITEMS = 20
SEALED_FORMAT = "camlog.results.sealed/v1"
_KDF_DOMAIN = b"camlog.results.sealed/v1 key\n"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    _write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def sealed_path(plain: Path) -> Path:
    """``results/agent/NAME.jsonl`` -> ``results/agent/NAME.sealed``."""
    return plain.with_suffix(".sealed")


def gold_accept(task: str, gold: dict, options: list[str]) -> list[str]:
    """Option ids that count as correct; the same rule as ``cameralogbench.eval.runner.gold_accept``."""
    cands = ([gold.get("brand")] if task == "camera" else []) + list(gold.get("accept") or []) + [gold.get("primary")]
    return [c for c in dict.fromkeys(cands) if c and c in options]


def strip_record(r: dict) -> dict:
    """A runner record -> the same record without label fields.

    ``raw`` (the model's reply text) is dropped when ``parsed`` holds the parsed reply, since it then repeats
    it; ``usage`` keeps its numeric top-level token counts only.
    """
    out = {k: v for k, v in r.items() if k not in LABEL_FIELDS}
    if out.get("parsed") is not None:
        out.pop("raw", None)
    if isinstance(out.get("usage"), dict):
        out["usage"] = {k: v for k, v in out["usage"].items() if isinstance(v, (int, float))}
    return out


def restore_record(r: dict, items: dict[str, dict]) -> dict:
    """An exported record + the annotations (by item_id) -> a record with the label fields the scorers read."""
    it = items.get(r["item_id"])
    if it is None:
        raise KeyError(f"{r['item_id']}: not in the given annotations (wrong subset or dataset revision?)")
    out = dict(r)
    gold = it.get("gold") or {}
    accept = gold_accept(r["task"], gold, r["options"])
    meta = it.get("meta") or {}
    cid = r.get("choice_id")
    out.update(gold=it.get("gold"), accept_ids=accept, twin_of=it.get("twin_of"),
               item_meta={k: meta[k] for k in ITEM_META_KEYS if k in meta},
               correct=(cid in accept) if cid else None,
               top2_hit=any(t in accept for t in (r.get("top2_ids") or [])) if cid else None)
    return out


def load_items(paths: Iterable[Path]) -> dict[str, dict]:
    """Annotation files -> {item_id: item}."""
    return {it["item_id"]: it for p in paths for it in _jsonl(Path(p))}


def _plain_order(r: dict) -> tuple:
    """Fixed sort key of a plaintext record (independent of when the call ran)."""
    return (r["item_id"], str(r.get("tier")), r.get("rotation") or 0, str(r.get("frame_pos")), str(r.get("model")),
            str(r.get("request_hash")))


def derive_key(plain: list[dict], gold_of: dict[str, dict]) -> bytes:
    """AES-256 key = SHA-256 over (item_id, gold primary) of every curve item in the plaintext records.

    ``gold_of`` maps item_id -> gold dict (from the original records on export, from the annotations on restore).
    """
    ids = sorted({r["item_id"] for r in plain if r.get("task") == "curve"})
    if len(ids) < MIN_KEY_ITEMS:
        raise ValueError(f"only {len(ids)} curve items in the plaintext records; the sealing key needs at least "
                         f"{MIN_KEY_ITEMS} so that the labels cannot be guessed")
    missing = [i for i in ids if i not in gold_of]
    if missing:
        raise KeyError(f"{missing[0]}: not in the given annotations (wrong subset or dataset revision?)")
    labels = [[i, (gold_of[i] or {}).get("primary")] for i in ids]
    return hashlib.sha256(_KDF_DOMAIN + json.dumps(labels, separators=(",", ":")).encode()).digest()


def _aesgcm(key: bytes):
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise SystemExit("camlog.results needs the 'cryptography' package: pip install -e '.[results]'") from e
    return AESGCM(key)


def export(records: list[dict]) -> tuple[list[dict], dict]:
    """Original runner records -> (plaintext records, sealed document). See the module docstring."""
    plain_idx = sorted((i for i, r in enumerate(records) if r.get("task") not in SEALED_TASKS),
                       key=lambda i: _plain_order(records[i]))
    plain, hidden = [], []
    for i in plain_idx:
        s = strip_record(records[i])
        hidden.append([i, {k: s.pop(k) for k in SEALED_PLAIN_FIELDS if k in s}])
        plain.append(s)
    sealed = [[i, strip_record(r)] for i, r in enumerate(records) if r.get("task") in SEALED_TASKS]
    key = derive_key(plain, {r["item_id"]: r.get("gold") for r in records})
    payload = json.dumps({"plain": hidden, "sealed": sealed}, ensure_ascii=False, separators=(",", ":")).encode()
    blob = gzip.compress(payload, mtime=0)
    # Deterministic nonce (SIV style): an unchanged export gives an unchanged file, and one key never sees two
    # different messages under the same nonce.
    nonce = hmac.new(key, blob, hashlib.sha256).digest()[:12]
    doc = {"format": SEALED_FORMAT, "cipher": "AES-256-GCM", "compression": "gzip",
           "key": "sha256 of the gold curves of the curve items in the plaintext file (camlog.results.derive_key)",
           "nonce": base64.b64encode(nonce).decode(),
           "data": base64.b64encode(_aesgcm(key).encrypt(nonce, blob, SEALED_FORMAT.encode())).decode()}
    return plain, doc


def restore(plain: list[dict], doc: dict, items: dict[str, dict]) -> list[dict]:
    """Plaintext records + sealed document + annotations -> the full records in their original order."""
    if doc.get("format") != SEALED_FORMAT:
        raise ValueError(f"unknown sealed format {doc.get('format')!r} (expected {SEALED_FORMAT})")
    aes = _aesgcm(derive_key(plain, {k: v.get("gold") for k, v in items.items()}))
    from cryptography.exceptions import InvalidTag

    try:
        blob = aes.decrypt(base64.b64decode(doc["nonce"]), base64.b64decode(doc["data"]),
                                    SEALED_FORMAT.encode())
    except InvalidTag:
        raise ValueError("cannot decrypt the sealed records: the annotations' gold labels differ from the ones "
                         "the results were recorded with (other dataset revision?)") from None
    payload = json.loads(gzip.decompress(blob))
    if len(payload["plain"]) != len(plain):
        raise ValueError(f"the sealed part lists {len(payload['plain'])} plaintext records, the file has {len(plain)}")
    out: list[dict | None] = [None] * (len(plain) + len(payload["sealed"]))
    for r, (i, hidden) in zip(plain, payload["plain"], strict=True):
        out[i] = {**r, **hidden}
    for i, r in payload["sealed"]:
        out[i] = r
    if any(r is None for r in out):
        raise ValueError("the sealed part does not cover every record position")
    return [restore_record(r, items) for r in out]


def compare(original: list[dict], restored: list[dict]) -> list[str]:
    """Differences between original records and restored ones, ignoring the fields ``strip_record`` drops."""
    if len(original) != len(restored):
        return [f"record count differs: {len(original)} original vs {len(restored)} restored"]
    problems = []
    for i, (a, b) in enumerate(zip(original, restored, strict=True)):
        ref = strip_record(a)
        ref.update({k: a[k] for k in LABEL_FIELDS if k in a})
        got = {k: b.get(k) for k in ref}
        bad = sorted(k for k in ref if ref[k] != got[k])
        if bad:
            problems.append(f"record {i} ({a.get('item_id')}): fields differ {bad}")
    return problems


def _restore_files(plain_path: Path, annotations: list[Path]) -> list[dict]:
    doc = json.loads(sealed_path(plain_path).read_text(encoding="utf-8"))
    return restore(_jsonl(plain_path), doc, load_items(annotations))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="split recorded results into label-free plaintext + sealed part")
    e.add_argument("results", type=Path)
    e.add_argument("--out", type=Path, required=True, help="plaintext NAME.jsonl; NAME.sealed is written next to it")
    r = sub.add_parser("restore", help="decrypt the sealed part and add label fields back from the annotations")
    r.add_argument("exported", type=Path, help="plaintext NAME.jsonl (NAME.sealed must be next to it)")
    r.add_argument("--annotations", type=Path, nargs="+", required=True)
    r.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verify", help="check that export + restore reproduces the original records")
    v.add_argument("original", type=Path)
    v.add_argument("exported", type=Path)
    v.add_argument("--annotations", type=Path, nargs="+", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "export":
        plain, doc = export(_jsonl(a.results))
        _write_jsonl(a.out, plain)
        _write_text(sealed_path(a.out), json.dumps(doc, indent=1) + "\n")
        size = (a.out.stat().st_size + sealed_path(a.out).stat().st_size) / 1e6
        print(f"{a.out}: {len(plain)} plaintext records + {sealed_path(a.out).name}, {size:.1f} MB")
        return 0
    try:
        restored = _restore_files(a.exported, a.annotations)
    except (OSError, ValueError, KeyError) as ex:     # wrong annotations, missing .sealed file, mismatched labels
        print(f"camlog.results {a.cmd}: error: {ex}", file=sys.stderr)
        return 2
    if a.cmd == "restore":
        _write_jsonl(a.out, restored)
        print(f"{a.out}: {len(restored)} records restored")
        return 0
    problems = compare(_jsonl(a.original), restored)
    for p in problems[:20]:
        print(p, file=sys.stderr)
    print(f"{a.exported}: {len(restored)} records, {len(problems)} differ from {a.original}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
