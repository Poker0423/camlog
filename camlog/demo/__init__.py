"""`camlog demo`: a local web app (gradio) around `camlog predict`, plus the shipped example clips.

The example clips in ``examples/`` are camlog's own renders of CC0 Poly Haven panoramas (see
``examples/LICENSE.md`` and ``scripts/make_demo_examples.py``), not benchmark data.
"""
from __future__ import annotations

import json
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


def examples() -> list[dict]:
    """The shipped example clips: name, curve they were rendered with, absolute frame paths, source, licence."""
    rows = json.loads((EXAMPLES_DIR / "examples.json").read_text())
    return [{**r, "paths": [str(EXAMPLES_DIR / f) for f in r["files"]]} for r in rows]
