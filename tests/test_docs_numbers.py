"""Numbers quoted in the prose docs match the generated statistics, so a rerun cannot leave stale prose behind.

Convention: a number quoted in prose carries an HTML comment right after it (GitHub does not render it),

    Opus reaches 0.230 [0.185, 0.279]<!-- num:acc_opus_expert --> with the specialist as a tool.

and ``docs/numbers.yml`` maps each key to a value in a generated file: ``<file in docs/stats>#<path>``, where the
path walks the JSON with ``/`` (``systems/opus:expert/log_acc``). The quoted text is the number (or the
``estimate [low, high]`` triple, or ``low, high`` pair inside brackets) that ends right before the marker. It
matches when the source value, rounded to the decimals the prose shows, equals it. A ``%`` in the quoted text
means the source is a fraction shown in percent; ``10 000``-style digit grouping and the minus sign ``−`` are
accepted. So rewording is free, but when `python -m camlog.analysis` / `camlog.selective` change a table, the
prose that quotes it fails here until it is updated (the prose follows the tables, never the reverse).

The README's results table and the model card's generated blocks are checked by tests/test_readme.py and
tests/test_release.py instead; they carry no markers.
"""
from __future__ import annotations

import json
import math
import re
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "docs" / "stats"
KEY_MAP = ROOT / "docs" / "numbers.yml"
DOCS = sorted({ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md", *(ROOT / "docs").glob("findings_*.md"),
               *(ROOT / "docs").glob("preregistration_*.md"),
               *(ROOT / "docs").glob("report.md"), ROOT / "docs" / "blog.md", ROOT / "docs" / "HANDOFF.md",
               *(ROOT / "docs").glob("release_notes_*.md"), ROOT / "docs" / "demo" / "SCRIPT.md"})

MARKER = re.compile(r"<!--\s*num:([\w.:-]+)\s*-->")
_NUM = r"[+\-−]?(?:\d{1,3}(?: \d{3})+|\d+)(?:\.\d+)?"
NUMBER = re.compile(_NUM)
# what a marker refers to: a number, optionally in percent, optionally followed by its CI; or a bracketed pair
QUOTED = re.compile(rf"(?:(?:{_NUM})(?: ?%)?(?: \[{_NUM}, {_NUM}\])?|\[{_NUM}, {_NUM}\])$")


def resolve(ref: str, stats_dir: Path = STATS) -> Any:
    """The value a map entry ``file.json#a/b/c`` points to. ``@len`` as the last step gives the length.

    A paired-test entry (a dict with ``diff``, ``lo``, ``hi``) resolves to the list ``[diff, lo, hi]``, the same
    shape as the ``[estimate, low, high]`` lists of the other statistics.
    """
    name, _, path = ref.partition("#")
    value: Any = _load(stats_dir / name)
    for step in path.split("/") if path else []:
        if step == "@len":
            value = len(value)
        elif isinstance(value, list):
            value = value[int(step)]
        else:
            if step not in value:
                raise KeyError(f"{ref}: no key {step!r}")
            value = value[step]
    if isinstance(value, dict) and {"diff", "lo", "hi"} <= value.keys():
        value = [value["diff"], value["lo"], value["hi"]]
    return value


@cache
def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def _parse(token: str) -> tuple[float, int]:
    """A quoted number as (value, decimals shown)."""
    token = token.replace("−", "-").replace(" ", "")
    return float(token), len(token.partition(".")[2])


def compare(quoted: str, value: Any) -> str | None:
    """None if ``quoted`` is ``value`` at the precision it is written with, else what differs."""
    numbers = [_parse(t) for t in NUMBER.findall(quoted)]
    scale = 100.0 if "%" in quoted else 1.0
    if isinstance(value, bool) or not isinstance(value, (int, float, list)):
        return f"source is not a number or a list of numbers: {value!r}"
    source = value if isinstance(value, list) else [value]
    if len(numbers) == 1:
        source = source[:1]  # an estimate quoted without its CI
    if len(numbers) != len(source):
        return f"quotes {len(numbers)} numbers, the source has {len(source)}: {value!r}"
    for (shown, decimals), raw in zip(numbers, source, strict=True):
        if raw is None or not math.isfinite(raw):
            return f"source value is {raw!r}"
        expected = f"{raw * scale:.{decimals}f}"
        if float(expected) != shown:
            return f"quoted {quoted!r}, the source rounds to {expected} (raw {raw!r})"
    return None


def markers(text: str) -> list[tuple[int, str, str | None]]:
    """(line, key, quoted text or None if no number ends right before the marker) for every marker in ``text``."""
    out = []
    for m in MARKER.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        found = QUOTED.search(text[line_start:m.start()])
        out.append((text.count("\n", 0, m.start()) + 1, m.group(1), found.group(0) if found else None))
    return out


def problems(text: str, key_map: dict[str, str], stats_dir: Path = STATS) -> list[str]:
    """Every marker of a document whose key is unknown, whose quote is missing, or whose number is stale."""
    out = []
    for line, key, quoted in markers(text):
        if key not in key_map:
            out.append(f"line {line}: key {key!r} is not in docs/numbers.yml")
        elif quoted is None:
            out.append(f"line {line}: no number right before the marker of {key!r}")
        else:
            why = compare(quoted, resolve(key_map[key], stats_dir))
            if why:
                out.append(f"line {line}: {key} ({key_map[key]}): {why}")
    return out


def _key_map() -> dict[str, str]:
    return yaml.safe_load(KEY_MAP.read_text())


# ---------------------------------------------------------------- the convention itself, on tiny fixtures
@pytest.fixture
def stats(tmp_path: Path) -> Path:
    (tmp_path / "t.json").write_text(json.dumps({
        "B": 10000, "acc": [0.2301, 0.1849, 0.2792], "share": 0.4509, "neg": [-0.0648, -0.1203, -0.0151],
        "pairs": {"a - b": {"diff": 0.0037, "lo": -0.0559, "hi": 0.0622, "p": 0.9054}}, "beta": [0.8287, 0.9651],
    }))
    return tmp_path


@pytest.mark.parametrize(("quoted", "ref"), [
    ("0.230 [0.185, 0.279]", "acc"), ("0.230", "acc"), ("0.23", "acc"), ("23.0 %", "acc"),
    ("45 %", "share"), ("45%", "share"), ("10 000", "B"), ("10000", "B"),
    ("−0.065 [−0.120, −0.015]", "neg"), ("+0.004 [-0.056, +0.062]", "pairs/a - b"), ("0.91", "pairs/a - b/p"),
    ("[0.829, 0.965]", "beta"), ("4", "pairs/a - b/@len"),
])
def test_compare_accepts_the_written_forms_of_a_value(stats: Path, quoted: str, ref: str) -> None:
    assert compare(quoted, resolve(f"t.json#{ref}", stats)) is None


@pytest.mark.parametrize(("quoted", "ref"), [
    ("0.231 [0.185, 0.279]", "acc"), ("0.230 [0.185, 0.280]", "acc"), ("0.24", "acc"), ("46 %", "share"),
    ("0.45 %", "share"), ("+0.065 [+0.120, +0.015]", "neg"), ("10 001", "B"), ("0.230 [0.185]", "acc"),
])
def test_compare_rejects_a_changed_value(stats: Path, quoted: str, ref: str) -> None:
    assert compare(quoted, resolve(f"t.json#{ref}", stats)) is not None


def test_markers_take_the_number_that_ends_at_the_marker() -> None:
    text = ("line one\n"
            "Opus: 0.104 with frames, 0.230 [0.185, 0.279]<!-- num:a --> with tools, in 0 of 530<!--num:b--> calls\n"
            "a share of 45 %<!-- num:c -->, pair [0.829, 0.965]<!-- num:d -->, and words<!-- num:e -->\n")
    assert markers(text) == [(2, "a", "0.230 [0.185, 0.279]"), (2, "b", "530"), (3, "c", "45 %"),
                             (3, "d", "[0.829, 0.965]"), (3, "e", None)]


def test_problems_reports_unknown_keys_missing_quotes_and_stale_numbers(stats: Path) -> None:
    key_map = {"acc": "t.json#acc", "share": "t.json#share"}
    text = "0.230<!-- num:acc --> 46 %<!-- num:share --> 0.5<!-- num:nope --> none<!-- num:acc -->"
    found = problems(text, key_map, stats)
    assert len(found) == 3
    assert "46 %" in found[0] and "'nope'" in found[1] and "no number" in found[2]


def test_resolve_names_the_missing_key(stats: Path) -> None:
    with pytest.raises(KeyError, match="'missing'"):
        resolve("t.json#pairs/missing", stats)


# ---------------------------------------------------------------- the real docs
def test_every_map_entry_resolves_to_a_number_or_an_estimate_with_ci() -> None:
    for key, ref in _key_map().items():
        value = resolve(ref)
        flat = value if isinstance(value, list) else [value]
        assert flat and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in flat), (key, value)


def test_every_map_key_is_quoted_somewhere() -> None:
    """No stale keys: an entry that no document uses is removed from docs/numbers.yml."""
    used = {key for doc in DOCS for _, key, _ in markers(doc.read_text())}
    unused = sorted(set(_key_map()) - used)
    assert not unused, f"keys in docs/numbers.yml that no document quotes: {unused}"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_quoted_numbers_match_the_generated_statistics(doc: Path) -> None:
    text = doc.read_text()
    assert len(markers(text)) >= 3, f"{doc.name} should mark the numbers it quotes (<!-- num:key -->)"
    found = problems(text, _key_map())
    assert not found, f"{doc.name}: prose numbers out of date with docs/stats:\n" + "\n".join(found)


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_editing_any_quoted_number_fails_the_check(doc: Path) -> None:
    """Each marker guards its number: changing the last digit of any quoted value is reported."""
    text, key_map = doc.read_text(), _key_map()
    for m in MARKER.finditer(text):
        before = text[:m.start()]
        i = max(i for i, c in enumerate(before) if c.isdigit())
        edited = before[:i] + str((int(before[i]) + 1) % 10) + text[i + 1:]
        line = before.count("\n") + 1
        assert any(p.startswith(f"line {line}: ") for p in problems(edited, key_map)), (
            f"{doc.name}:{line}: editing the number before <!-- num:{m.group(1)} --> went unnoticed")
