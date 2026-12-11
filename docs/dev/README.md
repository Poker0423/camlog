# Development-process notes

camlog was developed by a sequence of scoped tasks, each run by an unattended coding session on one workstation,
with a review round before every merge. This page keeps the notes that concern that process rather than the
project. Nothing here is needed to use, test or reproduce camlog; [docs/TODO.md](../TODO.md) lists the open
items of the project itself.

## Machine-specific settings that used to be code defaults

Before the public-release preparation, `camlog/usage_guard.py` and `camlog/summary.py` defaulted to paths on the
development workstation. They now default to nothing machine-specific, so an unattended agent run there must set
the variables itself (their former values are in the git history of `camlog/usage_guard.py`):

| variable | what | default now |
|---|---|---|
| `CAMLOG_USAGE_PY` | usage reader script | none: Claude calls wait until it is set (or `--no-guard`) |
| `CAMLOG_USAGE_CACHE` | shared usage cache | `~/.cache/camlog/usage_cache.json` |
| `CAMLOG_STATUS` | progress log for pauses | none: pauses go to stderr |
| `CAMLOG_CAPS_FILE` | run-time caps | none |
| `CAMLOG_ROOT` | `python -m camlog.summary --root` | the current directory |

The queue scripts in `scripts/legacy/` still name the workstation's paths, as the provenance of the recorded
runs (`scripts/legacy/README.md`).

## Notes on the task runner (outside this repository)

- [ ] The task-card front-matter parser does `v.strip().strip('"')`, which also
  removes the closing quote of a `check:` command ending in `"` (task 04's `... -m "not data and not gpu"`), so
  the gate ran an unterminated string and `/bin/sh` failed before pytest started. The intended command passes on
  the task-04 branch (228 passed, 90.05 % coverage, fail-under 70). Fix in the loop: strip quotes only when they
  wrap the whole value, or write the card's marker filter in single quotes. Since `addopts` already applies
  `-m 'not data and not gpu'`, the filter can also just be left out.
  Done in the task-04 fix round 2 as a workaround: the `check:` lines of `devloop/tasks/04_tests.md` and
  `07_ci.md` (07 also ended in `"`) now use single quotes for the outer quoting. The commands are unchanged
  otherwise, and both pass through `parse_card` + `/bin/sh` (04: 228 passed, 90.05 %; 07: `ok`). The running
  loop parsed card 04 when the task started, so this run's gate rounds still see the broken string. The parser
  itself (`devloop.py`, not edited) still needs the real fix.
