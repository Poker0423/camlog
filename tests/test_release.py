"""Release hygiene: one version everywhere, no dead markdown links, no machine paths / e-mails / credentials,
model-card numbers that match the recorded statistics, and no leftover queue scripts outside scripts/legacy/.

The checks run the same functions as `scripts/check_links.py`, `scripts/check_hygiene.py` and
`scripts/model_card.py`, first on tiny fixtures (so a broken checker cannot pass silently), then on the repo.
No network, no dataset; the model-card block that needs `runs/` is skipped without it.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

import camlog
from camlog import cli

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def links() -> ModuleType:
    return _script("check_links")


@pytest.fixture(scope="module")
def hygiene() -> ModuleType:
    return _script("check_hygiene")


@pytest.fixture(scope="module")
def card() -> ModuleType:
    return _script("model_card")


# ---------------------------------------------------------------- version
def test_one_version_everywhere(capsys: pytest.CaptureFixture[str]) -> None:
    pyproject = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())["version"]
    assert camlog.__version__ == pyproject == str(cff) == "0.1.0"
    assert f"## [{camlog.__version__}]" in (ROOT / "CHANGELOG.md").read_text()
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"camlog {camlog.__version__}"


# ---------------------------------------------------------------- dead links
def test_link_checker_finds_dead_links_and_ignores_code(links: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "other.md").write_text("# Other doc\n\n## Results (test)\n\n## Results (test)\n<a id=\"custom\"></a>\n")
    (tmp_path / "img.png").write_bytes(b"\x89PNG")
    (tmp_path / "doc.md").write_text(
        "# Title\n"
        "[ok](other.md) [ok anchor](other.md#results-test) [dup anchor](other.md#results-test-1)\n"
        "[html id](other.md#custom) ![img](img.png) [self](#title) [web](https://example.invalid/x)\n"
        '<img src="img.png"> [dir](./)\n'
        "[gone](missing.md) [bad anchor](other.md#nope)\n"
        "`[in code](missing-in-code.md)`\n"
        "<!-- [in comment](missing-in-comment.md) -->\n"
        "```\n[in fence](missing-in-fence.md)\n```\n"
        "[ref]: missing-ref.md\n"
    )
    problems = links.check_file(tmp_path / "doc.md", root=tmp_path)
    assert sorted(p.target for p in problems) == ["missing-ref.md", "missing.md", "other.md#nope"]
    assert sorted(p.line for p in problems) == [5, 5, 11]


def test_link_checker_accepts_workflow_routes_only_for_existing_workflows(links: ModuleType, tmp_path: Path) -> None:
    """`../../actions/workflows/x.yml` from the root is GitHub's route to /owner/repo/actions: checked, not skipped."""
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("name: CI\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text(
        "[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)\n"
        "[gone](../../actions/workflows/release.yml) [other route](../../issues) [too far](../../../x)\n"
    )
    (tmp_path / "docs" / "page.md").write_text("[wrong depth](../../actions/workflows/ci.yml)\n")
    problems = links.check_file(tmp_path / "README.md", root=tmp_path)
    assert sorted(p.target for p in problems) == ["../../../x", "../../actions/workflows/release.yml",
                                                  "../../issues"]
    assert [p.target for p in links.check_file(tmp_path / "docs" / "page.md", root=tmp_path)] == [
        "../../actions/workflows/ci.yml"]


def test_heading_slugs_follow_github(links: ModuleType) -> None:
    assert links.slug("`camlog predict`") == "camlog-predict"
    assert links.slug("Dev/test protocol") == "devtest-protocol"
    assert links.slug("The `tools` tier as an OpenAI-compatible loop") == "the-tools-tier-as-an-openai-compatible-loop"
    assert links.slug("See [docs](x.md) now") == "see-docs-now"


def test_no_dead_links_in_any_markdown_file(links: ModuleType) -> None:
    files = links.markdown_files(ROOT)
    assert ROOT / "README.md" in files and ROOT / "docs" / "MODEL_CARD.md" in files
    problems = [str(p) for f in files for p in links.check_file(f, ROOT)]
    assert not problems, "dead links:\n" + "\n".join(problems)


# ---------------------------------------------------------------- machine paths, e-mails, credentials
def test_hygiene_scanner_flags_what_it_should(hygiene: ModuleType) -> None:
    machine = "/" + "mnt/somebody/data"  # built at run time, so this file itself stays clean
    mail = "someone" + "@" + "corp.io"
    fake = {"OpenAI / Anthropic key": "sk-" + "a1B2c3D4" * 4, "GitHub token": "ghp_" + "Ab3" * 12,
            "Hugging Face token": "hf_" + "xY9" * 12, "AWS access key": "AKIA" + "ABCDEFGH23456789",
            "private key": "-----BEGIN RSA " + "PRIVATE KEY-----",
            "literal secret": 'api_key = "' + "q" * 24 + '"'}
    text = "\n".join([f"root = '{machine}'", f"contact: {mail}", *fake.values()])
    kinds = sorted(f.kind for f in hygiene.scan_text("docs/notes.md", text))
    assert kinds == sorted(["machine path", "e-mail address", *fake])
    # documented defaults may name the machine path; placeholders, bot addresses and diff lines are fine
    assert hygiene.scan_text("scripts/legacy/x.sh", f"ROOT=${{CAMLOG_ROOT:-{machine}}}") == []
    benign = ("Co-Authored-By: Bot <noreply" + "@example.com>\n" + "author 1+someone" + "@users.noreply.github.com\n"
              + "+" + "@pytest.mark.skipif(x)\n"
              "image user /home/camlog/.cache\nkey = 'EMPTY'\nwiring project/home/x\nrgb@m.T\n")
    assert hygiene.scan_text("docs/notes.md", benign) == []


def test_hygiene_scanner_flags_internal_names_outside_provenance_files(hygiene: ModuleType) -> None:
    name = "robo" + "dojo"  # built at run time, so this file itself stays clean
    assert [f.kind for f in hygiene.scan_text("camlog/x.py", f"reader = '{name}/usage.py'")] == ["internal name"]
    assert hygiene.scan_text("scripts/legacy/x.sh", f"CLI=${{CAMLOG_CLAUDE:-{name}/bin/claude}}") == []
    assert hygiene.scan_text("docs/dev/README.md", "dev" + "loop task cards") == []


def test_hygiene_path_checks_catch_benchmark_data_stray_media_and_huge_files(hygiene: ModuleType) -> None:
    kinds = {rel: [f.kind for f in hygiene.scan_path(rel, size)] for rel, size in [
        ("splits/real_dev.jsonl", 10), ("docs/bench/frames/real/R001/p50.webp", 10), ("docs/shot.png", 10),
        ("docs/figures/a.png", 10), ("camlog/demo/examples/x.webp", 10), ("results/agent/big.jsonl", 60_000_000),
        ("results/agent/mid.jsonl", 6_000_000)]}
    assert kinds["splits/real_dev.jsonl"] == ["benchmark data"]
    assert kinds["docs/bench/frames/real/R001/p50.webp"] == ["benchmark data"]
    assert kinds["docs/shot.png"][0].startswith("media outside")
    assert kinds["docs/figures/a.png"] == kinds["camlog/demo/examples/x.webp"] == []
    assert kinds["results/agent/big.jsonl"] == ["file > 50 MB"]
    assert kinds["results/agent/mid.jsonl"] == []  # above WARN_BYTES: a warning from large_files, not a finding


def test_history_scan_reports_old_revisions_and_fails_only_on_secrets_emails_and_huge_blobs(
        hygiene: ModuleType, tmp_path: Path) -> None:
    import subprocess

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path,
                       check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "run.sh").write_text("cd /" + "mnt/somebody/data\n")
    git("add", "."), git("commit", "-q", "-m", "old queue")
    (tmp_path / "run.sh").write_text("cd ${ROOT:-.}\n")
    git("add", "."), git("commit", "-q", "-m", "clean up\n\nCo-Authored-By: Bot <noreply" + "@example.com>")
    findings, large = hygiene.scan_history(tmp_path)
    assert [f.kind for f in findings] == ["machine path"] and findings[0].file.startswith("run.sh@")
    assert hygiene.history_failures(findings) == [] and large == []
    assert hygiene.main(["--root", str(tmp_path), "--history"]) == 0
    (tmp_path / "notes.md").write_text("ask " + "someone" + "@" + "corp.io\n")
    git("add", "."), git("commit", "-q", "-m", "notes")
    assert hygiene.main(["--root", str(tmp_path), "--history"]) == 1


def test_repository_has_no_machine_paths_emails_or_credentials(hygiene: ModuleType) -> None:
    findings = [str(f) for f in hygiene.scan(ROOT)]
    assert not findings, "hygiene findings:\n" + "\n".join(findings)


def test_path_allowlist_entries_exist(hygiene: ModuleType) -> None:
    """Every allowlist entry still matches a file, so the list cannot silently outlive what it excuses."""
    files = hygiene.repo_files(ROOT)
    for pattern in hygiene.PATH_ALLOWED:
        assert any(hygiene.fnmatch.fnmatch(f, pattern) for f in files), f"allowlist entry {pattern} matches nothing"


# ---------------------------------------------------------------- model card
def test_wilson_interval(card: ModuleType) -> None:
    lo, hi = card.wilson(5, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.2366, 0.7634)
    lo, hi = card.wilson(0, 10)
    assert lo == 0.0 and round(hi, 4) == 0.2775
    assert card.prop_ci(0.2, 65) == "0.200 [0.121, 0.313]"


def test_model_card_test_block_matches_docs_stats(card: ModuleType) -> None:
    text = (ROOT / "docs" / "MODEL_CARD.md").read_text()
    assert card.blocks(text)["test"] == card.render(card.STATS)["test"], "run scripts/model_card.py"
    assert text.startswith("---\n")  # Hugging Face front matter first
    meta = yaml.safe_load(text.split("---")[1])
    # the weights are published under Apache-2.0 like the code (task 40); no placeholder licence remains
    assert meta["license"] == "apache-2.0" and "license_name" not in meta and meta["library_name"] == "pytorch"
    for sha in json.loads((ROOT / "camlog" / "weights.json").read_text())["abstain"]["checkpoints_sha256"]:
        assert sha in text                         # the Download table lists every published checkpoint


def test_model_card_other_block_matches_runs(card: ModuleType) -> None:
    runs = Path(os.environ.get("CAMLOG_RUNS", ROOT / "runs"))
    rendered = card.render(card.STATS, runs)
    if "other" not in rendered:
        pytest.skip(f"no specialist metrics.json under {runs}/model (set CAMLOG_RUNS)")
    assert card.blocks((ROOT / "docs" / "MODEL_CARD.md").read_text())["other"] == rendered["other"]


def test_model_card_dominant_curve_note(card: ModuleType) -> None:
    m = {"per_class": {"a": "9/10", "b": "1/5", "c": "0/5"}}
    metrics = {s: {"x": m} for s in card.SEEDS}
    note = card._dominant_note(metrics, list(card.SEEDS), "x")
    assert "10 of its 20 Log items are `a`" in note and "1/10, 1/10, 1/10" in note
    m["per_class"] = {"a": "3/10", "b": "1/10", "c": "0/10"}
    assert card._dominant_note(metrics, list(card.SEEDS), "x") == ""


# ---------------------------------------------------------------- leftovers
def test_queue_scripts_live_in_legacy_with_a_note() -> None:
    # developer tools written in shell are not queues; each one is listed here by name
    tools = {"ci_local.sh"}
    queues = [p.name for p in (ROOT / "scripts").glob("*.sh") if p.name not in tools]
    assert not queues, f"shell queues belong in scripts/legacy/: {queues}"
    assert not (ROOT / "sync.sh").exists()
    note = (ROOT / "scripts" / "legacy" / "README.md").read_text()
    for sh in (ROOT / "scripts" / "legacy").glob("*.sh"):
        assert f"`{sh.name}`" in note, f"scripts/legacy/README.md does not explain {sh.name}"
