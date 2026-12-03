# Security policy

## Supported versions

camlog is a research project. Only the latest release (currently 0.1.x) and the `main` branch get fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through GitHub's
**Security → Report a vulnerability** form of this repository (private vulnerability reporting). Include the
affected version or commit, the steps to reproduce, and what an attacker gains. You can expect a first reply
within two weeks; the fix and its disclosure are coordinated with you in the advisory.

## Scope

In scope is the code in this repository: the `camlog` package, the scripts, the Docker image and the GitHub
workflows. Problems in CameraLogBench's own code, in PyTorch, gradio, or the Claude Code / Codex CLIs belong to
those projects.

Known properties, documented rather than vulnerabilities (see [docs/architecture.md](docs/architecture.md)):

- **Agent runs.** The isolation of a Claude Code agent rests on the CLI's flags (built-in tools, user settings and
  session persistence disabled, one MCP server allowed); only the Codex backend runs in an OS sandbox. The MCP
  server `camlog.mcp_server` reads the frames it is given from the local disk. Run agents on a machine or in a
  container without secrets you would not show the model.
- **Checkpoints** are loaded with `torch.load(weights_only=True)` (`camlog.model.load_checkpoint`). Still, only
  load checkpoints from sources you trust.
- **The demo** (`camlog demo`) listens on `127.0.0.1` by default and never creates a gradio share link. Binding it
  to another address with `--host` exposes an unauthenticated upload form to that network.
- **Recorded results.** `results/agent/*.sealed` are encrypted so that the benchmark's labels are not
  redistributed; the key is derived from those labels (`camlog.results`). This protects the dataset licence, not
  a secret.
