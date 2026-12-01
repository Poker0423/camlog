# Draft PR: implement the reserved `tools` tier

Status: **draft, not submitted; no code has been sent upstream.** Target: MediaStorm-Tech/MediaStormBench,
`CameraLogBench/cameralogbench/eval/`. The proposal ports [`camlog/toolloop.py`](../../camlog/toolloop.py) and
the measurement functions of [`camlog/measure.py`](../../camlog/measure.py). Everything below about upstream
refers to commit `baf2ab1`.

---

**Title:** eval: implement the `tools` tier (function-calling loop with measurement tools over the frames)

## Summary

`prompts.TIERS` lists a `tools` tier, but `prompts.build_user_text(..., "tools", ...)` raises
`NotImplementedError` ("it needs a function-calling loop that exposes measurement tools over the frame the model
sees"), and `runner.main` exits with code 2 when `--tiers tools` is given. This PR adds that loop. A model sees
the same frames and the same question as in `zero_shot`. It may also call measurement tools on those frames
before it answers in the usual JSON schema. Records keep the runner's format, so `eval.score` scores the tier
without changes.

## Design

- **Wire format.** OpenAI-compatible `/chat/completions` with `tools` / `tool_calls`, over `urllib` like
  `runner.call_api` (no SDK). The same code serves hosted APIs and local servers (for example vLLM).
- **Loop.** Send the messages and the tool schemas. Execute every returned tool call in-process and append the
  results as `role: tool` messages. Repeat until the model answers without tool calls, or until a round cap
  (default 12). The last round sets `tool_choice: "none"` to force an answer. One overall timeout per question.
- **Prompt.** `zero_shot` text with one added paragraph that names the available tools. The frames are attached
  inline exactly as in `zero_shot`. Without tools the request equals `zero_shot`, which gives a built-in control.
- **Tools.** Two cumulative sets, so the gain from measurement can be separated from the gain from the formulas:

  | set | tools | what they return |
  |---|---|---|
  | `measure` | `frame_stats`, `sample_region`, `find_patches` | 10-bit code values: percentiles, black floor, clip plateau, histogram, eyedropper means, flat patches |
  | `full` | + `curve_table`, `candidate_check`, `decode_region` | the published key code values of every option; which curves a frame rules out (decoded shadows below black, negative light, colours outside the spectral locus); a region decoded with one candidate curve |

  The tools take a 1-based frame number, never a path, and they see only the frames of the current question.
  The `full` tools are thin wrappers over `cameralogbench.curves` and `cameralogbench.evidence`, so the formulas
  stay the package's own. Errors come back as `{"error": ...}` without paths or tracebacks.
- **Records.** Every field of the current schema, plus `tools_used` (names in call order), `tool_rounds` and the
  tool set. `request_hash` must include the tool set and a tool-schema version, so resume never mixes records
  made with different tools.

## Changes (proposed)

| file | change |
|---|---|
| `eval/prompts.py` | `build_user_text` / `build_messages` accept `tools`: the `zero_shot` text plus the tool paragraph, with the frames attached as in `zero_shot`; `tools` joins `IMAGE_TIERS` for frame selection |
| `eval/tools.py` (new) | tool schemas and dispatch, ported from `camlog/toolloop.py` (`TOOLS`, `tool_specs`, `run_tool`) and the measurement functions of `camlog/measure.py` |
| `eval/runner.py` | `run_job` calls the loop for `tools`; `--tool-set {measure,full}` and `--max-tool-rounds`; the tool set and schema version in `request_hash`; the `NotImplementedError` guard in `main` removed |
| `tests/test_tools.py` (new) | the cases of camlog's `tests/test_toolloop.py` against a fake HTTP server: a tool round trip, no tools in the control, the forced answer at the round cap, HTTP and connection errors, malformed tool arguments, tool sets that grow cumulatively, rejected tools, path-free errors |

## Porting notes (differences from camlog's loop to resolve in the PR)

- camlog's loop sends every frame as `image/webp`; the runner picks the MIME type from the file suffix and sets
  `"detail": "high"`. The port should use the runner's `MIME` table and the same `detail` value as `zero_shot`.
- camlog's loop sends `chat_template_kwargs.enable_thinking` (a vLLM extension for hybrid-reasoning models).
  Upstream should use `runner.request_params` (token budget and effort per model) instead.
- camlog has a third tool level, `expert`, that adds its own synthetic-only classifier as a tool. It is not part
  of this proposal: the benchmark tier should not depend on a third-party model.
- Credentials come from the runner's `credentials(route)` instead of camlog's `CAMLOG_OPENAI_*` variables.

## Evidence that the tier measures something

camlog ran the same two tool sets as the `measure` / `full` arms through a different harness: Claude Opus 5.5 in
the Claude Code CLI, with the tools served by a per-question MCP server (`camlog/mcp_server.py`), not through this
loop. On camlog's held-out split of the real subset (265 Log clips, 2 option orders, 95 % clip-bootstrap CIs;
[docs/stats/test.md](../stats/test.md)):

| arm | Log accuracy |
|---|---|
| frames only (`view`, the `zero_shot` question) | 0.104 [0.072, 0.138] |
| + measurement and formula tools (`full`) | 0.166 [0.128, 0.206] |

Paired difference `full - view`: +0.062 [+0.025, +0.102], p = 0.0016. Tools also lowered not-Log recall
(0.698 to 0.534), and no arm ever answered `undetermined` on the `curve_absent` probe. The tier is therefore
informative in both directions. **No recorded result uses the OpenAI-compatible loop itself yet;** it is covered
by unit tests only. The PR should include a small `--dry-run` path and, if the maintainers want, one reference run.

## Checklist before opening

- [ ] Port and adapt the loop as above; keep the runner's record schema and resume semantics.
- [ ] Run the existing test suite and the new tests; check that `eval.score` reads `tools` records.
- [ ] Decide with the maintainers whether the tool paragraph changes `PROMPT_VERSION`. It should not, because
  the other tiers are unchanged.
- [ ] Licence: camlog's code is Apache-2.0, the same as the benchmark code, so the port can be contributed under
  the project's licence.
