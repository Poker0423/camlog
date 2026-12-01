"""camlog.mcp_server: tools offered per arm, frames addressed by number only, errors without file paths.

The server configures itself from the environment at import time, so each test imports a fresh copy.
"""
import asyncio
import importlib
import json
import sys

import pytest
from mcp.server.fastmcp.exceptions import ToolError

ARM_TOOLS = {
    "view": {"view_frame"},
    "measure": {"view_frame", "frame_stats", "sample_region", "find_patches"},
    "full": {"view_frame", "frame_stats", "sample_region", "find_patches", "curve_table", "candidate_check",
             "decode_region"},
}
ARM_TOOLS["expert"] = ARM_TOOLS["full"] | {"specialist_model"}


@pytest.fixture()
def server(monkeypatch):
    """Factory: import camlog.mcp_server configured for one arm and frame list."""
    def load(arm: str, frames: list[str], ckpt: str = ""):
        monkeypatch.setenv("CAMLOG_ARM", arm)
        monkeypatch.setenv("CAMLOG_FRAMES", "|".join(frames))
        monkeypatch.setenv("CAMLOG_CKPT", ckpt)
        monkeypatch.delitem(sys.modules, "camlog.mcp_server", raising=False)
        return importlib.import_module("camlog.mcp_server")
    return load


def tools(mod) -> dict:
    return {t.name: t for t in asyncio.run(mod.mcp.list_tools())}


def content(mod, name: str, args: dict) -> list:
    """Content blocks of one tool call (FastMCP also returns structured output for text tools)."""
    out = asyncio.run(mod.mcp.call_tool(name, args))
    return list(out[0] if isinstance(out, tuple) else out)


def call(mod, name: str, args: dict) -> str:
    return content(mod, name, args)[0].text


@pytest.mark.parametrize("arm", list(ARM_TOOLS))
def test_each_arm_offers_exactly_its_tools(server, arm):
    assert set(tools(server(arm, ["a.png"]))) == ARM_TOOLS[arm]


def test_tool_arguments_never_include_a_path(server):
    for t in tools(server("expert", ["a.png"])).values():
        assert set(t.inputSchema.get("properties", {})) <= {"frame", "x", "y", "w", "h", "curve"}, t.name


def test_unknown_arm_refuses_to_start(server):
    with pytest.raises(SystemExit):
        server("everything", ["a.png"])


def test_frames_are_addressed_by_number(server, make_frame):
    mod = server("full", [make_frame("sony_slog3", name="one.png"), make_frame("apple_log", name="two.png")])
    s1 = json.loads(call(mod, "sample_region", {"frame": 1, "x": 0.15, "y": 0.27, "w": 0.15, "h": 0.25}))
    s2 = json.loads(call(mod, "sample_region", {"frame": 2, "x": 0.15, "y": 0.27, "w": 0.15, "h": 0.25}))
    assert s1["mean_rgb"][1] == pytest.approx(420, abs=4)                     # S-Log3 grey
    assert s2["mean_rgb"][1] == pytest.approx(500, abs=4)                     # Apple Log grey
    for bad in (0, 3):
        with pytest.raises(ToolError, match="between 1 and 2"):
            call(mod, "frame_stats", {"frame": bad})


def test_measurement_tools_return_path_free_json(server, make_frame):
    path = make_frame("sony_slog3", name="secret_name.png")
    mod = server("full", [path])
    for name, args in [("frame_stats", {"frame": 1}), ("find_patches", {"frame": 1}), ("curve_table", {}),
                       ("candidate_check", {"frame": 1}),
                       ("decode_region", {"frame": 1, "x": 0.15, "y": 0.27, "w": 0.15, "h": 0.25,
                                          "curve": "sony_slog3"})]:
        text = call(mod, name, args)
        json.loads(text)
        assert "secret_name" not in text and str(path) not in text, name
    img = content(mod, "view_frame", {"frame": 1})
    assert img[0].type == "image" and img[0].mimeType == "image/png"


def test_errors_do_not_leak_the_file_path(server, tmp_path):
    missing = str(tmp_path / "hidden_dir" / "clip.png")
    mod = server("measure", [missing])
    with pytest.raises(ToolError) as e:
        call(mod, "frame_stats", {"frame": 1})
    msg = str(e.value)
    assert "hidden_dir" not in msg and "clip.png" not in msg
    assert msg.endswith("measurement failed (OSError)")                       # exception type only


def test_safe_passes_value_errors_and_masks_the_rest(server):
    mod = server("view", ["a.png"])

    def bad_value():
        raise ValueError("frame must be between 1 and 1")

    def leaky():
        raise OSError("/very/private/path.png: permission denied")

    with pytest.raises(ValueError, match="between"):
        mod._safe(bad_value)
    with pytest.raises(RuntimeError) as e:
        mod._safe(leaky)
    assert str(e.value) == "measurement failed (OSError)" and e.value.__cause__ is None
    assert mod._safe(lambda a, b: a + b, 2, 3) == 5


def test_specialist_tool_uses_the_configured_checkpoint(server, make_frame, tiny_ckpt):
    mod = server("expert", [make_frame("sony_slog3")], str(tiny_ckpt))
    out = json.loads(call(mod, "specialist_model", {}))
    assert len(out["per_frame"]) == 1 and out["clip"]
