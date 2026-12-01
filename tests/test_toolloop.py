"""camlog.toolloop against a scripted OpenAI-compatible server on localhost (http.server in a thread)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from camlog import toolloop


class MockChat:
    """Serves scripted /chat/completions replies in order (the last one repeats) and records each request."""

    def __init__(self) -> None:
        self.replies: list[tuple[int, dict | str]] = []
        self.requests: list[dict] = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server API
                body = self.rfile.read(int(self.headers["Content-Length"]))
                mock.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                      "json": json.loads(body)})
                status, reply = mock.replies[min(len(mock.requests), len(mock.replies)) - 1]
                data = reply.encode() if isinstance(reply, str) else json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def reply(self, content: str | None = None, tool_calls: list | None = None, usage: dict | None = None) -> None:
        msg = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        finish = "tool_calls" if tool_calls else "stop"
        self.replies.append((200, {"choices": [{"message": msg, "finish_reason": finish}],
                                   "usage": usage or {"prompt_tokens": 100, "completion_tokens": 10}}))


@pytest.fixture()
def chat(monkeypatch):
    mock = MockChat()
    t = threading.Thread(target=mock.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    monkeypatch.setattr(toolloop, "BASE", mock.base)
    monkeypatch.setattr(toolloop, "KEY", "test-key")
    yield mock
    mock.httpd.shutdown()
    mock.httpd.server_close()


def tool_call(name: str, args: dict | str, cid: str = "call_1") -> dict:
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


GREY_BOX = {"frame": 1, "x": 0.15, "y": 0.27, "w": 0.15, "h": 0.25}
ANSWER = '{"choice": "A", "top2": ["A", "B"]}'


def test_tool_call_round_trip(chat, make_frame, tmp_path):
    chat.reply(tool_calls=[tool_call("sample_region", GREY_BOX)], usage={"prompt_tokens": 100, "completion_tokens": 5})
    chat.reply(content=ANSWER, usage={"prompt_tokens": 300, "completion_tokens": 20})
    trace = tmp_path / "traces" / "t.jsonl"
    out = toolloop.call_openai("Which curve?", [make_frame("sony_slog3")], "measure", "local-model", None, 60, trace)

    assert out["error"] is None and out["raw"] == ANSWER
    assert out["tools"] == ["sample_region"] and out["turns"] == 2
    assert out["usage"] == {"prompt_tokens": 400, "completion_tokens": 25}
    first, second = (r["json"] for r in chat.requests)
    assert chat.requests[0]["path"] == "/v1/chat/completions" and chat.requests[0]["auth"] == "Bearer test-key"
    assert {t["function"]["name"] for t in first["tools"]} == {"frame_stats", "sample_region", "find_patches"}
    assert first["tool_choice"] == "auto" and first["model"] == "local-model"
    user = first["messages"][1]["content"]
    assert user[0]["image_url"]["url"].startswith("data:image/") and user[-1]["text"].endswith("Which curve?")
    tool_msg = second["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "call_1"
    assert json.loads(tool_msg["content"])["mean_rgb"][1] == pytest.approx(420, abs=4)    # S-Log3 grey
    assert "f.png" not in json.dumps(second)                                    # frames never named by path
    assert len(trace.read_text().splitlines()) == 2


def test_view_arm_offers_no_tools(chat, make_frame):
    chat.reply(content=ANSWER)
    out = toolloop.call_openai("Q", [make_frame()], "view", "m", "high", 60, None)
    assert out["raw"] == ANSWER and out["turns"] == 1
    req = chat.requests[0]["json"]
    assert "tools" not in req and req["messages"][1]["content"][-1]["text"] == "Q"


def test_stops_after_max_rounds_and_forces_an_answer_on_the_last(chat, make_frame, monkeypatch):
    monkeypatch.setattr(toolloop, "MAX_ROUNDS", 2)
    chat.reply(tool_calls=[tool_call("curve_table", {})])
    out = toolloop.call_openai("Q", [make_frame()], "full", "m", None, 60, None)
    assert out["error"] == "no final answer" and out["raw"] is None
    assert len(chat.requests) == 3 and out["tools"] == ["curve_table"] * 3
    assert [r["json"]["tool_choice"] for r in chat.requests] == ["auto", "auto", "none"]


def test_http_error_is_reported(chat, make_frame):
    chat.replies.append((500, "model crashed"))
    out = toolloop.call_openai("Q", [make_frame()], "measure", "m", None, 60, None)
    assert out["raw"] is None and out["error"].startswith("http 500") and "model crashed" in out["error"]


def test_unreachable_server_is_reported(make_frame, monkeypatch):
    monkeypatch.setattr(toolloop, "BASE", "http://127.0.0.1:9/v1")              # discard port: nothing listens
    out = toolloop.call_openai("Q", [make_frame()], "view", "m", None, 60, None)
    assert out["raw"] is None and out["error"].startswith("request failed")


def test_empty_answer_and_malformed_tool_arguments(chat, make_frame):
    chat.reply(tool_calls=[tool_call("sample_region", "{not json", "c1")])
    chat.reply(content="")
    out = toolloop.call_openai("Q", [make_frame()], "measure", "m", None, 60, None)
    assert out["error"] == "empty answer" and out["tools"] == ["sample_region"]
    assert "frame must be between 1 and 1" in chat.requests[1]["json"]["messages"][-1]["content"]


def test_tool_specs_grow_with_the_arm():
    names = {arm: {s["function"]["name"] for s in toolloop.tool_specs(arm)} for arm in toolloop.ARMS}
    assert names["view"] == set()
    assert names["measure"] < names["full"] < names["expert"]
    assert names["expert"] - names["full"] == {"specialist_model"}


def test_run_tool_rejects_what_the_arm_does_not_allow(make_frame):
    frames = [make_frame()]
    assert "no tool named" in json.loads(toolloop.run_tool("curve_table", {}, frames, "measure"))["error"]
    assert "no tool named" in json.loads(toolloop.run_tool("rm_rf", {}, frames, "expert"))["error"]
    assert "between 1 and 1" in json.loads(toolloop.run_tool("frame_stats", {"frame": 2}, frames, "full"))["error"]
    bad = json.loads(toolloop.run_tool("sample_region", {**GREY_BOX, "x": "left"}, frames, "full"))
    assert bad["error"].startswith("bad arguments")


def test_run_tool_failures_hide_the_path(tmp_path):
    missing = str(tmp_path / "private_folder" / "x.png")
    err = json.loads(toolloop.run_tool("frame_stats", {"frame": 1}, [missing], "full"))["error"]
    assert err.startswith("measurement failed") and "private_folder" not in err


def test_run_tool_full_set_and_specialist(make_frame, tiny_ckpt, monkeypatch):
    monkeypatch.setenv("CAMLOG_CKPT", str(tiny_ckpt))
    frames = [make_frame()]
    for name, args in [("find_patches", {"frame": 1}), ("candidate_check", {"frame": 1}),
                       ("decode_region", {**GREY_BOX, "curve": "sony_slog3"}), ("specialist_model", {})]:
        out = json.loads(toolloop.run_tool(name, args, frames, "expert"))
        assert "error" not in out, name
    dec = json.loads(toolloop.run_tool("decode_region", {**GREY_BOX, "curve": "sony_slog3"}, frames, "expert"))
    assert dec["stops_vs_18pct_grey"] == pytest.approx(0, abs=0.05)
