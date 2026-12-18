"""The online backend: the real anthropic SDK against a fake Messages API (streaming), no network."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("anthropic")

from exception_agent import server_run  # noqa: E402
from exception_agent.actions import ACTION_SCHEMA  # noqa: E402
from exception_agent import handoff  # noqa: E402
from exception_agent.llm import (AnthropicLLM, ClaudeCodeLLM, HandoffLLM, LLMError, extract_json,  # noqa: E402
                                 wire_schema)
from exception_agent.repair_actions import REPAIR_SCHEMA, parse_repair_action  # noqa: E402
from tests.test_server_run import cases, make_case  # noqa: E402,F401

PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
                    "0000000d49444154789c6360000002000001e221bc330000000049454e44ae426082")
DISMISS = {"action": "dismiss", "reason": "a real step", "target": "", "geometry": None,
           "params": {k: None for k in REPAIR_SCHEMA["properties"]["params"]["anyOf"][0]["required"]},
           "diagnosis": "roof equipment in the DSM"}


class FakeClaude:
    """Messages API over SSE: replays answers (a str, or a dict of overrides) and records requests."""

    def __init__(self, answers=()):
        self.answers, self.requests, self.paths = list(answers), [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.paths.append(self.path)
                self._json(200, {"id": self.path.rsplit("/", 1)[-1], "type": "model", "display_name": "fake",
                                 "created_at": "2026-01-01T00:00:00Z"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({**body, "_beta": self.headers.get("anthropic-beta"), "_path": self.path})
                answer = outer.answers.pop(0) if outer.answers else json.dumps(
                    {"action": "give_up", "reason": "r", "target": "", "geometry": None, "diagnosis": "out of ideas"})
                answer = {"text": answer} if isinstance(answer, str) else answer
                if "status" in answer:
                    return self._json(answer["status"], {"type": "error", "error": {
                        "type": "invalid_request_error", "message": answer["message"]}})
                events = [("message_start", {"type": "message_start", "message": {
                    "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 100, "output_tokens": 0, "cache_creation_input_tokens": 40,
                              "cache_read_input_tokens": 60}}})]
                blocks = [("thinking", {"type": "thinking", "thinking": "", "signature": ""},
                           {"type": "thinking_delta", "thinking": answer.get("thinking", "the ridge is level")})]
                if answer.get("text"):
                    blocks.append(("text", {"type": "text", "text": ""}, {"type": "text_delta", "text": answer["text"]}))
                for i, (_, start, delta) in enumerate(blocks):
                    events += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": start}),
                               ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": delta}),
                               ("content_block_stop", {"type": "content_block_stop", "index": i})]
                events += [("message_delta", {"type": "message_delta", "delta": {
                    "stop_reason": answer.get("stop_reason", "end_turn"), "stop_sequence": None},
                    "usage": {"output_tokens": 25}}), ("message_stop", {"type": "message_stop"})]
                data = "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()

    def llm(self, **kw):
        return AnthropicLLM(api_key="test", base_url=self.url, max_retries=0, **kw)


@pytest.fixture
def claude():
    srv = FakeClaude()
    yield srv
    srv.close()


MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "region R3"}]


def _unions(node) -> int:
    if isinstance(node, list):
        return sum(_unions(n) for n in node)
    if not isinstance(node, dict):
        return 0
    return int("anyOf" in node or isinstance(node.get("type"), list)) + sum(_unions(v) for v in node.values())


def test_wire_schema_stays_under_the_api_limits():
    for schema in (REPAIR_SCHEMA, ACTION_SCHEMA):
        wire, denulled = wire_schema(schema)
        text = json.dumps(wire)
        assert _unions(wire) <= 16 and "maxItems" not in text and '"minItems": 4' not in text
        assert denulled == ["target", "diagnosis"]
    assert wire_schema(REPAIR_SCHEMA)[0]["properties"]["params"]["type"] == "object"
    assert "anyOf" in REPAIR_SCHEMA["properties"]["params"]        # the harness's own schema is untouched


def test_request_shape(tmp_path, claude):
    png = tmp_path / "roof.png"
    png.write_bytes(PNG)
    body = claude.llm().build_request(MESSAGES, REPAIR_SCHEMA, [("Roof image:", str(png))], "b1")
    assert body["model"] == "claude-opus-5-5" and "temperature" not in body
    assert body["system"] == [{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"]["effort"] == "high" and body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default" and body["betas"] == ["server-side-fallback-2026-07-01"]
    label, image, text = body["messages"][0]["content"]
    assert label == {"type": "text", "text": "Roof image:"} and text == {"type": "text", "text": "region R3"}
    assert image["source"]["media_type"] == "image/png" and image["source"]["type"] == "base64"
    plain = claude.llm(json_mode="none", fallbacks=False, vision=False, effort="low").build_request(
        MESSAGES, REPAIR_SCHEMA, [("Roof image:", str(png))])
    assert plain["messages"] == [MESSAGES[1]] and plain["output_config"] == {"effort": "low"} and "betas" not in plain


def test_answer_usage_and_thinking_through_the_sdk(tmp_path, claude):
    claude.answers = [json.dumps(DISMISS)]
    png = tmp_path / "roof.png"
    png.write_bytes(PNG)
    llm = claude.llm()
    raw = llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0, [("Roof image:", str(png))])
    action = parse_repair_action(raw)                      # "" came back as null: the harness schema holds
    assert action["action"] == "dismiss" and action["target"] is None
    sent = claude.requests[0]
    assert sent["stream"] is True and sent["_beta"] == "server-side-fallback-2026-07-01"
    assert sent["output_config"]["format"]["schema"]["properties"]["target"]["type"] == "string"
    assert llm.usage == {"requests": 1, "input_tokens": 100, "output_tokens": 25,
                         "cache_creation_input_tokens": 40, "cache_read_input_tokens": 60}
    assert llm.last_call["thinking_summary"] == "the ridge is level" and llm.last_call["stop_reason"] == "end_turn"


def test_pictures_shared_with_the_previous_step_are_cached(tmp_path, claude):
    paths = []
    for name in ("roof", "dsm", "step1", "step2"):
        (tmp_path / f"{name}.png").write_bytes(PNG)
        paths.append(str(tmp_path / f"{name}.png"))
    llm = claude.llm()
    llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0, [("Roof:", paths[0]), ("DSM:", paths[1]), ("Region:", paths[2])])
    llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0, [("Roof:", paths[0]), ("DSM:", paths[1]), ("Region:", paths[3])])
    first, second = (r["messages"][0]["content"] for r in claude.requests)
    assert not any("cache_control" in part for part in first)
    assert [i for i, part in enumerate(second) if "cache_control" in part] == [3]    # the DSM picture, the last shared


def test_a_refused_schema_falls_back_to_the_prompt(claude):
    claude.answers = [{"status": 400, "message": "Schema is too complex for compilation."},
                      "Here it is:\n```json\n" + json.dumps({**DISMISS, "target": None}) + "\n```"]
    llm = claude.llm()
    raw = llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0)
    assert parse_repair_action(raw)["action"] == "dismiss"
    assert "format" in claude.requests[0]["output_config"] and "format" not in claude.requests[1]["output_config"]
    assert llm.json_mode == "none" and "refused the schema" in llm.notes[0]
    llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0)
    assert "format" not in claude.requests[2]["output_config"]           # remembered for the rest of the run


def test_refusal_empty_answer_and_api_errors_are_endpoint_errors(claude):
    claude.answers = [{"text": "", "stop_reason": "refusal"}, {"text": "", "stop_reason": "max_tokens"},
                      {"status": 400, "message": "image exceeds 5 MB"}]
    llm = claude.llm()
    with pytest.raises(LLMError, match="declined"):
        llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0)
    with pytest.raises(LLMError, match="raise --max-tokens"):
        llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0)
    with pytest.raises(LLMError, match="400"):
        llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0)
    assert llm.json_mode == "schema"


def test_extract_json():
    assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json('The answer: {"a": {"b": 2}} as asked') == '{"a": {"b": 2}}'
    assert extract_json(' {"a": 1} ') == '{"a": 1}'


def test_one_command_run_on_the_claude_backend(tmp_path, cases, claude):  # noqa: F811
    out = tmp_path / "runs/opus"
    server_run.main(["--cases", str(cases), "--queue", str(tmp_path / "queue"), "--out", str(out),
                     "--llm", "anthropic", "--base-url", claude.url, "--api-key", "test",
                     "--scorer", "stub", "--loop", "legacy", "--effort", "medium"])
    assert (tmp_path / "runs/opus.zip").exists() and claude.paths == ["/v1/models/claude-opus-5-5"]
    info = json.loads((out / "run_info.json").read_text())
    assert info["llm"] == "anthropic" and info["model"] == "claude-opus-5-5" and info["effort"] == "medium"
    assert info["max_tokens"] == 16000 and info["llm_usage"]["requests"] == len(claude.requests) >= 1
    steps = [json.loads(line) for line in (out / "case_A/steps.jsonl").read_text().splitlines()]
    assert steps[0]["llm_call"]["model"] == "claude-opus-5-5" and steps[0]["llm_call"]["output_tokens"] == 25


def test_handoff_round_trip(tmp_path, capsys, monkeypatch):
    import io
    folder = tmp_path / "handoff"
    llm = HandoffLLM(folder, poll_s=0.05)
    png = tmp_path / "roof.png"
    png.write_bytes(PNG)

    def model():                                    # whoever plays the model: next, then answer
        while handoff.open_request(folder) is None:
            pass
        assert handoff.main(["next", str(folder)]) == 0
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({**DISMISS, "target": None})))
        assert handoff.main(["answer", str(folder), "1"]) == 0

    worker = threading.Thread(target=model)
    worker.start()
    raw = llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 20.0, [("Roof image:", str(png))])
    worker.join()
    assert parse_repair_action(raw)["action"] == "dismiss" and (folder / "system.md").read_text() == "rules"
    shown = capsys.readouterr().out
    assert "REQUEST 1 (building b1)" in shown and "region R3" in shown and f"- Roof image: {png}" in shown
    with pytest.raises(LLMError, match="no answer to request 2"):
        llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 0.2)
    llm.close()
    (folder / "answer_002.json").write_text("{}")
    assert handoff.main(["next", str(folder)]) == 0 and "FINISHED" in capsys.readouterr().out


def test_claude_code_backend_with_a_fake_cli(tmp_path, monkeypatch):
    fake = tmp_path / "bin/claude"
    fake.parent.mkdir()
    fake.write_text("""#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
request = json.loads(sys.stdin.readline())
json.dump({"args": args, "request": request, "system": open(args[args.index("--system-prompt-file") + 1]).read()},
          open(__file__ + ".seen", "w"))
print(json.dumps({"type": "system", "subtype": "init"}))
print(json.dumps({"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "level ridge"}]}}))
out = {"type": "result", "is_error": False, "result": "", "stop_reason": "end_turn", "num_turns": 2,
       "total_cost_usd": 0.02, "modelUsage": {"claude-opus-5-5": {}},
       "usage": {"input_tokens": 90, "output_tokens": 30, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 0}}
if "--json-schema" in args:
    out["structured_output"] = %s
else:
    out["result"] = "ok"
print(json.dumps(out))
""" % repr(DISMISS))
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:" + __import__("os").environ["PATH"])
    png = tmp_path / "roof.png"
    png.write_bytes(PNG)
    llm = ClaudeCodeLLM()
    llm.check()
    raw = llm.complete(MESSAGES, REPAIR_SCHEMA, "b1", 30.0, [("Roof image:", str(png))])
    assert parse_repair_action(raw)["target"] is None
    seen = json.loads((tmp_path / "bin/claude.seen").read_text())
    assert seen["system"] == "rules" and seen["args"][:5] == ["-p", "--model", "claude-opus-5-5", "--effort", "high"]
    assert seen["args"][seen["args"].index("--tools") + 1] == ""
    kinds = [part["type"] for part in seen["request"]["message"]["content"]]
    assert kinds == ["text", "image", "text"]
    assert llm.usage["requests"] == 1 and llm.usage["output_tokens"] == 30 and llm.usage["cost_usd"] == 0.02
    assert llm.last_call["thinking_summary"] == "level ridge" and llm.last_call["turns"] == 2
