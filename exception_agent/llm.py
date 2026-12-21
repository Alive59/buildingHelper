"""LLM clients. Each returns the raw text of one completion."""
import base64
import copy
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Protocol


class LLMError(RuntimeError):
    """The endpoint itself failed (not a bad answer)."""


class LLMClient(Protocol):
    def complete(self, messages: list[dict], schema: dict, building_id: str,
                 timeout_s: float, images: list[tuple[str, str]] = ()) -> str:
        """images: (label, file path) pairs for the last user message; text-only clients ignore them."""


class StubLLM:
    """Replays scripted outputs per building; gives up when the script runs out.

    script: {building_id: [action-dict or raw string, ...]}
    """

    def __init__(self, script: dict):
        self.script = script
        self.cursor: dict[str, int] = {}

    def complete(self, messages, schema, building_id, timeout_s, images=()):
        if "closer" in (schema.get("properties") or {}):     # the roof-image check of --keep-by evidence
            verdicts = self.script.get(building_id, [])      # scripted under "<building id>#keep", else "same"
            i = self.cursor.get(building_id, 0)
            self.cursor[building_id] = i + 1
            return json.dumps(verdicts[i] if i < len(verdicts) else {"closer": "same", "reason": "stub"})
        steps = self.script.get(building_id, [])
        i = self.cursor.get(building_id, 0)
        self.cursor[building_id] = i + 1
        if i >= len(steps):
            return json.dumps({**{k: None for k in schema.get("required", ())},
                               "action": "give_up", "reason": "stub script exhausted", "target": None,
                               "geometry": None, "diagnosis": "stub LLM has no further scripted step"})
        step = steps[i]
        return step if isinstance(step, str) else json.dumps(step)


class AcceptLLM:
    """No model: answers every surfaces region with the first option the region offers, builds every
    split an underfit region offers, dismisses the shape region, and gives up on anything else. A yardstick for the surfaces regime (what the loop does when every part
    and plane the DSM proposes is built), not a way to run the loop: it decides nothing."""

    def complete(self, messages, schema, building_id, timeout_s, images=()):
        import re
        if "closer" in (schema.get("properties") or {}):     # the roof-image check: no model, no judgement
            return json.dumps({"closer": "same", "reason": "accept-all yardstick"})
        user = messages[-1]["content"]
        empty = {k: None for k in schema["properties"]["params"]["anyOf"][0]["required"]}
        if "\n- split_surface:" in user:          # an underfit region: the split or the rounded edge on offer
            return json.dumps({"action": "split_surface", "reason": "accept-all yardstick", "target": None,
                               "params": empty, "geometry": None, "diagnosis": None})
        if "\n- fit_terraces:" in user:           # terraces: the re-cut on offer
            return json.dumps({"action": "fit_terraces", "reason": "accept-all yardstick", "target": None,
                               "params": empty, "geometry": None, "diagnosis": None})
        if "\n- clean_noise:" in user:            # noise: the tiny face or sliver goes to its neighbours
            return json.dumps({"action": "clean_noise", "reason": "accept-all yardstick", "target": None,
                               "params": empty, "geometry": None, "diagnosis": None})
        if "\n- move_line:" in user:              # a ridge or step off the DSM's line: the move on offer
            return json.dumps({"action": "move_line", "reason": "accept-all yardstick", "target": None,
                               "params": empty, "geometry": None, "diagnosis": None})
        if "\n- fit_prism:" in user:              # the shape region needs a judgement of the pictures: none here
            return json.dumps({"action": "dismiss", "reason": "accept-all yardstick", "target": None, "params": None,
                               "geometry": None, "diagnosis": "the accept-all yardstick does not judge shapes"})
        offer = re.search(r'Offered, by "(level|plane)"', user)
        action = "build_part" if "\n- build_part:" in user else "replane_surface" if "\n- replane_surface:" in user else None
        if not offer or not action:
            return json.dumps({"action": "give_up", "reason": "not a surfaces region", "target": None, "params": None,
                               "geometry": None, "diagnosis": "the accept-all yardstick answers surfaces regions only"})
        named = re.search(r"Parts you may name: (\S+?)(,|\n|$)", user)
        return json.dumps({"action": action, "reason": "accept-all yardstick",
                           "target": named.group(1) if action == "replane_surface" and named else None,
                           "params": {**empty, "by": offer.group(1)}, "geometry": None, "diagnosis": None})


class RuleLLM:
    """No model: at a prism region of `--prism-pick rule` it applies the stated rule to the listed table and
    nothing else (the lowest BIC; among kinds within 2 of it the one with the fewest numbers; dismiss when
    the mesh as it is has the lowest BIC, or when this region was answered before). Every other region is
    dismissed. A yardstick for what the table alone decides, without the roof image: it judges nothing."""

    KIND = re.compile(r"(\w+) \([^)]*code \d+\) ([\d.]+) m, (\d+) numbers, BIC (-?[\d.]+)")
    MESH = re.compile(r"the mesh as it is \(keep: dismiss\) ([\d.]+) m, (\d+) numbers, BIC (-?[\d.]+)")

    def complete(self, messages, schema, building_id, timeout_s, images=()):
        if "closer" in (schema.get("properties") or {}):
            return json.dumps({"closer": "same", "reason": "rule yardstick"})
        user = messages[-1]["content"]
        empty = {k: None for k in schema["properties"]["params"]["anyOf"][0]["required"]}

        def dismiss(why):
            return json.dumps({"action": "dismiss", "reason": "rule yardstick", "target": None, "params": None,
                               "geometry": None, "diagnosis": why})
        region = re.search(r"REGION: (.*)", user)
        named = re.search(r"Parts you may name: (.*)", user)
        if "\n- fit_prism:" not in user or not region or not named:
            return dismiss("the rule yardstick answers prism regions only")
        text = user[region.start():]
        if "Earlier tries on this region:" in text:
            return dismiss("answered before")
        table = text[:text.index("Parts you may name:")]
        line = next((ln for ln in table.splitlines() if ln.startswith("- ") and "BIC" in ln), "")
        kinds = [(float(b), int(n), name) for name, _, n, b in self.KIND.findall(line)]
        mesh = self.MESH.search(line)
        if not kinds:
            return dismiss("no kind is listed")
        low = min(kinds)[0]
        bic, _, name = min((k for k in kinds if k[0] <= low + 2.0), key=lambda k: (k[1], k[0]))
        if mesh and float(mesh.group(3)) <= bic:
            return dismiss("the mesh as it is has the lowest BIC")
        return json.dumps({"action": "fit_prism", "reason": f"rule yardstick: {name}, BIC {bic:.1f}", "target": None,
                           "params": {**empty, "surfaces": [n.strip() for n in named.group(1).split(",") if n.strip()],
                                      "by": name}, "geometry": None, "diagnosis": None})


class OpenAICompatLLM:
    """Chat-completions client for a local OpenAI-compatible server.

    json_mode: "schema" sends response_format json_schema (vLLM, llama.cpp server,
    Ollama, LM Studio); "object" sends json_object; "none" relies on the prompt.
    Output is validated by the harness in every mode.
    vision: attach images (roof image, render of the last build) as image_url parts.
    extra_body: merged into the request, e.g. server-specific switches for thinking mode.
    """

    def __init__(self, base_url: str, model: str, api_key: str = "none",
                 json_mode: str = "schema", temperature: float = 0.2, max_tokens: int = 2048,
                 vision: bool = True, extra_body: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.json_mode = model, api_key, json_mode
        self.temperature, self.max_tokens = temperature, max_tokens
        self.vision, self.extra_body = vision, extra_body or {}

    def build_body(self, messages, schema, images=()) -> dict:
        if self.vision and images:
            parts = [{"type": "text", "text": messages[-1]["content"]}]
            for label, path in images:
                mime = "image/jpeg" if Path(path).suffix.lower() in (".jpg", ".jpeg") else "image/png"
                data = base64.b64encode(Path(path).read_bytes()).decode()
                parts += [{"type": "text", "text": label},
                          {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}]
            messages = messages[:-1] + [{**messages[-1], "content": parts}]
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature, "max_tokens": self.max_tokens, **self.extra_body}
        if self.json_mode == "schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "agent_action", "strict": True, "schema": schema}}
        elif self.json_mode == "object":
            body["response_format"] = {"type": "json_object"}
        return body

    def complete(self, messages, schema, building_id, timeout_s, images=()):
        try:
            body = self.build_body(messages, schema, images)
        except OSError as e:
            raise LLMError(f"cannot read image: {e}") from e
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=max(timeout_s, 1.0)) as resp:
                data = json.load(resp)
            text = data["choices"][0]["message"]["content"] or ""
            # Thinking models may put their reasoning inline before the answer.
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        except Exception as e:  # network, HTTP, malformed response
            raise LLMError(f"{type(e).__name__}: {e}") from e


ANTHROPIC_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
_IMAGE_BYTES = 3_500_000      # the API takes 5 MB per image after base64
_IMAGE_EDGE = 2576            # the long edge the model reads at full resolution


def wire_schema(schema: dict) -> tuple[dict, list[str]]:
    """The schema as the Claude API's JSON output takes it, and the top-level keys whose null became "".

    The API compiles the schema into a grammar and limits it: no array sizes above one, and at most 16
    properties with a union type. So array sizes go, `params` is always an object (all null when unused) and
    a top-level string-or-null becomes a string with "" for none, which complete() turns back into null.
    The harness validates every answer against the full schema as before.
    """
    def strip(node):
        if isinstance(node, list):
            return [strip(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = {k: strip(v) for k, v in node.items() if k not in ("maxItems", "minimum", "maximum")}
        if out.get("minItems", 0) > 1:
            del out["minItems"]
        return out

    wire, denulled = strip(copy.deepcopy(schema)), []
    for key, prop in wire.get("properties", {}).items():
        if prop.get("type") == ["string", "null"]:
            prop["type"] = "string"
            prop["description"] = (prop.get("description", "") + '; "" when none').lstrip("; ")
            denulled.append(key)
        elif key == "params" and "anyOf" in prop:
            objects = [alt for alt in prop["anyOf"] if alt.get("type") == "object"]
            if len(objects) == 1:
                wire["properties"][key] = {**objects[0], "description": "every field null when the action takes none"}
    return wire, denulled


def extract_json(text: str) -> str:
    """The JSON object in an answer that may carry a code fence or a sentence around it."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if fenced:
        return fenced.group(1)
    if not text.startswith("{") and "{" in text and "}" in text:
        return text[text.index("{"):text.rindex("}") + 1]
    return text


class AnthropicLLM:
    """Claude through the Messages API (official `anthropic` SDK): the online backend of the same loop.

    What differs from the local client:
    - the system prompt is a cached block; pictures shared with the previous step of the same building
      (the roof image, the height map) are cached too;
    - pictures come first, each under its label, the turn's text last;
    - json_mode "schema" sends the answer schema as a JSON output format (wire_schema); if the API refuses
      the schema the client falls back to the prompt alone ("none") for the rest of the run;
    - thinking is adaptive and cannot be turned off; `effort` sets its depth; there is no temperature;
    - a declined request is re-run on Anthropic's fallback model (fallbacks=True);
    - token usage is summed in `usage`, the last call is in `last_call`.
    Credentials: api_key, else ANTHROPIC_API_KEY, else the profile of `ant auth login`.
    """

    def __init__(self, model: str = ANTHROPIC_MODEL, api_key: str | None = None, base_url: str | None = None,
                 json_mode: str = "schema", effort: str = "high", max_tokens: int = 16000, vision: bool = True,
                 fallbacks: bool = True, max_retries: int = 4):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("the Claude backend needs the anthropic package: pip install anthropic") from e
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
        self._sdk = anthropic
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url, max_retries=max_retries)
        self.model, self.effort, self.max_tokens, self.vision = model, effort, max_tokens, vision
        self.json_mode = "schema" if json_mode == "schema" else "none"
        self.fallbacks = fallbacks
        self.notes: list[str] = []
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0,
                      "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        self.last_call: dict | None = None
        self._shown: dict[str, list[tuple[str, str]]] = {}

    def check(self) -> None:
        """Credentials work and the model exists; raises LLMError with what to do otherwise."""
        sdk = self._sdk
        try:
            self.client.models.retrieve(self.model)
        except sdk.AuthenticationError as e:
            raise LLMError("no valid Claude API credentials: run `ant auth login` or set ANTHROPIC_API_KEY "
                           f"({e.message})") from e
        except sdk.NotFoundError as e:
            raise LLMError(f"model {self.model!r} is not served by the Claude API ({e.message})") from e
        except sdk.APIStatusError as e:
            raise LLMError(f"the Claude API answered {e.status_code}: {e.message}") from e
        except sdk.APIConnectionError as e:
            raise LLMError(f"cannot reach the Claude API: {e}") from e
        except Exception as e:  # no credentials at all: the SDK raises before any request
            raise LLMError(f"{type(e).__name__}: {e}; run `ant auth login` or set ANTHROPIC_API_KEY") from e

    @staticmethod
    def _image(path: str) -> dict:
        data, mime = Path(path).read_bytes(), "image/png"
        if Path(path).suffix.lower() in (".jpg", ".jpeg"):
            mime = "image/jpeg"
        if len(data) > _IMAGE_BYTES:
            from PIL import Image
            picture = Image.open(io.BytesIO(data)).convert("RGB")
            picture.thumbnail((_IMAGE_EDGE, _IMAGE_EDGE))
            buffer = io.BytesIO()
            picture.save(buffer, "JPEG", quality=90)
            data, mime = buffer.getvalue(), "image/jpeg"
        return {"type": "image", "source": {"type": "base64", "media_type": mime,
                                            "data": base64.standard_b64encode(data).decode()}}

    def build_request(self, messages, schema, images=(), building_id: str | None = None) -> dict:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        images = list(images) if self.vision else []
        if images:
            # Pictures this building also got on its previous step stay byte-identical: cache up to the last one.
            before = self._shown.get(building_id, []) if building_id is not None else []
            shared = next((i for i, (a, b) in enumerate(zip(images, before)) if a != b), min(len(images), len(before)))
            parts = []
            for i, (label, path) in enumerate(images):
                parts += [{"type": "text", "text": label}, self._image(path)]
                if i + 1 == shared:
                    parts[-1]["cache_control"] = {"type": "ephemeral"}
            parts.append({"type": "text", "text": turns[-1]["content"]})
            turns = turns[:-1] + [{**turns[-1], "content": parts}]
        request = {"model": self.model, "max_tokens": self.max_tokens, "messages": turns,
                   "thinking": {"type": "adaptive", "display": "summarized"},
                   "output_config": {"effort": self.effort}}
        if system:
            request["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        if self.json_mode == "schema":
            request["output_config"]["format"] = {"type": "json_schema", "schema": wire_schema(schema)[0]}
        if self.fallbacks:
            request.update(betas=[FALLBACK_BETA], fallbacks="default")
        return request

    def _send(self, request: dict, timeout_s: float):
        client = self.client.with_options(timeout=max(timeout_s, 1.0))
        api = client.beta.messages if "betas" in request else client.messages
        with api.stream(**request) as stream:
            return stream.get_final_message()

    def _degrade(self, error) -> bool:
        """A 400 that names an optional feature: drop that feature for the rest of the run and say so."""
        text = str(getattr(error, "message", error)).lower()
        if self.fallbacks and "fallback" in text:
            self.fallbacks = False
            self.notes.append(f"refusal fallback turned off, the API refused it: {text[:200]}")
            return True
        if self.json_mode == "schema" and any(w in text for w in ("schema", "output_config", "grammar", "compil")):
            self.json_mode = "none"
            self.notes.append(f"JSON output format turned off, the API refused the schema: {text[:200]}")
            return True
        return False

    def complete(self, messages, schema, building_id, timeout_s, images=()):
        sdk, t0, message = self._sdk, time.monotonic(), None
        try:
            for _ in range(3):      # at most two optional features to drop
                try:
                    request = self.build_request(messages, schema, images, building_id)
                    message = self._send(request, timeout_s - (time.monotonic() - t0))
                    break
                except sdk.BadRequestError as e:
                    if not self._degrade(e):
                        raise
        except OSError as e:
            raise LLMError(f"cannot read image: {e}") from e
        except (sdk.AuthenticationError, sdk.PermissionDeniedError) as e:
            raise LLMError(f"Claude API credentials refused ({e.status_code}): {e.message}; "
                           "run `ant auth login` or set ANTHROPIC_API_KEY") from e
        except sdk.RateLimitError as e:
            raise LLMError(f"Claude API rate limit, still hit after {self.client.max_retries} retries: {e.message}") from e
        except sdk.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from e
        except sdk.AnthropicError as e:         # connection, timeout, no credentials found
            raise LLMError(f"{type(e).__name__}: {e}") from e
        if message is None:
            raise LLMError("the Claude API refused the request in every form tried: " + "; ".join(self.notes))
        if self.vision and building_id is not None:
            self._shown[building_id] = list(images)

        usage = {k: int(getattr(message.usage, k, 0) or 0) for k in self.usage if k != "requests"}
        self.usage["requests"] += 1
        for k, v in usage.items():
            self.usage[k] += v
        thinking = "\n".join(b.thinking for b in message.content if b.type == "thinking" and b.thinking)
        self.last_call = {"model": message.model, "stop_reason": message.stop_reason, "effort": self.effort,
                          "json_mode": self.json_mode, "seconds": round(time.monotonic() - t0, 1), **usage,
                          "thinking_summary": thinking or None}
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            raise LLMError(f"the model declined the request (category {getattr(details, 'category', None)})")
        text = "".join(b.text for b in message.content if b.type == "text")
        if not text.strip():
            hint = f"; raise --max-tokens (now {self.max_tokens})" if message.stop_reason == "max_tokens" else ""
            raise LLMError(f"empty answer, stop reason {message.stop_reason}{hint}")
        text = extract_json(text)
        if self.json_mode == "schema":
            denulled = wire_schema(schema)[1]
            try:
                answer = json.loads(text)
            except json.JSONDecodeError:
                return text         # cut off by max_tokens: the harness reports it as invalid output
            if isinstance(answer, dict):
                for key in denulled:
                    if answer.get(key) == "":
                        answer[key] = None
                return json.dumps(answer, ensure_ascii=False)
        return text


class HandoffLLM:
    """No API: each request is written to a folder and the answer is awaited there.

    Whoever plays the model (an agent session on the account, a person) reads `request_NNN.json` (its
    `user` text and `images`) under the rules in `system.md` and writes `answer_NNN.json` through
    `python -m exception_agent.handoff`. A way to try a model the machine has no API access to.
    """

    def __init__(self, folder: Path, poll_s: float = 1.0):
        self.folder, self.poll_s, self.n = Path(folder), poll_s, 0
        self.folder.mkdir(parents=True, exist_ok=True)
        self.usage = {"requests": 0}
        self.last_call: dict | None = None

    def complete(self, messages, schema, building_id, timeout_s, images=()):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        (self.folder / "system.md").write_text(system)
        self.n += 1
        answer = self.folder / f"answer_{self.n:03d}.json"
        request = {"n": self.n, "building_id": building_id, "system_file": str(self.folder / "system.md"),
                   "user": messages[-1]["content"],
                   "images": [[label, str(Path(path).resolve())] for label, path in images],
                   "answer_file": str(answer)}
        part = self.folder / f"request_{self.n:03d}.part"
        part.write_text(json.dumps(request, indent=1, ensure_ascii=False))
        part.replace(self.folder / f"request_{self.n:03d}.json")
        t0 = time.monotonic()
        while not answer.exists():
            if time.monotonic() - t0 > timeout_s:
                raise LLMError(f"no answer to request {self.n} in {self.folder} within {timeout_s:.0f} s")
            time.sleep(self.poll_s)
        self.usage["requests"] += 1
        self.last_call = {"model": "handoff", "seconds": round(time.monotonic() - t0, 1)}
        return extract_json(answer.read_text())

    def close(self) -> None:
        (self.folder / "finished").write_text("the run is over\n")


class ClaudeCodeLLM:
    """Claude through the `claude` command line in print mode, on the account signed in there (no API key).

    One fresh process per step: the harness's system prompt replaces Claude Code's, no tools, the pictures go
    in as image blocks, the answer schema as --json-schema. Stateless like the API client.
    """

    def __init__(self, model: str = ANTHROPIC_MODEL, json_mode: str = "schema", effort: str = "high",
                 vision: bool = True, binary: str = "claude"):
        if shutil.which(binary) is None:
            raise ImportError(f"the claude-code backend needs the `{binary}` command (Claude Code) on PATH")
        self.model, self.effort, self.vision, self.binary = model, effort, vision, binary
        self.json_mode = "schema" if json_mode == "schema" else "none"
        self.notes: list[str] = []
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0,
                      "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "cost_usd": 0.0}
        self.last_call: dict | None = None
        self._cwd = tempfile.mkdtemp(prefix="exception_agent_cc_")    # empty: no project settings or CLAUDE.md

    def _run(self, system: str, content: list, schema: dict | None, timeout_s: float) -> dict:
        system_file = Path(self._cwd) / "system.md"
        system_file.write_text(system)
        cmd = [self.binary, "-p", "--model", self.model, "--effort", self.effort,
               "--system-prompt-file", str(system_file), "--tools", "",
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config"]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        line = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
        try:
            done = subprocess.run(cmd, input=line, capture_output=True, text=True, cwd=self._cwd, env=env,
                                  timeout=max(timeout_s, 1.0))
        except subprocess.TimeoutExpired as e:
            raise LLMError(f"claude did not answer within {timeout_s:.0f} s") from e
        events = []
        for row in done.stdout.splitlines():
            try:
                events.append(json.loads(row))
            except json.JSONDecodeError:
                continue
        result = next((e for e in reversed(events) if isinstance(e, dict) and "result" in e and "is_error" in e), None)
        if result is None:
            raise LLMError(f"claude gave no result (exit {done.returncode}): {(done.stderr or done.stdout)[-300:]}")
        result["_thinking"] = "\n".join(
            block.get("thinking", "") for e in events if e.get("type") == "assistant"
            for block in (e.get("message", {}).get("content") or []) if block.get("type") == "thinking").strip()
        return result

    def check(self) -> None:
        result = self._run("Answer with the single word: ok", [{"type": "text", "text": "ready?"}], None, 120.0)
        if result.get("is_error"):
            raise LLMError(f"claude cannot answer on this machine: {str(result.get('result'))[:300]}")

    def complete(self, messages, schema, building_id, timeout_s, images=()):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        content = []
        try:
            for label, path in (images if self.vision else ()):
                content += [{"type": "text", "text": label}, AnthropicLLM._image(path)]
        except OSError as e:
            raise LLMError(f"cannot read image: {e}") from e
        content.append({"type": "text", "text": messages[-1]["content"]})
        t0 = time.monotonic()
        wire, denulled = wire_schema(schema)
        result = self._run(system, content, wire if self.json_mode == "schema" else None, timeout_s)
        if result.get("is_error") and self.json_mode == "schema" and "schema" in str(result.get("result")).lower():
            self.json_mode = "none"
            self.notes.append(f"--json-schema turned off, claude refused it: {str(result.get('result'))[:200]}")
            result = self._run(system, content, None, timeout_s - (time.monotonic() - t0))
        usage = result.get("usage") or {}
        self.usage["requests"] += 1
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            self.usage[k] += int(usage.get(k) or 0)
        self.usage["cost_usd"] = round(self.usage["cost_usd"] + float(result.get("total_cost_usd") or 0), 4)
        self.last_call = {"model": next(iter(result.get("modelUsage") or {}), self.model),
                          "stop_reason": result.get("stop_reason"), "effort": self.effort, "json_mode": self.json_mode,
                          "seconds": round(time.monotonic() - t0, 1), "turns": result.get("num_turns"),
                          **{k: int(usage.get(k) or 0) for k in self.usage if k.endswith("_tokens")},
                          "thinking_tokens": int((usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0),
                          "cost_usd": result.get("total_cost_usd"), "thinking_summary": result["_thinking"] or None}
        if result.get("is_error"):
            raise LLMError(f"claude failed: {str(result.get('result'))[:300]}")
        answer = result.get("structured_output")
        if answer is None:
            text = extract_json(str(result.get("result") or ""))
            if not text.strip():
                raise LLMError(f"empty answer from claude, stop reason {result.get('stop_reason')}")
            try:
                answer = json.loads(text)
            except json.JSONDecodeError:
                return text
        if isinstance(answer, dict) and self.json_mode == "schema":
            for key in denulled:
                if answer.get(key) == "":
                    answer[key] = None
        return json.dumps(answer, ensure_ascii=False)
