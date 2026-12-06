"""Tiny local adapter so the unchanged eval command (an OpenAI-style chat-completions client) can score Claude Fable.

POST /v1/chat/completions  ->  anthropic.Anthropic().messages.create(...)  ->  OpenAI-shaped reply.

Deviations from the open-model rows, on purpose and logged:
- Sampling fields (temperature, top_p, top_k, min_p, repetition_penalty, seed) are dropped: Fable rejects them (400).
- max_tokens is raised to ADAPTER_MAX_TOKENS (default 8000): Fable always thinks, and the thinking counts against
  max_tokens, so the eval's 1024-per-turn cap would cut answers off. Effort is ADAPTER_EFFORT (default "medium").
- No server-side refusal fallback to another model: a refusal is scored as whatever text came back (usually a fail),
  so every scored answer really is Fable's.
Thinking blocks are replayed unchanged on later turns (cached by tool-call id), as the API requires.
Usage of every call is appended to ADAPTER_USAGE_LOG (jsonl) for the cost check. Run: python anthropic_openai_adapter.py
"""

import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic

MODEL = os.environ.get("ADAPTER_MODEL", "claude-fable-5-2")
MAX_TOKENS = int(os.environ.get("ADAPTER_MAX_TOKENS", "8000"))
EFFORT = os.environ.get("ADAPTER_EFFORT", "medium")
USAGE_LOG = os.environ.get("ADAPTER_USAGE_LOG", "/tmp/out/anthropic_usage.jsonl")
PORT = int(os.environ.get("ADAPTER_PORT", "8787"))

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=6, timeout=600)
_blocks_by_call: dict[str, list[dict]] = {}  # first tool_call id of an assistant turn -> its full content blocks
_lock = threading.Lock()


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if isinstance(p, dict))


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    system, out = [], []
    for m in messages:
        role = m["role"]
        if role in ("system", "developer"):
            system.append(_text(m["content"]))
        elif role == "user":
            out.append({"role": "user", "content": _text(m["content"])})
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            cached = _blocks_by_call.get(calls[0]["id"]) if calls else None
            if cached is not None:
                out.append({"role": "assistant", "content": cached})
                continue
            blocks = []
            if _text(m.get("content")):
                blocks.append({"type": "text", "text": _text(m["content"])})
            for c in calls:
                blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                               "input": json.loads(c["function"].get("arguments") or "{}")})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": _text(m["content"])}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)  # all results of one turn go back in a single user message
            else:
                out.append({"role": "user", "content": [block]})
    return "\n\n".join(system), out


def to_tools(tools):
    return [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
             "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
            for t in tools or []]


def complete(body: dict) -> dict:
    system, messages = to_anthropic(body["messages"])
    kwargs = dict(model=MODEL, max_tokens=MAX_TOKENS, messages=messages, output_config={"effort": EFFORT},
                  cache_control={"type": "ephemeral"})
    if system:
        kwargs["system"] = system
    if body.get("tools"):
        kwargs["tools"] = to_tools(body["tools"])
    resp = client.messages.create(**kwargs)
    blocks = [b.model_dump(exclude_none=True) for b in resp.content]
    text = "".join(b.get("text", "") for b in blocks if b["type"] == "text")
    calls = [{"id": b["id"], "type": "function",
              "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
             for b in blocks if b["type"] == "tool_use"]
    if calls:
        with _lock:
            _blocks_by_call[calls[0]["id"]] = blocks
    u = resp.usage
    prompt = u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
    with _lock, open(USAGE_LOG, "a") as f:
        f.write(json.dumps({"stop": resp.stop_reason, "input": u.input_tokens,
                            "cache_read": u.cache_read_input_tokens or 0,
                            "cache_write": u.cache_creation_input_tokens or 0, "output": u.output_tokens}) + "\n")
    finish = {"tool_use": "tool_calls", "max_tokens": "length"}.get(resp.stop_reason, "stop")
    msg = {"role": "assistant", "content": text or None}
    if calls:
        msg["tool_calls"] = calls
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
            "model": MODEL, "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": u.output_tokens,
                      "total_tokens": prompt + u.output_tokens}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, obj: dict):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        try:
            self._send(200, complete(body))
        except anthropic.APIStatusError as e:
            self._send(e.status_code, {"error": {"message": str(e.message)[:500], "type": "upstream"}})
        except Exception as e:  # noqa: BLE001 - report adapter bugs to the eval as a 500
            self._send(500, {"error": {"message": repr(e)[:500], "type": "adapter"}})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
