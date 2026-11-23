#!/usr/bin/env python3
"""Simple multi-turn agent for running inside a sandbox shell.

- Model via --model / MODEL env (default: deepseek-ai/DeepSeek-V4-Flash)
- Reads DEEPINFRA_API_KEY from the environment (never written to disk)
- Persists all LLM state (messages, tool calls, usage, raw responses) to a JSON file
  after every step, and resumes from it if it already exists.
- Stdlib only, so it runs in a bare sandbox.

Usage:
  export DEEPINFRA_API_KEY=...
  python agent.py "list the files here and summarize what this project is"
  python agent.py --interactive
  python agent.py --state state.json "now count the lines of python code"   # resumes
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

API_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4-Flash"

SYSTEM_PROMPT = (
    "You are a concise agent working in a sandboxed shell. Use the run_shell tool "
    "to inspect and act. Call tools as needed, then give a short final answer."
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a shell command and return stdout, stderr and exit code.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}]


def chat(model, messages, api_key, timeout=120):
    body = json.dumps({"model": model, "messages": messages, "tools": TOOLS,
                       "tool_choice": "auto"}).encode()
    req = urllib.request.Request(API_URL, data=body, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"API error {e.code}: {e.read().decode()[:500]}")


def run_shell(command, timeout=60, max_chars=8000):
    try:
        p = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout)
        out = {"stdout": p.stdout[-max_chars:], "stderr": p.stderr[-max_chars:],
               "exit_code": p.returncode}
    except subprocess.TimeoutExpired:
        out = {"error": f"timeout after {timeout}s"}
    return json.dumps(out)


def save(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load(path, model):
    if os.path.exists(path):
        with open(path) as f:
            state = json.load(f)
        state["model"] = model
        return state
    return {"model": model, "created": time.time(), "messages": [
        {"role": "system", "content": SYSTEM_PROMPT}], "steps": []}


def run_turn(state, user_text, api_key, state_path, max_steps):
    state["messages"].append({"role": "user", "content": user_text})
    save(state_path, state)
    for _ in range(max_steps):
        resp = chat(state["model"], state["messages"], api_key)
        msg = resp["choices"][0]["message"]
        entry = {"role": "assistant", "content": msg.get("content")}
        if msg.get("tool_calls"):
            entry["tool_calls"] = msg["tool_calls"]
        state["messages"].append(entry)
        state["steps"].append({"ts": time.time(), "usage": resp.get("usage"),
                               "finish_reason": resp["choices"][0].get("finish_reason"),
                               "raw_response": resp})
        save(state_path, state)

        if not msg.get("tool_calls"):
            return msg.get("content") or ""

        for tc in msg["tool_calls"]:
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
                print(f"$ {args.get('command')}", file=sys.stderr)
                result = run_shell(args["command"])
            except Exception as e:  # bad args etc.
                result = json.dumps({"error": str(e)})
            state["messages"].append({"role": "tool", "tool_call_id": tc["id"],
                                      "content": result})
            save(state_path, state)
    return "[stopped: max steps reached]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", help="first user message")
    ap.add_argument("--model", default=os.environ.get("MODEL", DEFAULT_MODEL))
    ap.add_argument("--state", default="agent_state.json")
    ap.add_argument("--max-steps", type=int, default=10, help="LLM calls per user turn")
    ap.add_argument("--interactive", "-i", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("DEEPINFRA_API_KEY")
    if not api_key:
        sys.exit("DEEPINFRA_API_KEY is not set in the environment")
    if not args.prompt and not args.interactive:
        ap.error("provide a prompt or use --interactive")

    state = load(args.state, args.model)

    if args.prompt:
        print(run_turn(state, args.prompt, api_key, args.state, args.max_steps))
    if args.interactive:
        while True:
            try:
                text = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text in ("", "exit", "quit"):
                break
            print(run_turn(state, text, api_key, args.state, args.max_steps))


if __name__ == "__main__":
    main()
