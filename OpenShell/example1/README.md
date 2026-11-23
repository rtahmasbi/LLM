# OpenShell multi-turn agent

A small multi-turn agent (`agent.py`) that runs inside an [NVIDIA OpenShell](https://docs.nvidia.com/openshell/) sandbox. It calls a model on DeepInfra, can run shell commands through a `run_shell` tool, and saves **all LLM state** to a JSON file after every step.

## Files

| File | Purpose |
|------|---------|
| `agent.py` | The agent (Python stdlib only, no pip installs) |
| `Dockerfile` | Image with Python 3 and `agent.py` baked in |
| `README.md` | This file |

## Configuration

| Setting | How | Default |
|---------|-----|---------|
| Model | `--model` flag or `MODEL` env var | `deepseek-ai/DeepSeek-V4-Flash` |
| API key | `DEEPINFRA_API_KEY` env var (required, never written to disk) | n/a |
| State file | `--state PATH` | `agent_state.json` |
| Max LLM calls per user turn | `--max-steps N` | `10` |

API endpoint: `https://api.deepinfra.com/v1/openai/chat/completions` (OpenAI-compatible, with tool calling).

## State file

`agent_state.json` is rewritten atomically after every message and tool result:

- `model`, `created`
- `messages`: the full conversation (system, user, assistant with `tool_calls`, tool results)
- `steps`: per-LLM-call `usage`, `finish_reason`, and the `raw_response`

If the file exists, the agent resumes from it, which is what makes follow-up turns multi-turn across separate runs.

## Run it in OpenShell

The sandbox denies all egress by default and the base Ubuntu image has no Python, so build an image first.

### 1. Dockerfile

```dockerfile
FROM nvcr.io/nvidia/base/ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*
COPY agent.py /sandbox/agent.py
RUN chmod 755 /sandbox && chmod 644 /sandbox/agent.py
```

### 2. Build and create the sandbox

Build with the same engine your gateway uses (Docker shown; use `podman` for a Podman gateway). For a remote gateway, push the image to a registry it can pull from and use that reference.

```bash
docker build -t agent-img:latest .
openshell sandbox create --name agent-box --detach --from agent-img:latest
```

To replace an existing sandbox, delete it first (`openshell sandbox delete agent-box`).

### 3. Allow DeepInfra egress

```bash
openshell policy update agent-box \
  --rule-name deepinfra \
  --binary /usr/bin/python3.12 \
  --add-endpoint api.deepinfra.com:443 \
  --wait
```

`--binary` must be the real executable path. Verify with:

```bash
openshell sandbox exec -n agent-box -- readlink -f /usr/bin/python3
```

### 4. Run the agent

```bash
export DEEPINFRA_API_KEY=...

openshell sandbox exec -n agent-box -- \
  env DEEPINFRA_API_KEY="$DEEPINFRA_API_KEY" \
  python3 /sandbox/agent.py --state /tmp/agent_state.json \
  "list the files here and summarize them"
```

Second turn (resumes from the state file, so keep the sandbox alive and don't use `--no-keep`):

```bash
openshell sandbox exec -n agent-box -- \
  env DEEPINFRA_API_KEY="$DEEPINFRA_API_KEY" \
  python3 /sandbox/agent.py --state /tmp/agent_state.json \
  "now count the lines in each file"
```

Interactive mode: add `-i` (the exec may need a TTY, so use `openshell sandbox connect agent-box` and run it there if so).

### 5. Get the state out

```bash
openshell sandbox exec -n agent-box -- cat /tmp/agent_state.json > agent_state.json
```

(`openshell sandbox download` may also work; check `--help`.)

## Inspect and debug

```bash
openshell policy get agent-box --base      # policy you set
openshell policy get agent-box --full      # effective policy
openshell policy list agent-box            # revisions, and whether loaded
openshell logs agent-box --since 5m --source sandbox   # denied connections, binary paths


openshell sandbox get agent-box          # details for one sandbox
openshell sandbox connect agent-box      # attach to its shell
openshell sandbox delete agent-box       # remove it (also unverified)

```

## Notes

- The API key is passed on the command line for simplicity. Prefer OpenShell's provider/credential mechanism for anything beyond testing.
- The agent's `run_shell` tool executes inside the sandbox, so it is bound by the sandbox's filesystem and network policy.
- Not yet tested end to end against the DeepInfra API; first-run issues are most likely the egress rule or model name.

## Changelog

- Initial version: agent, Dockerfile, run steps.


# if you want to auto delete your sandbox after run (ephemeral)
```sh
openshell sandbox create --no-keep --from agent-img:latest -- \
  sh -c 'python3 /sandbox/agent.py --state /tmp/agent_state.json "list the files here and summarize them"; cat /tmp/agent_state.json'
```

