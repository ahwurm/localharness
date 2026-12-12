# Run one task with LocalHarness

`localharness run` does one task and exits. Nobody is there to ask, so a call that needs approval is refused, unless `--disposable-machine` answers it. The reply goes to standard output only when the turn ended with one, and the exit status says how the turn ended. The contract, the status list included, is written in `localharness run --help`; this page does not copy it.

It is meant for a program that starts the agent: a benchmark adapter, a CI step, a script.

## The config files

Write these two files in a directory used for nothing else, and name the directory with `LOCALHARNESS_DIR`. The first is `config.yaml`:

```yaml
version: "1"
provider:
  provider_type: unknown
  base_url: http://localhost:8000/v1
  default_model: MODEL_NAME
  api_key: sk-local
  reconnect_wait_seconds: 30
channels:
  unattended_max_actions: 1000
memory:
  enabled: false
```

The second is `agents/orchestrator.yaml`, the agent a run starts when it is the only one:

```yaml
name: orchestrator
role: General-purpose assistant
model: inherit
permissions:
  budget:
    max_duration_minutes: 25
```

- `provider`: the model server. `provider_type: unknown` is for a proxy that forwards only chat; name the real server type when you know it.
- `provider.reconnect_wait_seconds: 30`: without it, a server that goes away in the middle of the turn is waited for, up to 1800 seconds by default, and the run then ends at the time bound as a limit (status 3), not as an unavailable server (status 69).
- `channels.unattended_max_actions`: a run stops after this many tool calls per agent. The default is 100.
- `permissions.budget.max_duration_minutes`, in the agent file: set it below the task's own timeout, so the run ends itself and says so. This one is 25 minutes, for a task allowed 30. A `run` counts every second against it, review included (at the terminal, time spent on review is not counted). When it is reached, a tool call still running is cancelled, the agent gets up to a minute and three tool calls to write what it has, and a closing summary of up to 45 seconds follows: leave about two minutes between this limit and the task's own.
- `memory.enabled: false`: a fresh container has nothing to remember, and the default install has no embedding model.

## Read the exit status

```bash
LOCALHARNESS_DIR=/tmp/run-config localharness run -- "$TASK" >/tmp/reply.txt 2>/tmp/run.log
status=$?
echo "exit status $status"
```

Both streams go to files, so nothing a tool printed is read as the reply or as the status. The `--` keeps a task that starts with a dash from being read as an option.

## What the flags declare

`--disposable-machine` says the machine is a container or a VM you can throw away; in one, add it before the `--`. For that one run nothing about the machine is asked, and the shipped deny list and the saved-page rule are off. Deny patterns you added beyond the shipped list, your recorded refusals, a `read-only` mode and the rules on the harness's own files and command still apply. The rules on the harness's own files cover the file tools and the shell commands the gate reads as writes: a redirect, `cp`, `mv`, `rm`, `tee`, `sed -i` and the like. A command it does not read that way (`truncate`, `shred`, `chmod`, `find -delete`, `git checkout`, an interpreter or a script) reaches those files under the flag, and your recorded refusals are among what it can remove, since they live in one of them. It does not trust the project.

It protects nothing beyond the machine. Not protected: the network the machine sits on, a real key in its config or environment, a Docker socket or host directory mounted into it, and the other routes of the model server it talks to. A page the agent reads can steer what it runs, with nothing between the page's text and the interpreter.

`--trust-project` is a separate choice: it starts whatever MCP servers the task's repository names.

[SECURITY.md](../SECURITY.md#human-approval-gate) states the rules in brief.
