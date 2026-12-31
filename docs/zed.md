# Use LocalHarness in Zed

Zed talks to outside agents through one mechanism: the [Agent Client
Protocol](https://agentclientprotocol.com) (ACP), JSON-RPC over stdin and stdout. LocalHarness
ships that as a subcommand — `localharness acp` — so it appears in Zed's agent panel next to any
other agent, running entirely on your own model server. For a client or a bridge of your own, see
[Bridges and front ends](bridges.md).

## Install

```bash
uv tool install localharness
localharness init     # detects your model server and writes ~/.localharness/config.yaml
```

`localharness acp` needs a working `localharness start`. If `start` cannot reach your model
server, neither can Zed.

## Register it with Zed

Open Zed's `settings.json` (`cmd-shift-p` → *open settings*) and add:

```json
{
  "agent_servers": {
    "LocalHarness": {
      "type": "custom",
      "command": "localharness",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

Use the absolute path to the binary (`~/.local/bin/localharness`, or the output of
`which localharness`) if Zed's environment does not have it on `PATH`.

Then open the agent panel, click **New Thread**, and pick **LocalHarness**.

To point one Zed thread at a different config directory, add it to `args`:
`["acp", "--config-dir", "/path/to/config"]`.

## What to expect

**Open a project folder first.** LocalHarness derives a workspace boundary from where the
session stands — the nearest in-project `.localharness/`, else the git top level, else the
folder itself. If that resolves to your home directory or above there is no boundary at all, and
the first message you get back says so and asks you to open a project folder instead of a bare
directory. Nothing runs until you do.

**The first message takes as long as your model server does.** Zed gets a session id
immediately; the model server and the agent come up on your first prompt, which is where
progress can actually be shown. A warm server costs nothing; a cold one streams a
`Starting the session — 40s so far…` line every fifteen seconds until it is ready.

**Five modes, in Zed's mode picker.**

| Mode | What it does |
|---|---|
| **Auto** (default) | Asks once whether you trust a project you have never worked in here, then stays out of the way. After that no dialog appears at all: a call on the short blacklist is parked for you as a pending decision and the thread keeps working (see **Pending decisions** below). The blacklist is a forced or recursive delete, `chown`, `chgrp`, `truncate` or recursive `chmod` aimed outside the project, `git push --force`/`--delete`, `git reset --hard`, `git clean -f`, `sudo`/`su`, `curl … \| sh`, `dd`/`mkfs`/`shred`, a write to a secret store or a system directory, and a write to `.git/` or your config files under `.localharness/`. Nothing is remembered. |
| **Guarded** | The v0.14.0 default: asks once about each new thing — anything leaving the project folder, a protected path, a command this workspace has never allowed — and remembers the answer. Reads and web fetches never ask. |
| **Trusted** | Auto plus an ask for every command classed destructive, inside the project too, for a computed command name and, with no workspace boundary, for every write. |
| **Unattended** | Every question becomes a yes (bar the saved-page asks); deny patterns, a recorded "never", the harness's own CLI, a write into an agent's task or session folder and a write to `config.yaml` or `overrides.yaml` still refuse. |
| **Read only** | Writes, edits, code execution, delegation, any tool marked destructive and non-read-only shell commands are refused with an explanation the model can re-plan against. |

**What to expect in Auto.** Opening a folder LocalHarness has never worked in, the first dialog is
the trust question — **Trust this workspace?**, with two buttons: *Trust this workspace* and *Not
now*. Unlike every other dialog here the answer is permanent, which is why the buttons say so; it
goes in `~/.localharness/trusted_workspaces.yaml` and covers both halves of trust (the project's
config layer loads, and its tool calls run without asking). In a project that has no
`.localharness/` yet, *Trust this workspace* also creates one, so that project's sessions, memory
and state live with the project instead of in your global directory; *Not now* creates nothing. A project's own session files never count as having worked there, so a
project with no trust record is asked. This dialog does not list the MCP servers the project's agent
files start, so its yes starts none of them: they are listed and asked about at the next
`localharness start` in a terminal. Answer yes and ordinary work — reading, editing, running your build, an unfamiliar command,
a docker command, an MCP tool, a subagent — never raises another dialog. Answer no and the thread
runs in Guarded, which asks about each new thing and remembers it. After a yes you should see no
further dialogs at all: the blacklist entries in the table above are parked as pending decisions
instead, and the thread carries on without them. If a dialog does appear in Auto after the trust
question, treat it as a defect worth reporting.

A project whose own files set Trusted, or replace one of your agents that has Trusted or Unattended,
raises the same dialog the first time (a Trusted or Unattended in your own config alone does not):
a yes keeps that mode, a no runs Guarded and says so only in Zed's agent server log.

**Unattended** is the fifth entry in the picker: it turns every question into a yes (bar the
saved-page asks), leaving only your deny patterns and the refusals that hold in every mode — the pre-v0.14 behaviour. A scheduled job sets it as `permissions.mode:
unattended` in config; in Zed it is one click, for a session you are watching and have decided
about.

**The permission dialog (Guarded and Trusted).** In those two modes, when the gate decides a call
needs a human, Zed shows its own permission dialog with up to four buttons: *Allow once*, *Always allow in this workspace*, *No*,
*Never allow in this workspace*. Some calls — destructive shell commands, protected paths —
offer only the two "once" buttons, because they are designed to ask every single time and an
"always" there would be a lie. An "always" answer is written to `~/.localharness/grants.yaml`,
keyed by this workspace, and it holds in the terminal and Discord too — one gate, one memory.
Dismissing the dialog with Escape refuses that one call and remembers nothing. In Auto this dialog
is not used; the workspace trust question below is the one dialog Auto still raises.

**Pending decisions (Auto).** A blacklisted call in Auto never opens a dialog and never holds the
thread. The gate parks it, tells the model to continue without that step and to name the pending
number in its answer, and sends you one line of agent text saying what is waiting. You answer in
the prompt box like any other message: `/pending` lists the queue, `/approve N` runs one and
`/deny N` drops one, and with no number they take the oldest. An approval is good for that one
call with those exact arguments, once, and nothing is written to `grants.yaml`; approving
`rm -rf ~/notes` does not cover `rm -rf ~/photos`. Two honest limits. The queue lives in the
running session, so a restart drops whatever was pending. And the model has been working the whole
time, so by the time you approve it may already have routed around the step, which is why the
approval it receives says to run the call only if it is still useful.

The first time you open a project LocalHarness has not worked in, you get the workspace trust
dialog described above. It is one question covering both halves of trust: whether that workspace's
`.localharness/` config is loaded — it defines roles, models and tool permissions, so treat it like
code you are about to run — and whether its tool calls run without asking. Answered once,
permanently, in `~/.localharness/trusted_workspaces.yaml`; *Not now* is recorded too and runs the
thread in Guarded.

**Edits go through Zed.** Because Zed advertises filesystem access, `read` sees the buffer you
are actually looking at (unsaved edits included) and `write`/`edit` hand their changes to Zed
rather than writing to disk — so they land in the review pane where you can accept or reject
them. That review surface is also why an in-workspace edit does not ask for permission at all:
you are going to see it.

This routing is all-or-nothing, and it takes **both** ACP filesystem capabilities —
`fs/read_text_file` *and* `fs/write_text_file`. Every editor-backed write is a read first: ACP
has no append, so appending rewrites the whole file, and `edit` matches its `old_string` against
the buffer. A client offering only the write half would therefore append onto (or diff against)
the stale copy on disk and throw away your unsaved lines, so the harness wires neither hook for
it: `read`/`write`/`edit` touch the disk exactly as they do in a terminal, there is no review
surface, and an in-workspace edit asks once per workspace instead. Zed advertises both, so in
Zed you get the review pane; the fallback is for other ACP clients.

**Cancel works.** The stop button cancels the running turn, the same path `Ctrl-C` takes in the
terminal.

**`/task` works as a whole message.** A message that is only `/task <verb>` runs the verb as the
terminal does (see [the metaharness](metaharness.md)); while a turn runs, `/task` and `/task show`
answer at once and any other verb is not run: you get a row saying what is running and type it again
afterwards. Cancel ends the running turn at once and can leave its files half-edited, and while a
reply is being checked it delivers the reply unchecked.

## Not yet

Honest list of what this adapter does not do in its first version.

- **No session resume.** `session/load` is not advertised, because session ids are fresh on
  every start and there is nothing to resume. Reopening a thread starts a new session.
- **Thinking is shown as ordinary text.** The streaming callback carries no phase yet, so
  reasoning arrives as message chunks rather than Zed's collapsible thought blocks.
- **One thread per agent process.** ACP allows an editor to run several threads over one agent
  process ("Each connection can support several concurrent sessions"), and this adapter does not.
  The harness derives its boundary, config layer, memory and state directory from one folder the
  process changes into, and the loop, the permission gate and the running turn all belong to that
  one session — a second thread would be served by the first one's session under a different id,
  which is the kind of quiet wrong answer the whole boundary exists to prevent. So a second
  thread on the same agent server is refused with a message saying so, whether it opens the same
  folder or another one. If your editor gives a second thread its own process (Zed's docs do not
  say either way), you will not notice this at all; if it does not, run a second LocalHarness
  agent server entry in `settings.json` for the second thread.
- **Zed's terminal capability is unused.** `bash_exec` runs the command itself; it does not
  appear as a Zed terminal you can watch or kill.
- **Pasted images are read; @-mentions and other attachments are announced, not read.** A
  screenshot pasted or dropped into the panel reaches the model as a picture (the agent
  advertises `promptCapabilities.image`; it is sized against `context.max_image_tokens`, and one
  that cannot fit is refused in the panel with the number). Everything else — an `@file` mention,
  an attached resource, audio — arrives as one line saying `[attachment: <name> — not read by this
  agent]`, in the place you put it. So the agent knows something was attached and can ask you
  for it (paste the text, or give it the path and let `read` open it), instead of answering
  about a file it never saw.
- **MCP servers Zed passes with the thread are not connected.** Zed hands its own MCP server list
  to the agent when a thread opens; this version does not start them, and says so in the panel on
  your first message and in the server log. LocalHarness connects the MCP servers declared in its
  own config (`tools.mcp_servers`), which are shared by Zed, the terminal and Discord alike.
- **Not in the ACP registry yet**, so this is a manual `settings.json` entry rather than a
  one-click install. That is a later phase.
- **No per-turn token usage** is reported back to Zed.

## When something goes wrong

The protocol owns stdout, so everything LocalHarness would normally print goes to stderr. In
Zed, the agent panel's menu has **View Server Logs** — startup failures (no config, a config
this version rejects, a model server that is not answering) print their real explanation there.
The panel itself will tell you a session could not be started and point you at that log.
