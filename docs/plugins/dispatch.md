# The dispatch plugin (Discord)

The `dispatch` plugin lets you drive a LocalHarness session from Discord: `localharness start --channel discord` turns messages from allowlisted users into turns and posts the replies, permission questions and pictures back to the conversation. It ships with LocalHarness, is off until you turn it on and needs the `dispatch` install extra; Discord is its only chat platform today.

## Turn it on and off

```bash
uv tool install 'localharness[dispatch]'    # discord.py
localharness plugins enable dispatch --set discord.token=… --set discord.allow=<your user id>
localharness start --channel discord
localharness plugins disable dispatch
```

On a terminal, `plugins enable dispatch` with no `--set`, or `/plugins enable dispatch` in a running session while it is not set up, asks for the bot token (nothing shows as you type, and a stored token is never shown) and your Discord user id(s); Enter on a question writes nothing. It then checks the settings, without logging in to Discord, and ends with the next step: `localharness start --channel discord`. When the check does not pass it also prints a prompt to paste into your coding agent, and that prompt never holds the token. Without the `dispatch` extra it names the install command and asks nothing. In the Discord Developer Portal, turn on your bot's Message Content intent and invite it to your server; your user id comes from Discord's Developer Mode (right-click your name, Copy User ID). `start --channel discord` refuses when the plugin is off, the extra is missing, the token is empty or the allow list is empty, and it never falls back to the terminal.

To keep the session running without a terminal:

```bash
localharness start --channel discord --autostart on
localharness start --channel discord --autostart status
localharness start --channel discord --autostart off
```

`localharness start --channel discord --autostart on`, run at a terminal, writes a systemd user unit that starts the session at login, and at boot once `loginctl enable-linger` is on, and starts it again 30 seconds after it ends, `/quit` included; a fault only you can fix stops it, and `status` says which kind and names the command that shows its log. It needs the owner set (one allowed account, or `discord.owner`) and a machine-level agent (`--agent <id>`; without it, the one the unit already runs, else the one `start` opens), and lists everything missing at once. The session works in its own folder, `~/.local/state/localharness/background/discord/`, which the harness makes and trusts while it is empty and `off` keeps; it loads no agent, skill, instruction file or MCP server from that folder. Turn on the model unit too, `localharness model --autostart on`, so a model server is up when the session starts; `status` shows both.

## A schedule

A machine-level agent can be prompted on a schedule while the background session runs. The schedule goes in the agent's file in `~/.localharness/agents/`; a project's agent file cannot set one.

```yaml
# ~/.localharness/agents/orchestrator.yaml
name: orchestrator
role: Keeps the folder tidy
schedule:
  cron: "0 9 * * *"
  timezone: Europe/Berlin
  task: Say what day it is and list the files in the folder.
```

```bash
localharness start --channel discord --autostart on       # shows the schedule and asks before it runs with nobody watching
localharness start --channel discord --autostart status   # shows the schedule, whether it is approved, its next and last run
```

`on` prints the cron, the zone, the whole task and what the session's mode means for it, and asks once; the answer defaults to no, and no still turns the session on, without the schedule. It asks again only when the cron, the zone or the task has changed. A schedule that is first seen is armed and runs from its next time, not at once. A changed one runs nothing until you approve it again. A time missed while the session was down or the machine asleep runs once, late, with a line sent first saying when it was due. The run's output, and a call it holds, go to the owner's direct messages, under the session's mode: see [SECURITY.md](../../SECURITY.md) for what that means in `auto`.

## What it adds

- The `discord` channel for `localharness start --channel`. No tool and no command.
- The bot reacts with the ack emoji when it takes a message, replies in 2000-character pieces, and asks permission questions as a message you answer with a reaction; only users on the allow list can answer. ✅ allows once and ❌ refuses; ♾️ ("always") takes a second tap, as on the phone: the bot posts a confirm message, and only ✅ on that message records the grant. The bot ignores its own reactions, so it never answers its own question. A plain `mode <name>` message switches the permission mode.
- What the bot sends pings nobody but the person it replies to (no `@everyone`, role or user mention from the model's text), and a masked link (`[text](url)`) is sent as its text followed by the plain address, so you see where it goes. Links in replies show no preview; click to open.
- An allowlisted account can do what you can do at the terminal, including `mode unattended` and "always", except launch a model: a `/model` pick that starts a model server or restarts the managed one gets one line instead, whatever the setting, because Discord cannot put the launch question; a switch to a model already served works. The machine-level setting `channels.remote_unattended: false` keeps `mode unattended` and "always" to the terminal and Zed: `mode unattended` then gets one line naming the setting, and questions offer no ♾️. The default, `true`, locks neither. A session no person at a terminal started (a `--no-input`, piped or agent-started `localharness start --channel discord`) is locked whatever the setting says: `mode` can only make it stricter, and no question offers ♾️.
- A line sent once its turn is over (a `/task` completion, a late notice) goes to the owner's direct messages, not to the last conversation; with no owner it is dropped. At most four messages a turn go to the owner (a file counts as one), then one line says where it was cut. The bot must share a server with the owner, who must allow direct messages from its members; when Discord refuses, the session's log says so once. A parked call's notice with no conversation to post in goes there too, and a ✅ on it runs the call and answers there; a permission question is never sent there first, and with no conversation it is answered no.
- A held call is shown as a short card: what the agent says it is for, why it was held, and the call with the size of an edit or a write. React 🔎 on the question or the notice, or type `/pending N`, and the whole call comes back in one message, or as one text file when it is too long; it never answers the call. In a session no person at a terminal started, a call is parked however long it is. One held after the turn has already sent you its four messages, or when the owner cannot be written to, is skipped and you get one line saying so.
- Pictures a tool makes (the `image` plugin) are posted as files.
- Pictures you attach (PNG, JPEG, GIF, WebP; up to 4 per message, 20 MiB each) go to the model with your message; a picture alone is a message too. One that cannot be read (too big, past the fourth, a download failure, or not really an image) is named in the message text as `[attachment <name> not read: <reason>]`, never dropped silently. Pictures are downloaded only from people on the allow list. Seeing them needs a vision model; large ones are fitted to `context.max_image_tokens` like any other image.
- A `doctor` check: whether Discord is configured and how many users are allowed, and a warning when several accounts are allowed and none is the owner. It never prints the token and never logs in.

## Settings

| Setting | Meaning |
|---|---|
| `dispatch.discord.token` | **Machine-level only.** The bot token. Never printed (shown as `**********`). |
| `dispatch.discord.allow` | **Machine-level only.** The Discord user ids that may talk to the bot and answer its questions. Required. |
| `dispatch.discord.channels` | **Machine-level only.** Channel ids to listen in; empty means any channel the bot can see. |
| `dispatch.discord.owner` | **Machine-level only.** The one account the bot may message first. Must be one of `allow`; unset, it is the single entry of `allow`, and nobody when several are allowed. |
| `dispatch.discord.ack` | The reaction added to a message the agent takes; default ✅, `""` for none. A project may set it. |

A repository you clone cannot point the bot somewhere else or widen who may drive it: a project's value for the four machine-level settings is dropped with a warning.

The token comes only from `dispatch.discord.token`. The deprecated environment variables of 0.16.x are no longer read (deleted in 0.17.1); set each value with `localharness components set dispatch.discord.<key> …`. Claude Code's Discord token file is not read either: with no token, `start --channel discord` refuses with one line naming `localharness plugins enable dispatch`, which says so.

## Not there yet

- **Not yet run against a live Discord server.** The plugin is tested offline against a stand-in for the Discord library: logging in, the reactions and a real file upload are unverified.
- The background session has not been run across a reboot: its unit is tested against a stand-in for the service manager.
- Scheduled runs are tested against the stand-in only: a run at its due time, a suspend across a due time and a restart after a missed time have not been run against a live server.
- Attached pictures are tested against the stand-in only: a real Discord upload reaching the model has not been run. Other files (PDFs, text) are still not passed to the model; the turn sees their name nowhere, only the message text.
- The token is stored as it is in your global `overrides.yaml` (owner-only, mode 600, when LocalHarness writes it); every command shows it as `**********`.
- There is one settings section, `dispatch.discord.*`. A second chat platform added today would share Discord's token, allow list and channels.
- `localharness start --help` still lists `discord` while the plugin is off.

## More

- [The dispatch plugin's source](../../src/localharness/dispatch/): the channel, the adapter protocol, how a second platform is added
- [SECURITY.md, machine-level-only settings](../../SECURITY.md#machine-level-only-settings)
- [README, the bundled plugins](../../README.md#plugins)
- [localharness.dev/plugins/dispatch](https://localharness.dev/plugins/dispatch/)
- [Write your own plugin](../../examples/plugin-template/README.md)
