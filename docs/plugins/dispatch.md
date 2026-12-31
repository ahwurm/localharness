# The dispatch plugin (Discord)

The `dispatch` plugin lets you drive a LocalHarness session from Discord: `localharness start --channel discord` turns messages from allowlisted users into turns and posts the replies, permission questions, pictures, and exported files back to the conversation. It ships with LocalHarness, is off until you turn it on and needs the `dispatch` install extra; Discord is its only chat platform today.

## Turn it on and off

```bash
uv tool install 'localharness[dispatch]'    # discord.py
localharness plugins enable dispatch --set discord.token=…
localharness plugins pair dispatch          # adds your Discord account
localharness start --channel discord
localharness plugins disable dispatch
```

Pairing is how your account gets on the allow list; or, if you know your user ID, add `--set discord.allow=<id>` to the `enable` line and skip it.

On a terminal, `plugins enable dispatch` with no `--set`, or `/plugins enable dispatch` in a running session while it is not set up, asks for the bot token (nothing shows as you type, and a stored token is never shown); Enter on the question writes nothing. It then checks the settings, without logging in to Discord, and ends with the next step: `localharness start --channel discord`. When the check does not pass it also prints a prompt to paste into your coding agent, and that prompt never holds the token. Without the `dispatch` extra it names the install command and asks nothing. In the Discord Developer Portal, turn on your bot's Message Content intent and invite it to your server. Then add your account with `localharness plugins pair dispatch`, run yourself at a terminal (see Pairing below). `start --channel discord` refuses when the plugin is off, the extra is missing, the token is empty or the allow list is empty, and it never falls back to the terminal.

To keep the session running without a terminal:

```bash
localharness start --channel discord --autostart on
localharness start --channel discord --autostart status
localharness start --channel discord --autostart off
```

`localharness start --channel discord --autostart on`, run at a terminal, writes a systemd user unit that starts the session at login, and at boot once `loginctl enable-linger` is on, and starts it again 30 seconds after it ends, `/quit` included; a fault only you can fix stops it, and `status` says which kind and names the command that shows its log. It needs the owner set (one allowed account, or `discord.owner`) and a machine-level agent (`--agent <id>`; without it, the one the unit already runs, else the one `start` opens), and lists everything missing at once. The session works in its own folder, `~/.local/state/localharness/background/discord/`, which the harness makes and trusts while it is empty and `off` keeps; it loads no agent, skill, instruction file or MCP server from that folder. Turn on the model unit too, `localharness model --autostart on`, so a model server is up when the session starts; `status` shows both.

## Pairing

`localharness plugins pair dispatch` adds your Discord account to `dispatch.discord.allow`, with no Developer Mode and no user ID to copy. Run it yourself at a terminal: it asks you to confirm, and it is refused when the harness's own agent runs it. It needs the token already set (`plugins enable dispatch`), works while the plugin is off, and writes only `dispatch.discord.allow`, in the machine's `overrides.yaml`. It never shows the token.

It logs in with the stored token and says `Logged in as <the bot>.`, then shows the account Discord lists as the bot's owner: its handle, its id and its name, with "If that is not you, answer n." and a line saying what allowing an account means (it can drive the agent as you can at this terminal, so treat it like a shell login). Answer `y` and that account is allowed; Enter and `n` are no. It does not ask about an owner who is already on the list.

When the bot has a team as its owner (it says so), Discord's lookup fails (it says so) or you answer no, it shows a one-time code of 8 characters and waits up to 5 minutes for a direct message to the bot that holds exactly that code, from your own account. Every other message is ignored: it gets no reply and is never shown. The account that sent the code is shown the same way, with "It sent the code.", and you answer `y` or `n`. Letters in the code can be upper or lower case.

The bot should share a server with your account for the code route. Keep your account and the bot in one server. A bot that is in no server gets an invite link printed once:

```
https://discord.com/oauth2/authorize?client_id=<application id>&scope=bot&permissions=101440
```

The application id is on the General Information page of the Developer Portal. The link carries the permissions the bot uses in a server: View Channel, Send Messages, Add Reactions, Attach Files and Read Message History. A direct message needs none of them.

Pairing only appends: it keeps every account already listed and never removes one (removal is `components set`, below). With two accounts and no `owner` set, it says that nothing is sent first until you set one. It is refused while a session runs, because two clients on one token would split the gateway: stop it, pair, then start it again. Exit codes: 0 allowed (or already allowed), 1 the window ended, you answered no or pressed Ctrl-C, 2 refused or the login failed.

To skip pairing, find your own user ID: turn on Developer Mode (Settings > Advanced), then right-click your own name > Copy User ID (a channel's ID is not your user ID), and use `--set discord.allow=<id>`.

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

`schedule` is also a list, with up to 6 entries:

```yaml
schedule:
  - cron: "0 7 * * *"
    timezone: Europe/Berlin
    task: Give the morning brief.
  - cron: "0 17 * * *"
    timezone: Europe/Berlin
    task: Wrap up the day's mail.
```

A list holds up to 6 entries. Each is approved by itself: on shows every entry, marks the ones already approved, and asks once for the rest. Change the time of one and only that one waits for approval; the others keep running. A time missed while the session was down runs once for each entry, the oldest first. A later entry at the same cron and zone as an earlier one is skipped, and the owner is told. To change a time, edit the file and run on again.

```bash
localharness start --channel discord --autostart on       # shows the schedule and asks before it runs with nobody watching
localharness start --channel discord --autostart status   # shows the schedule, whether it is approved, its next and last run
```

`on` prints the cron, the zone, the whole task (for an entry already approved among several, its first line) and what the session's mode means for it, and asks once; the answer defaults to no, and no still turns the session on, without the schedule. It asks again only when the cron, the zone or the task of an entry has changed. A schedule that is first seen is armed and runs from its next time, not at once. A changed one runs nothing until you approve it again. A time missed while the session was down or the machine asleep runs once, late, with a line sent first saying when it was due. The run's output, and a call it holds, go to the owner's direct messages, under the session's mode: see [SECURITY.md](../../SECURITY.md) for what that means in `auto`. Discord does not let a bot message an account that shares no server with it, and an account that does not allow direct messages from server members may not receive them.

An entry may carry `quiet`, so a check that usually finds nothing messages you only when it found something:

```yaml
schedule:
  - cron: "0 * * * *"
    task: Look at the new items in the tracker. Tell me only about one that needs me today.
    quiet: nothing
```

The word is one short word or phrase of at most 40 characters (quotes and closing marks not counted), on one line; choose one a real reply would not be (a reply of `ok` would match `quiet: ok`). `quiet: true` and `quiet: yes` are refused: the field is the word itself. On the Discord channel the model is given your task, a blank line and this sentence: "If there is nothing the owner needs to be told, reply with exactly: nothing and nothing else." A run whose whole reply is that word sends you nothing. The match ignores case, one pair of surrounding quotes or backticks, and closing `.`, `!` and `…`, so `Nothing.` and `"nothing"` match; `nothing to report` and a two-line reply do not, and are sent. A look-alike letter or a zero-width character in the reply is sent too. A reply is held back only when review raised nothing against it: an unproven, revised or asked-about reply, a failed run and a step of a task are sent even if they say the word.

The trade: you are not told every time, and you are not told when the model judges wrongly. `on` shows the word and what it means, and `quiet` is part of what you approve: adding, changing or removing it makes the entry wait for approval again. An older release refuses an agent file that holds `quiet`.

A steered run is the residual. In `auto` and `unattended`, a run that text it read has steered can make the calls the mode allows without a question, then answer with the quiet word; you see nothing unless you look at `status` or the log. What still reaches you in a quiet run: every permission question, every refusal, every error, a stuck or budget wrap-up, and any reply the review did not clear. The calls a mode allows are not announced.

`status` shows how an entry with `quiet` last ended, after `last fired`: `last run: stayed quiet` or `last run: was sent to you`. The second also covers an error and a failed run; when a run sends more than one reply, the last one decides the line, and there is no line until the run has ended. Each run that stayed quiet also writes one line to the session's log, with the cron and the due time and no reply text: `scheduled run stayed quiet: cron=0 * * * * due=2026-12-03 09:00`. Read it with `journalctl --user -u localharness-session-discord.service`.

When a quiet entry's run starts late, the line saying when it was due is the first line of the first reply that is sent, above a blank line, and a run that stays quiet sends none. A late run that ends in an error goes out without it.

If a scheduled run is due and no model server answers, the session sends you one line in your direct messages, once for each outage: "The model server is not answering, so your scheduled run is waiting. It starts when the server is back." The run goes out when the server answers. `localharness model --autostart on` starts one at login. After a turn that used all four of its owner messages the line is dropped, and the cut line "cut at N characters; ask for the rest." may show once instead. `start --channel discord --autostart on` also warns you at the terminal when the model server is on this machine, model autostart is off and nothing answers there.

## What it adds

- The `discord` channel for `localharness start --channel`. No tool and no command.
- The bot reacts with the ack emoji when it takes a message, replies in pieces of at most 2000 characters (when a piece ends inside a code block, the block is closed there and opened again, with its language, at the start of the next), and asks permission questions as a message you answer with a reaction; only users on the allow list can answer. ✅ allows once and ❌ refuses; ♾️ ("always") takes a second tap, as on the phone: the bot posts a confirm message, and only ✅ on that message records the grant. The bot ignores its own reactions, so it never answers its own question. A plain `mode <name>` message switches the permission mode.
- What the bot sends pings nobody but the person it replies to (no `@everyone`, role or user mention from the model's text), and a masked link (`[text](url)`) is sent as its text followed by the plain address, so you see where it goes. Links in replies show no preview; click to open.
- An allowlisted account can do what you can do at the terminal, including `mode unattended` and "always", except launch a model: a `/model` pick that starts a model server or restarts the managed one gets one line instead, whatever the setting, because Discord cannot put the launch question; a switch to a model already served works. The machine-level setting `channels.remote_unattended: false` keeps `mode unattended` and "always" to the terminal and ACP clients: `mode unattended` then gets one line naming the setting, and questions offer no ♾️. The default, `true`, locks neither. A session no person at a terminal started (a `--no-input`, piped or agent-started `localharness start --channel discord`) is locked whatever the setting says: `mode` can only make it stricter, and no question offers ♾️.
- A line sent once its turn is over (a late notice) goes to the owner's direct messages, not to the last conversation; with no owner it is dropped. At most four messages a turn go to the owner (a file counts as one), then one line says where it was cut. The bot must share a server with the owner, who must allow direct messages from its members; when Discord refuses, the session's log says so once. A parked call's notice with no conversation to post in goes there too, and a ✅ on it runs the call and answers there; a permission question is never sent there first, and with no conversation it is answered no.
- A held call is shown as a short card: what the agent says it is for, why it was held, and the call with the size of an edit or a write. React 🔎 on the question or the notice, or type `/pending N`, and the whole call comes back in one message, or as one text file when it is too long; it never answers the call. In a session no person at a terminal started, a call is parked however long it is. One held after the turn has already sent you its four messages, or when the owner cannot be written to, is skipped and you get one line saying so.
- A reply's review rows are not sent to Discord: no critic lines, no fix-round line, no `job now` line and no `reply pass`, `reply revised` or `reply asks you` line, so a reply that passed arrives alone. A line follows a reply only when its review ended blocked (`reply · unproven: …`), in a fix nobody re-read (`reply · unproven (not re-read): …`) or unreviewed. The lines that say a task opened or closed and a task's readers' rows are not sent either. A delegated agent's failure line (`subagent <name> failed (<reason>) …`) is not sent either; it is written to the log with the agent's name, the reason and the iteration count, and the reply is what tells you if something could not be done. Type `/task show reply` in the chat to read the review of the latest reply there; it comes back as four or five messages at most. Review on the terminal and the phone is unchanged.
- The bot shows as typing from the moment it takes a message until it replies, and stops while a permission question waits for you. A scheduled run shows no typing.
- The model is told what Discord renders: short and plain replies, `**bold**`, `*italic*`, code, `-` lists and `>` quotes, no tables, and a 2000-character message.
- An exported artifact, a tool's picture included, is uploaded to the conversation that asked, else to you; when it cannot be, one line says so and names its id, and the copy stays on the machine, under `artifacts/`. See [Exported files](../artifacts.md).
- Pictures you attach (PNG, JPEG, GIF, WebP; up to 4 per message, 20 MiB each) go to the model with your message; a picture alone is a message too. One that cannot be read (too big, past the fourth, a download failure, or not really an image) is named in the message text as `[attachment <name> not read: <reason>]`, never dropped silently. Pictures are downloaded only from people on the allow list. Seeing them needs a vision model; large ones are fitted to `context.max_image_tokens` like any other image.
- A `doctor` check: whether Discord is configured and how many users are allowed, and a warning when several accounts are allowed and none is the owner. It never prints the token and never logs in.

## Settings

| Setting | Meaning |
|---|---|
| `dispatch.discord.token` | **Machine-level only.** The bot token. Never printed (shown as `**********`). |
| `dispatch.discord.allow` | **Machine-level only.** The Discord user ids that may talk to the bot and answer its questions. Required. A running session stops hearing an id you remove at its next message; an id you add is heard only after the session restarts (see below). |
| `dispatch.discord.channels` | **Machine-level only.** Channel ids to listen in; empty means any channel the bot can see. |
| `dispatch.discord.owner` | **Machine-level only.** The one account the bot may message first. Must be one of `allow`; unset, it is the single entry of `allow`, and nobody when several are allowed. |
| `dispatch.discord.ack` | The reaction added to a message the agent takes; default ✅, `""` for none. A project may set it. |

A repository you clone cannot point the bot somewhere else or widen who may drive it: a project's value for the four machine-level settings is dropped with a warning.

A running session admits an account or channel only while the lists it started with and the machine's `config.yaml` and `overrides.yaml`, read again when either has changed, both allow it: a removal reaches it at once and an account not on the list at start waits for the next start. It checks whether either file changed, without reading it, when a message or a reaction arrives, when it takes a queued line, before it acts on a line it held behind a running turn and when it sends a line first; a project's files are never read.

To take an account off the bot, list the ids that stay: `localharness components set dispatch.discord.allow <id>,<id>` (it replaces the whole list), or edit `allow` in the file that wins (`localharness components get dispatch.discord.allow` names the layer; `overrides.yaml` wins over `config.yaml`, and an id still listed there is still heard). If it is the owner, first set `owner` to an account that stays on the list (`localharness components set dispatch.discord.owner <id>`): the settings are not valid while `owner` is not in `allow`, and `components set` refuses a list that leaves the owner out and says `owner must be one of dispatch.discord.allow (to take the owner off the list, first set dispatch.discord.owner to an account that stays on it, or clear it when none stays)`. To replace every account, clear the owner first (`localharness components set dispatch.discord.owner ''`) and then list the new ids. The account stays in your Discord server and can still read what the bot posts there: take it out of the channel too. To add an account, list every id that stays and the new one the same way, set `owner` if that makes several, then restart the session as below.

- An id you remove from `allow` is not heard from its next message or reaction on, and a line it sent that had not started a turn, one the session was holding behind a running turn included, is dropped: no reaction (`ack`) and no reply. An id you take out and put back before the next start is heard again at once.
- A channel you remove from `channels` is no longer listened in. An emptied `channels` keeps the channels the session started with, because an empty list means any channel and that waits for the next start; a first channel added to an empty `channels` narrows it at once. A changed `owner` takes the next line sent first if that account was allowed when the session started; if it was not, or the settings name none, the one the session started with stays while it is allowed, so adding a second account does not take it away; a removed owner is sent nothing more.
- An id or a channel you add, an `owner` that was not allowed when the session started, and a changed token or `ack`, wait for the next start, and nothing tells you or the account meanwhile: a new account gets no reaction, no reply and no line anywhere. Run `localharness start --channel discord --autostart on` again (it restarts a running background session, and refuses while several accounts are allowed and no `owner` is set, so set one when you add a second account), or end a session you started at a terminal and start it again.
- `plugins disable dispatch` stops nothing that is running, and `--autostart on` then refuses (`dispatch is not on`): `localharness start --channel discord --autostart off` stops the background session and removes autostart until you run `on` again.
- Settings it cannot read or validate (a half-saved file, a YAML mistake anywhere in either file, an `owner` that is not in `allow`) let nobody in, you and the accounts allowed a moment ago included, and the session sends nothing first: a scheduled run's output is dropped and a call that needs your answer is refused, until they can be used again. Saving a file that reads is enough, with no restart, and a message sent meanwhile is not kept: send it again. The session's log says so once for each change, in the terminal of a session you started there and, for the background session, in `journalctl --user -u localharness-session-discord.service`: `the dispatch.discord settings in <the two files> cannot be read or are not valid, so until they are this session answers nobody, you included`. `localharness doctor` names what is wrong, except for a settings file that is a pipe or over 1 MiB: only the `error=` that ends the log line names those (`NotRegularFile`; `ValueError` is the size).

The token comes only from `dispatch.discord.token`. The deprecated environment variables of 0.16.x are no longer read (deleted in 0.17.1); set each value with `localharness components set dispatch.discord.<key> …`. Claude Code's Discord token file is not read either: with no token, `start --channel discord` refuses with one line naming `localharness plugins enable dispatch`, which says so.

## Not there yet

- **A turn already running when its account is removed finishes**, and its replies, questions, held-call cards and files go to that account's conversation. A question it is waiting on is denied when it runs out (that account's reaction no longer answers it), and a parked call's notice already in a removed owner's messages stays parked until an account still on the list answers it: `/pending` lists them, `/approve N` or `/deny N` answers one. To end a running turn now, restart the background session with `localharness start --channel discord --autostart on`, which ends it and starts the session again with the settings as they are, or end a session you started at a terminal.
- **Run against a live Discord server:** login with a real token, a scheduled turn's reply, and a typed message answered. Pairing (`plugins pair dispatch`) has not been run live. Everything else here is tested only against the stand-in for the Discord library, and is listed under "What a live run showed" when it has been run.
- The background session has not been run across a reboot: its unit is tested against a stand-in for the service manager.
- Scheduled runs are tested against the stand-in only: a run at its due time, a suspend across a due time and a restart after a missed time have not been run against a live server.
- Attached pictures are tested against the stand-in only: a real Discord upload reaching the model has not been run. Other files (PDFs, text) are still not passed to the model; the turn sees their name nowhere, only the message text.
- The token is stored as it is in your global `overrides.yaml` (owner-only, mode 600, when LocalHarness writes it); every command shows it as `**********`.
- There is one settings section, `dispatch.discord.*`. A second chat platform added today would share Discord's token, allow list and channels.
- `localharness start --help` still lists `discord` while the plugin is off.

## What a live run showed

| Item | What was seen | Date | Version |
|---|---|---|---|

## More

- [The dispatch plugin's source](../../src/localharness/dispatch/): the channel, the adapter protocol, how a second platform is added
- [SECURITY.md, machine-level-only settings](../../SECURITY.md#machine-level-only-settings)
- [README, the bundled plugins](../../README.md#plugins)
- [localharness.dev/plugins/dispatch](https://localharness.dev/plugins/dispatch/)
- [Write your own plugin](../../examples/plugin-template/README.md)
