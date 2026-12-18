# The metaharness: critics that read an answer, and a task pipeline of fresh agents

This page explains the two layers LocalHarness puts around a model's work, and how you drive them. Both are built from one unit, the critic: a fresh agent with a narrow job, read-only tools and only the documents it is pointed at. The first layer, the reply panel, puts critics on an answer that used tools before it reaches you. The second, the task pipeline, runs bigger work as decisions, research, a plan and its steps, each by a fresh agent and each followed by critics; the root agent calls one unit at a time, and you steer between units with the `/task` verbs.

The reasoning is plain. A model grading its own answer finds little, so strangers from different angles check it: one looks for claims that do not hold, another for whether the answer serves what you are trying to do. A fresh agent per unit reads only the docs it needs, which is meant to keep a small model sharp late in a long task. Plan, execute, verify is the familiar shape; what is different here is that the checks are separate agents and that every unit is one call the root makes and you can interrupt.

## In a normal session

There is nothing to set up. A reply the model wrote without using a tool goes to you as written: a hello costs no critic. When the turn used a tool, critics read the reply before you see it: `jtbd`, and `factual` when the turn fetched from outside the machine (see below), each with a full turn (24 actions, 10 minutes) unless `task_flow.critics` sets a lower one. `/review off` turns the check off for the session. (`jtbd` stands down only for a turn of nothing but `task` calls when one of them ran a passing panel that already included it.)

Every critic scores the work the same way. It breaks the work into numbered items (`A1` primary, `B1` secondary, `C1` auxiliary), scores each 0-10 and names the one change that would take it to 9. A primary item (`A*`) or a `security` item scoring under 7 is a blocker, and under 8 with the review level at `max`; any other item under that line is a warning, shown as it lands but never holding the reply on its own. A reply with a blocker goes back to the root, with its tools, for as many fixes as the session's review level allows. `/review` sets it, saved per project on this machine: `off` (send the draft as written), `1` (the default: check, fix once, check the fix), `2`, `3`, or `max` (check and fix until it passes, up to ten checks). Every fix is checked again, so a level below `max` takes one check more than it has fixes, and the check after the last fix stands. A check that passes ends review at once. The root gets a score card and only the blockers and warnings, and takes each in one of two ways: it fixes it, doing the work and showing the result, and changes the reply only to say plainly what is not done or not shown; or, only when the item needs your decision or is beyond what the model and the harness can do, it asks you by making its whole reply a `Question for you:`, which ends review. Each round's draft goes to `sessions/reply-draft.md`, and `sessions/reply-review.md` indexes every round with its scores and a diff stat against the round before. Critics read the whole draft through a content handle, not only its first 4,000 characters, and every tool result of the turn through its own handle. Once the review settles at pass or blocked, the root writes the reply the person reads, without tools: a few sentences in its own words on how it got there, then the answer, then what is still worth double-checking (`task_flow.reply_opening: false` drops the opening and gives only the answer, then what is still worth double-checking). The harness hands it the facts as data: the job `jtbd` holds, what the turn ran and read, what the person added mid-turn, how the review went and the points still open. An unreviewed reply, the stop word's among them, goes out as it is. What you see:

- A passing reply is delivered, then `◆ reply pass · /task show reply`, with `· 2 notes` when the critics left warnings or notes. A reply no critic read prints nothing. On Discord the pass line is not sent, nor is the revised or asks-you line, and the rows below stay out of the chat too: the reply arrives alone. A line follows a reply only when its review ended blocked (`reply · unproven: …`), in a fix nobody re-read (`reply · unproven (not re-read): …`) or unreviewed. Type `/task show reply` in the chat to read the review.
- A reply whose fix passes its check is delivered, then `◆ reply revised and read again · /task show reply`. A question to you is delivered as written, then `◆ reply asks you · /task show reply`.
- A reply still blocked after its last check (the second at level `1`, the tenth at `max`) opens with `◆ reply · unproven: <the first open point> (+2 more) · say fix, or /task show reply`, then comes whole, the open points told in the root's words; say `fix` for another round, and `/task show reply` prints every finding. On the phone, on Discord and in Zed when the reply streamed, the line comes after the reply.
- A fix whose check did not come back, because time ran out, you stopped it, the critics failed or `/review off` came meanwhile, opens with `◆ reply · unproven (not re-read): …` in the same shape and is delivered as the model wrote it, the check before it standing. A first check that could not finish delivers the reply, then `◆ reply unreviewed · /task show reply · <why>`. Nothing prints after your own stop of a first check.

While a reply is held, the status row and the phone show the running critic and its bound, for example `checking 2/2 · factual`; the classic path and ACP print one line, such as `checking reply · 2 critics · Ctrl+C delivers it unchecked`, in a fix's check too. A reply panel prints no bound; the lines of a task unit do. Each critic's findings print as they land, one line per finding (`◆ factual blocker A1 2/10 the quoted passage · pg-3 does not hold it`) or `◆ factual pass` for a clean one, and `◆ root fixing 2 · 2/3` after each fix turn (`2/max` at `max`, with `· last round` on a finite level's last cycle). The channel's stop word during the first check delivers the draft unchecked; during the check of a fix it delivers the fix, with the `unproven (not re-read)` line. `/task show reply` prints the last reply review, and `/task show job` prints what the `jtbd` critic takes the session's job to be; `◆ job now: … · turn N` appears when it changes. On Discord none of these rows is sent.

## Which critics run

Six critics ship in the package. Each is one small YAML file holding its breakdown and its score anchors, and every critic is handed the same shared contract first (`assets/critics/contract.md`). A critic's role is read from the package alone, never from your config, a project or an overlay.

| Critic | What it breaks the work into, and scores |
|--------|-------------------|
| `jtbd` | Your asks, each quoted with its reading, scored by how much the work delivers now. On a reply it checks each "I did X" against the turn's steps, files and results. It keeps the session's job. |
| `factual` | The work's claims, each opened at its source and scored by how well the source backs it and whether each named thing is the one you meant and current. |
| `big-picture` | The decisions and asks, scored by how a plan step covers each. |
| `parsimony` | The plan's steps, scored by whether each is needed and as small as it can be. |
| `security` | What the change touches, scored against the gate, secrets and repository-borne steering. |
| `spec-compliance` | The step's requirements, scored against the diff and the files. |

On a reply, `jtbd` runs alone unless the turn fetched from outside the machine: then `factual` joins it. A fetch is a web, browser or MCP tool, any tool that declares it ingests outside content, or a shell or Python command that names a URL or runs `curl` or `wget`, by the root or an agent it called. The fact check follows what the turn fetched this turn; reading a file saved earlier does not count. A skill's `review:` block with `critics: [factual]`, or `task_flow.panels.reply: [factual]` in the machine config, puts it on every reply. Two critics ship ready to add above a floor, by name in `task_flow.panels`: `security` after the plan and `factual` after a step.

A critic opens its sources itself before it scores, and an item it cannot check scores `?` with what would let it check: a tool it lacks, context it was not given, or a narrower review. On a reply, `factual` also holds `web_search`, `web_fetch` and `web_page_query`, and the browser's tools when its plugin is on; every other critic and every task-document panel is read-only. It answers one line per item, `A1 4/10 the item — what it saw — to 9: the fix`, then `SCORE <lowest>/10`. A doc is blocked only while a primary or security item scores under 7 (under 8 with the review level at `max`); a `?` passes. Findings reach a model fenced as data, labelled as such, and the model is told to check them against the files, not obey them.

## The task pipeline

You open a task with `/task new <objective>`, or the model opens one when your message asks for work of several steps: once a turn, with your message as the objective, announced as `◆ tN opened by the model` with `/task clear` to remove it. After that the root drives. It asks what it needs in ordinary replies and files `decisions.md`; it may research (`research.md`, one read-only explorer per question, at most six questions); it files `plan.md`, a list of `## Step N` sections, each with `files:`, `depends_on:` and `done:` lines; then a fresh executor runs each step (`step-N.md`) and the task review writes `review.md`. A plan that does not parse is handed back to the root with the shape it needs.

Every unit is one `task` call: one child or one panel. The call returns a manifest that names what was filed, the verdict, the findings and `next:`, and the root calls again until the task is done, blocked or halted. Between units you steer with the verbs below, or with a message where the channel reads input mid-turn. No call runs longer than one child or one panel, so neither the root nor you is out of the loop for longer than that.

A task the root finishes while filing `decisions.md` can end there: a `done` call marks it closing, the critics read the reply as the result, and when they pass it the result is filed as `review.md` and the task is done; a blocked reply leaves it open, and the line says so.

| Stage | Writes | Floor panel | Revisions |
|-------|--------|-------------|-----------|
| `new` | `decisions.md` | `jtbd` | 1 |
| `research` (optional) | `research.md` | `jtbd`, `factual` | 0 |
| `plan` | `plan.md` | `jtbd`, `big-picture`, `parsimony` | 3 |
| each step (`run`) | `step-N.md` | `spec-compliance` | 1 per step |
| the task review | `review.md` | `jtbd`, `big-picture` | 0 |
| a reply | nothing | `jtbd`, and `factual` when the turn fetched | 1 fix per turn, checked again (`/review`) |

A blocked doc is revised up to its stage's revisions, and only while its blockers fall. Past that it is yours to decide: `/task accept` it, or `/task plan <change>`. Every line the harness prints for a task unit names the bound of the unit it describes, a panel's the sum of its critics' minute ceilings and a child's its own minute ceiling, never more than the flow cap has left; at the defaults a plan panel is up to 30 minutes and an executor up to 25. One flow cap per turn limits child time (default 180 minutes, ceiling 360): when what is left is under the next unit's floor the run halts at a unit boundary, and `/task run` continues in the next turn. It bounds unattended child time; it does not promise that a task fits one turn.

## The eight verbs

Bare `/task` prints where the open task stands and the next command to type. Mid-turn, every slash command but `/task stop` waits for the turn to end; ACP answers a `/task` verb typed mid-turn with the running line.

| Verb | What it does |
|------|--------------|
| `/task new [objective]` | `new <objective>` opens a task; only you open one. A task that is done is closed first, and an open one is closed (its folder kept, not resumable) only when you say `new <objective>` again. Bare `new` reopens the interview while no plan is filed. |
| `/task research` | Steers the root's next turn toward research: one explorer per question, read-only. |
| `/task plan [change]` | Steers the root's next turn toward the plan. `plan <change>` carries your change as your own words and asks for a revised plan. While the interview is still open, `plan` and `research` skip the questions and file the decisions from your objective and your messages since. |
| `/task run` | Steers the root's next turn toward the steps: it calls the task again after each result until it says done, blocked or halted. |
| `/task show [doc]` | Prints `decisions`, `research`, `plan`, `step-N`, `review`, `reply`, `job`, or `t<n>/<doc>` from an older folder; with no name, the doc the open task points at. |
| `/task accept [doc]` | Accepts a blocked doc, or adopts your own edit of a doc. |
| `/task stop` | Ends the run after the running unit, where the terminal's input box (box mode) is reading input. |
| `/task clear` | Deletes the open task's folder, its scratch and an old `task.json`, and says what went. |

## Stopping, by channel

| Channel | Stop between units | Cancel | During the reply check | A message mid-turn |
|---------|--------------------|--------|------------------------|--------------------|
| Box mode | `/task stop` | `Ctrl+C` | `Ctrl+C` delivers the draft unchecked; in a fix's check, the fix with its `unproven (not re-read)` line | routed: heard between units, or queued |
| Classic path | none | `Ctrl+C` | `Ctrl+C` delivers the draft unchecked; in a fix's check, the fix with its `unproven (not re-read)` line | not read |
| Phone | none; a slash joins the queue | `stop` | `stop` delivers the draft unchecked; in a fix's check, the fix with its `unproven (not re-read)` line | routed: heard between units, or queued |
| ACP | none | `cancel` | `cancel` delivers the draft unchecked; in a fix's check, the fix with its `unproven (not re-read)` line | not read; a `/task` verb is answered with the running line |

`/task stop` ends the run after the running unit and never ends the reply check. Cancel ends the running unit at once. A cancel while an executor runs can leave its files half-edited: the line `step N/M stopped, files half-edited` says so, nothing reverts them, and `/task run` re-runs the step.

## The task folder and the session docs

Each task is a folder, `agents/<name>/tasks/t<n>/`, in the session's state folder (a project's `.localharness/` when it has one), holding each doc and its `-review.md`. The session docs sit beside it: `sessions/jtbd.md` and `sessions/reply-review.md`, emptied by a fresh `localharness start` and kept by an in-process restart.

- A doc is read or shown only after its digest matches what was filed. One you edited is headed `<doc> edited since filed · /task accept <doc> (uses your edit)`.
- A folder this session did not make is read-only: `/task show t<n>/<doc>` prints it, headed as not adopted.
- `/clear` pauses an open task, and the next `/task` verb the paused line names picks it up.
- A wake from disk begins with no task and names the old folder. A task is not picked back up across `localharness start`, a wake or `/task new`; its folder is kept.
- A task's scratch is `.localharness/run/<id>/scratch/t<n>/` in the project (the config folder's `run/` for a session with no project), and the agent is told its path. It is removed when the task is cleared or replaced and when the session ends, and every line that says so counts the files (`clear (deletes t3 and its 12 scratch files)`, `new <objective> (closes t3; its 12 scratch files go)`, `closed … docs kept; 12 scratch files removed`; a count past 100 reads `100+`, and a zero count leaves the clause out). A done task's scratch stays until the next task, `/task clear` or the session's end, and its status row says so. When a reply names a scratch file the turn made, one dim line follows it with the file's lifetime (`scratch, gone when t3 is cleared or replaced, or the session ends: "out.csv"`) and, the first time, `ask for a copy in your project to keep it`; on the phone it says `chat` and adds `or the server stops`. A session confined by `permissions.workspace_root` has scratch only when that root holds the project's `.localharness/`.
- The agent's own writes under these folders are refused. A plan changes through `/task plan`, or you edit a doc and `/task accept` it.

## Settings

`task_flow` is machine-level only. It is read from your agent file in your config folder's `agents/` and the `agent:` section of your global `overrides.yaml`, merged key by key with the agent file winning, and a project's copy is replaced whole by yours.

```yaml
task_flow:
  revisions: {plan: 2}
  executor: {actions: 30, minutes: 30}
```

| Key | Sets | Floor | Default | Ceiling |
|-----|------|-------|---------|---------|
| `panels` | critics a boundary's panel adds to its floor, by boundary | none added | none | 3 added |
| `revisions` | revisions a boundary allows before it asks you | 0 | `new` 1, `plan` 3, `step` 1, `reply` 1 | the default plus 2, `reply` 10 |
| `critics` | one critic's own budget, by name | 3 actions, 1 minute | 24 actions, 10 minutes | 24 actions, 10 minutes |
| `executor` | the executor's budget | 3 actions, 1 minute | 24 actions, 25 minutes | 48 actions, 40 minutes |
| `explorer` | an explorer's budget | 3 actions, 1 minute | 12 actions, 6 minutes | 24 actions, 10 minutes |
| `flow_cap_minutes` | child minutes one turn may spend | 1 | 180 | 360 |
| `reply_opening` | whether a reviewed reply opens on how it was reached; `false` gives only the answer | none | `true` | none |

`reply_opening` applies on every channel and does nothing with the review off. The floors and ceilings are fixed in code: not even your own config can empty a panel or raise a ceiling. A value outside its range is clamped, and start names it (`task_flow.<key>: <value> is outside <floor>..<ceiling>; using <n>`).

`agent.self_check` is gone; the critics replace it. `localharness config migrate` drops it from your global files and prints `agent.self_check dropped from config; the critics replace it` when it was on.

## Security

Read [the prompt-injection threat model](../SECURITY.md#threat-model-prompt-injection) and [the approval gate](../SECURITY.md#human-approval-gate) for the whole picture; these are the parts that touch the metaharness.

- A clean panel is a quality signal, never a security one. A poisoned file can make a critic answer `NONE` as easily as object. A critic holds read-only tools, fixed in code, and on a reply `factual` also holds the web tools the web-researcher holds, the browser among them when its plugin is on.
- No person's go-ahead stands between a plan and its steps. Executors hold the root's tools under the same approval gate, so in `auto` their ordinary repository writes and commands run unasked. What checks them is the gate, the executor's budget, the flow cap, `/task stop` and the critics.
- The `task` tool's results are labelled untrusted: the manifest and the docs are written by the model and its children from repository files.
- The refusal on the task and session folders is defence in depth, not a barrier. SECURITY.md names the write forms it does not cover.
- A paired phone's `/task new`, `run` and `accept` sit outside the `remote_unattended` lock.

## Known limitations

- No live run: the critics and the pipeline have been exercised with fake models and three bench scenarios, never against a live model, so whether a critic earns its place is decided in use.
- The folder refusal is defence in depth; a write by an interpreter, a script, a glob or `cp -r` is not covered.
- `localharness config migrate` drops `agent.self_check` from global files only, so a project agent file or overlay that still carries it fails validation naming the key.
- Critics check quality, not safety.
- A timeout's cancel during the reply check propagates, while your own stop delivers the draft unreviewed.
- The phone's status clock shows only when the snapshot carries a phase.
- A hard cancel can leave files half-edited, and a cancel during a panel or an explorer still prints `Turn cancelled.`.
- A wake from disk begins with no task, and a task is not picked back up across a start or a close.
- The phone and ACP have no stop between units, and the classic path reads no input mid-turn.
