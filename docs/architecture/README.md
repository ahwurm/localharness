# localharness architecture: a core harness, a managed runtime, and a metaharness

A local model answers one call at a time. A single call cannot act, it forgets between sessions, and nothing checks what it says. localharness wraps that call in three nested harnesses, so a model that runs on a user's own hardware can finish real work.

On the site: [the architecture on one sheet](https://localharness.dev/architecture/), with one step per part. This folder holds the full page for each part.

## The whole

A user sits at the top and an LLM at the bottom. Everything between them is the harness.

```
user
  task in, reply out
localharness
├─ metaharness         'system 2': slow, deliberate, called up when needed
│  ├─ task harness     control: holds the goal as a note on every request
│  └─ critic harness   monitoring: fresh critics review a reply
├─ core harness        'system 1': fast, automatic
│  │  the loop · the guards · context and memory
│  │  the helpers · the event bus · the plugins
│  └─ agent harness    an agent's YAML file, and the permission gate that holds the agent to it
└─ managed runtime     attaches to an inference server or launches one, right-sized
     llama.cpp · vLLM · Strata · Ollama · LM Studio · Basalt
LLM
```

## The parts

Each row names the problem first, then what localharness does about it.

| Part | The problem | What localharness does | Full page |
|---|---|---|---|
| the agentic loop | a single call cannot act | runs think, act, and look until the model answers | [agentic-loop.md](agentic-loop.md) |
| the guards | a loop can spin, stall, or garble a tool call | caps a run, repairs a call, nudges once, and ends a turn that repeats | [guards.md](guards.md) |
| the agent harness | an agent has to be defined, and its limits have to hold | reads an agent from a YAML file and holds it to the tools, permissions, and budget that file sets | [agent-harness.md](agent-harness.md) |
| the permission gate | a tool call can change a user's machine | decides every call in code: deny, ask, or allow | [permission-gate.md](permission-gate.md) |
| context and memory | the context window is finite, and a session forgets | evicts, compacts, and recalls | [context-and-memory.md](context-and-memory.md) |
| the helpers | large tasks and untrusted content both need a separate agent | delegates to a fresh context window with a narrowed tool set | [helpers.md](helpers.md) |
| the event bus | a loop leaves no record of what it did | publishes every step as a typed event and appends it to a log | [event-bus.md](event-bus.md) |
| the plugins | not every setup needs every part | keeps core small and lets a plugin fill a slot | [plugins.md](plugins.md) |
| the managed runtime | a local model has to fit a user's hardware | attaches or launches, senses, plans, and remembers what worked | [managed-runtime.md](managed-runtime.md) |
| the task harness | a fast loop loses the thread on a long task | keeps a note of the task in front of the model on every request | [metaharness.md](../metaharness.md#the-task-harness) |
| the critic harness | a model grading its own work finds little | has fresh critics review a reply before the user reads it | [metaharness.md](../metaharness.md#in-a-normal-session) |

## Why three harnesses

**The core harness** turns a call into an agent. The loop gives the model tools and another turn, and the guards keep that loop in bounds. Inside the core harness, the agent harness defines each agent in a YAML file and holds the agent to that file: the permission gate stands in front of every tool call. Context management keeps a request inside the context window, and the helpers take work the main agent should not hold. The event bus records each step, and plugins add what a setup needs. [The metaharness page](../metaharness.md) describes this layer as System 1: fast and automatic.

**The managed runtime** gets the model serving. localharness attaches to an inference server that already answers, or launches one sized to the memory it reads on the machine. Every runtime is reached through one OpenAI-compatible client.

**The metaharness** is System 2: slow, and called up when needed. It has two halves, control and monitoring. The task harness is the control half: it holds the goal. The critic harness is the monitoring half: it checks the work, endorses it, or sends it back.

## In the code

- [`agent/`](../../src/localharness/agent): the loop, the guards, the permission gate, context management, and the helpers
- [`tools/`](../../src/localharness/tools): the tool registry and the built-in tools
- [`core/`](../../src/localharness/core): the event bus and the event types
- [`plugins/`](../../src/localharness/plugins), [`memory/`](../../src/localharness/memory), [`channels/`](../../src/localharness/channels): the plugin contract, the memory plugin, and the channels
- [`config/`](../../src/localharness/config): the config loader and the agent YAML model
- [`provider/`](../../src/localharness/provider): the managed runtime and the model client
- [`orchestrator/task_flow/`](../../src/localharness/orchestrator/task_flow) and [`assets/critics/`](../../src/localharness/assets/critics): the task harness, the critic harness, and the critics

## Questions

**What is an agent harness?**
In general use, an agent harness is the code around a model that lets it act: a loop that runs the model's tool calls and feeds each result back, with limits, permissions, and context management around that loop. localharness calls that whole layer the core harness, and keeps the name agent harness for the part that defines an agent and its limits.

**What is the difference between the core harness and the agent harness?**
The core harness is the whole fast layer: the loop, the guards, context management, the helpers, the event bus, and the plugins. The agent harness is the part of it that reads an agent from a YAML file and holds the agent to the tools, permissions, and budget that file sets.

**What does localharness add to a local inference server?**
localharness adds the agentic loop, a permission gate, context management, helpers, an event bus, and plugins on top of the server, and it can launch and size the server itself.

**What is the difference between the core harness and the metaharness?**
The core harness runs each turn. The metaharness sits around the work as a whole: a task harness that keeps the goal in front of the model, and a critic harness that reviews a reply.

**Which inference engines does localharness run on?**
localharness starts and watches llama.cpp, vLLM, Strata, Ollama, and LM Studio, and attaches to Basalt. [The main README](../../README.md#supported-runtimes) lists what each has been validated on.

**Where does a user's data go?**
[data-residency.md](../data-residency.md) explains where each kind of data lives.

## Related

- Next: [the agentic loop](agentic-loop.md)
- [SECURITY.md](../../SECURITY.md): the threat model
- [The main README](../../README.md): install, runtimes, and plugins
