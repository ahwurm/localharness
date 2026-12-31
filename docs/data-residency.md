# Data residency

Where LocalHarness keeps your data, and what can leave your machine.

## On your disk

Almost everything LocalHarness needs lives in a folder named `.localharness`. That covers your chats, memory,
config, logs and event stream, and each session's scratch space for temporary scripts and artifacts. Three
things sit outside it: memory's embedding model, in the Hugging Face cache; the tokenizer's vocabulary cache;
and the autostart service file, if you turn autostart on.

It writes anywhere else only where you tell it to. A `--private` session keeps nothing of itself when it ends;
files you had the agent write into your project stay.

## Permission gate

The permission gate is on by default. A request that reaches outside the project folder waits for your yes.

## What leaves the machine

LocalHarness has zero telemetry: no analytics, no account and no automatic update check (`localharness update`
contacts PyPI when you run it). With a model served on your own machine, no hosted API is involved. The
exception is web search: `web_search` sends your query to search sites the `ddgs` library picks, such as Google,
Yahoo, or Brave (or only to your SearXNG instance, if set), and with the browser plugin on and no SearXNG instance,
`browser_search` sends it to Bing.

Downloads are the other contact. A model you agree to fetch and memory's small embedding model come from
Hugging Face, and the tokenizer's vocabulary comes once from its own host. A llama.cpp build you ask for, with `localharness runtime install llamacpp` or by saying yes to the offer at a terminal, comes from github.com/ggml-org/llama.cpp. Plugins you turn on, such as phone
push, Discord or an MCP server, contact their own services.

Engines and libraries have settings of their own. vLLM reports usage statistics unless `VLLM_NO_USAGE_STATS=1`
is set, and Hugging Face downloads carry telemetry headers unless `HF_HUB_DISABLE_TELEMETRY=1` is set.

The full list is under [What localharness start contacts](../SECURITY.md#what-localharness-start-contacts), and
private sessions are under [Private sessions](private-sessions.md).
