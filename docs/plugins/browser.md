# The browser plugin

Turning it on costs about 100 MB on disk (Playwright's headless Chromium, kept in Playwright's cache, `~/.cache/ms-playwright` on Linux) and several hundred MB of RAM while a page loads (one measurement put the driver and the browser together at about 700 MB on a trivial page). The browser starts at the first `browser_fetch` or `browser_open` and is closed when the session ends, or after `browser.idle_close_s` seconds (120 by default) with no page loading and no browser session open. A browser session is a third context beside the two `browser_fetch` pages, so it adds to that RAM. On a machine whose GPU shares system memory, that RAM is memory the model's cache cannot use while the browser is up.

The `browser` plugin gives the web researcher and the search verifier `browser_fetch`: an https page opened in a real, sandboxed headless Chromium with its JavaScript run, its text returned the way `web_fetch` returns a page (a window of it, the full text kept for `web_page_query`, the next window one `start_index` away). They hold it after `web_search`, `web_fetch` and `web_page_query`. The plugin also gives them `browser_open`, `browser_click`, `browser_type` and `browser_scroll`, which click through a page anonymously on element refs from an accessibility snapshot. The root agent never holds them, because it reads untrusted pages; an agent you define gets them with `tools.add` (for example `tools.add: [browser_fetch, browser_open, browser_click, browser_type, browser_scroll]`). Its description tells the model to call it once, with the same URL, when `web_fetch` answered "low extractable text", and otherwise to use `web_fetch`. It ships with LocalHarness, is off until you turn it on, and its code is [`browser_plugin.py`](../../src/localharness/tools/builtin/browser_plugin.py), [`browser_tool.py`](../../src/localharness/tools/builtin/browser_tool.py) and [`browser_proxy.py`](../../src/localharness/tools/builtin/browser_proxy.py).

## Turn it on and off

```bash
uv tool install 'localharness[browser]'     # name the other extras you use too: a reinstall keeps only the ones it names
localharness plugins enable browser         # asks to download Playwright's headless Chromium, then checks it
localharness plugins disable browser
```

The enable asks "Download Playwright's headless Chromium now? About 100 MB from Playwright's CDN; it runs as a program on this machine (sandboxed by default).", runs Playwright's own installer with its progress on your terminal, then checks four `doctor` rows in this order: `browser-package`, `browser-binary`, `browser-launch` and `browser-sandbox`. It is done when all four pass. The plugin is for Linux and macOS, where the launch check can read the browser's command line; elsewhere `browser-launch` fails with that reason and `browser_fetch` stays off. Enabled before the extra is installed, it writes the enable, names the install line and downloads nothing, so run it again after installing.

In a running session, `/plugins enable browser` asks the same question and restarts the session with your conversation kept. With the plugin on and no Chromium downloaded, no browser tool exists and `localharness start` prints no warning, while `localharness doctor` and `localharness plugins list` say why.

On Linux, when `doctor` says `Host system is missing dependencies to run browsers`, run the install-deps command it prints (apt only), or set `browser.executable_path` to a system Chromium. When `browser-sandbox` fails (Ubuntu 23.10 and later restrict unprivileged user namespaces for a program without an AppArmor profile), add an AppArmor profile for the downloaded headless shell (on Ubuntu 26.04 with `kernel.apparmor_restrict_unprivileged_userns = 1`, a profile of the form `profile <name> <path to the shell> flags=(unconfined) { userns, }` is enough), or set `browser.sandbox: false` in your machine-level config, which accepts an unsandboxed browser. The profile attaches to the shell's path, which carries Playwright's build number (for example `chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell` under `~/.cache/ms-playwright`), so a `playwright install` that changes that folder needs the profile's path updated and the profile reloaded with `apparmor_parser -r`.

`plugins disable browser` removes the tool; the download stays in Playwright's cache.

## Settings

| Setting | Meaning |
|---|---|
| `browser.idle_close_s` | Seconds without a call before the browser process is closed. Default 120; 1 to 3600. |
| `browser.executable_path` | **Machine-level only.** Your own Chromium; empty uses the one Playwright installed. The way out on a distro without the apt libraries. |
| `browser.sandbox` | **Machine-level only.** `true` (default) launches Chromium sandboxed and refuses to run otherwise; `false` accepts an unsandboxed browser, a residual [SECURITY.md](../../SECURITY.md#what-a-web-fetch-may-reach) names. |
| `browser.site_entries` | **Machine-level only.** For each site host, which addresses are a list and the button the site names for older items. Entries are read when a session starts, and `localharness doctor` shows each one. A mistake in one turns the whole browser plugin off until it is fixed, and `doctor` names the field. |

A project cannot set the three machine-level ones: two choose the program the harness starts and whether it is sandboxed, and the third is a site's entry, which is as trusted as your Chromium path. A project can turn the plugin on for itself, only against the Chromium and the sandbox setting your machine already has, and nothing downloads on a project's say-so. Timeouts and limits are constants, not settings.

## Signed-in reading

You sign in once, in a plain browser window on your own machine, and each agent you name can then read its own pages of that account as you, at any time and without asking, with nobody there. It reads through `account_read`, and through `expand_email` if you turn that on (see Opening one mail), in a headless run of the same browser on a profile the harness keeps. Only the `login` command makes such a grant; no config key and no agent file can. `withhold`, `expand` and `forget --agent` change one.

```bash
localharness browser login google --site calendar.google.com/calendar --agent calendar-reader
localharness browser login google --site mail.google.com/mail --agent mail-reader    # one more reader on the same sign-in
localharness browser forget google --agent mail-reader                             # removes that reader
localharness browser forget google                                                 # removes the sign-in
```

`--site` is a host and a path prefix, and may be repeated. `--contact <host>` names a host those pages may connect to for their own scripts and data, and may be repeated; the agent can never open one. Hosts are exact: there are no wildcards. The commands exist while the plugin is on, and take `--config-dir` like the others.

What `login` does, in order:

1. It checks the names and picks the browser (below). A sign-in name and an agent name are lower-case letters, digits and hyphens, at most 32 characters. A name the harness uses itself (`orchestrator`, a built-in role such as `web-researcher`, a name starting `mcp-`) cannot be the agent, and one agent has one sign-in.
2. It loads the first site once in an empty browser to see where the site sends a visitor who is not signed in. That place is how a lapsed sign-in is recognised later. If the site sends such a visitor nowhere, it says so: a lapse will then not be noticed.
3. It opens the window on an empty profile with the browser's password manager and autofill turned off, so the sign-in leaves a session and not a saved password. The first page lists the sign-in's name, the agent, each page it may read, each contact host and the browser's path, with the line "The agent calendar-reader will be able to read these pages as you, at any time, without asking." Follow its link, sign in as you normally would, and close the window. Closing it without signing in cancels.
4. It reads each site once through the new sign-in. If every one ends on its own pages it writes the grant and prints `Signed in. calendar-reader can now read calendar.google.com/calendar. What it reads goes to the agent that asked, which can use the web.` If not, it prints `Sign-in not made; nothing was granted.`, exits with 2 and leaves nothing behind; run the same command again.
5. If the page asked for hosts that are not on the list, it names up to 8 of them. Those names come from the page, not from you. If the page was incomplete, `forget` the sign-in and sign in again with the ones you recognise as `--contact`.

On a sign-in that exists, an option you leave out is the one it has, so `localharness browser login google` alone renews it on its own profile: this is what you do when it has lapsed. To change the sites or contact hosts of a sign-in's only reader, `forget` the sign-in and sign in again, which always starts from an empty profile.

The harness ships no site's entry. To write one, open the list in your own browser, find the button that shows older items in the developer tools' accessibility view, and copy its role and name exactly as shown, in your account's language. Each address is the list's path in the address bar for one account, without any # or ? part; give one for each account. A name that does not match is not harmful: the reader is told it cannot tell whether the list ends and that the entry may not match. A typo in the entry turns the whole browser plugin off until it is fixed; localharness doctor names the field. Entries are read when a session starts: run localharness doctor to see one in force, then start a new session.

```yaml
browser:
  site_entries:
    lists.example:
      lists: ["/box/u/0/", "/box/u/1/"]
      older: {role: button, name: "Show earlier items"}
```

### Several readers on one sign-in

A sign-in can be read by up to eight agents, each held to its own pages: a reader's `account_read` takes only addresses under that reader's sites, and its browser connects only to that reader's hosts. To add one, run `login` on the sign-in with an agent it does not have yet, as in the second line above.

It needs you at a terminal. It first looks where the new site sends a visitor who is not signed in, then shows what the agent would get (its pages, the hosts they may contact, what is withheld from it, the readers the sign-in already has, and where it meets one of them) and asks once. On a yes it reads the new pages through the sign-in. When they read, the reader is added and no window opens. When the site has never been opened in that profile, which is what a second site of the same account looks like, the sign-in's window opens: open the site there, sign in if it asks, and close the window. The reader is added only if its pages then read.

`localharness browser login google` renews the sign-in for all its readers. The window links each reader's first site, and afterwards each reader's pages are read: one whose pages do not read is named with the command that drops it, and the others are renewed. `localharness browser forget google --agent mail-reader` removes one reader and prints the command that would put it back; to change a reader's pages or hosts, remove it and add it again with that command. To move an agent from one sign-in to another, run the add on the sign-in you keep: the refusal prints the two commands. A sign-in whose grant no longer reads stops all its readers; `doctor` shows it with the command that drops one reader.

What the readers of a sign-in share is its profile. A page one reader loads can store what another reader's read later loads (a cookie on a parent domain, storage on a host both may contact). A page's own requests can reach any path of a host on its reader's list. And a reader whose pages hold another's reads those by its own address, without what is withheld from the other. The question says when a host of the new reader is one another reader reads.

The agent is a file in your machine-level config directory, `~/.localharness/agents/calendar-reader.yaml` by default. Two lines are enough:

```yaml
name: calendar-reader
role: You read pages of my calendar and report what they say, briefly and exactly. Start from https://calendar.google.com/calendar/u/0/r/day.
```

Its `tools` section is ignored: the agent holds `account_read`, and `expand_email` if you turned that on for it, and nothing else, and only the root agent can delegate to it. Leave that section out: when the sign-in is removed or its grant stops reading, the agent is an ordinary agent again and the section applies. A file of that name in a project is ignored for this agent, and `login` and `doctor` say so when one exists. What the agent returns comes back to the root as outside content, marked untrusted like a fetched page.

`account_read(url)` loads one plain `https://` address at or under a listed prefix and returns its text the way `browser_fetch` does, with `max_chars` and `start_index` for a long page. A plain address has no user name, port, query, fragment or `%` escape. The tool cannot click, type, upload or download. A redirect the site sends is followed, and the text comes back only when it ends under a listed prefix. The browser connects to listed hosts only, and a host that is not listed is not even looked up. A page's own script cannot move the page elsewhere, and a window it opens is closed.

A read that does not return a page returns one fixed line: the sign-in has lapsed (with the `login` command to run), it is in use by a login window or another read, the page answered an HTTP error, the read left the listed pages, or the page could not be loaded. When a sign-in lapses in a background session, the owner gets one message naming the command, once per lapse however many reads follow.

### Withholding before the agent reads

A sign-in can carry one line, in your words, that says what its agent should not see:

```bash
localharness browser login mail --site mail.example.com/inbox --agent mail-reader --withhold "sign-in codes, password reset links, anything from a bank"
localharness browser withhold mail                    # shows each reader's line
localharness browser withhold mail "sign-in codes"    # changes it after one question at a terminal; "" turns it off; --agent says which reader
```

Before `account_read` returns a page, the model the agent runs on is shown the page as numbered items, with your line, and answers with the numbers of the items that hold any of it. An item is a row of a list or a table where the page marks rows, and a line otherwise. The harness puts `[one item withheld]` in place of each item named and returns the rest; nothing the model writes reaches anyone. When its answer cannot be used, or does not come in time, the agent gets `account_read could not check this page before you saw it, so none of it is shown.` and nothing of the page.

This is a model's judgment, so it misses. It lets some items through and withholds some harmless ones, a page's own text can talk it into either, and lines are judged worse than rows. What keeps a code from leaving is that the agent holds no tool that sends anything bar which rows it opens (next part); this step lowers how often the agent sees one. It costs one model call a read, a fraction of a second on a local GPU, and the model server sees the whole page, as it does when the agent reads one.

The line is in the sign-in's `grant.json`, and `localharness browser withhold <name>` shows it. Changing it needs you at a terminal and no new sign-in. `doctor` says `withholding` on the sign-in's row, and `, opens rows and pages` after it when you turned that on, how many of how many items the last read withheld, and warns with the cause when the last read could not check its page.

`localharness doctor` shows one row per reader of a sign-in: the agent, its pages, how many contact hosts, and its last result with its age (`ok 2 h ago`, `lapsed 3 d ago`). It warns when the sign-in has lapsed, when the last read failed or found it in use, when the last page asked for hosts off the list, when the agent's file is missing or shadowed by a project file, when the browser no longer passes, and when the folder is open to other accounts. The row is read from the sign-in's files; no browser is started for it.

Which browser: `browser.executable_path` when set; otherwise the first that passes of `/opt/google/chrome/chrome`, `/usr/lib/chromium/chromium`, `/usr/lib64/chromium-browser/chromium-browser`, Chrome in `/Applications` on macOS, and last Playwright's own full Chromium when it is in Playwright's cache. The plugin's own download is the headless shell, which cannot show a window, so on a machine with none of these `login` stops and names the command that downloads the full one (`python -m playwright install chromium`, with the harness's own Python). `PATH` is not searched, because the file is started on every read with nobody there. A browser is refused when it is not a compiled binary (a wrapper script reads files any process of yours can change), when it or a folder above it belongs to another account or can be written by one, when it is a snap, and when it lies in a project or the config directory. The path is recorded in the grant, and the same checks run at every read. The headless shell never opens a sign-in.

Two things the machine has to provide. The one sign-in needs a screen: on Linux, `login` stops with `Signing in needs a screen on this machine; there is none.` when neither `DISPLAY` nor `WAYLAND_DISPLAY` is set, and a window cannot be forwarded over Tailscale SSH. Reads afterwards need none. And on Ubuntu 23.10 and later the full browser needs its own AppArmor profile to start sandboxed, as the headless shell does. `localharness browser apparmor [name]` prints the profile for the browser that sign-in would open (the configured one when you give no name, or a name with no sign-in yet, which it says), and two commands that install it; it runs neither, and both need `sudo`, so you run them. It says so when AppArmor is off, when the machine does not restrict unprivileged user namespaces, or when a profile for that browser is already in `/etc/apparmor.d/`. `login` names it when the browser cannot start sandboxed. When Linux libraries are missing it names Playwright's `install-deps` command. `browser.sandbox: false` runs both the window and the reads unsandboxed.

What has and has not been checked. On a real Chromium the tests read a public page through the host list, recognise a signed-out redirect, and read back in the headless browser the cookies a plain window stored. The withholding step has been measured on invented text only, never on real mail. Nobody has yet signed in to Google through this and read Calendar: whether Google accepts the sign-in in this window, which contact hosts its pages need, and how long a session lasts are yours to find, starting from the hosts `login` names. A site's terms may or may not allow software to read your own pages; that choice is yours.

### Opening one mail

A list shows who wrote, not what they want. A reader that you allow can open one row of a page it has read, and read further pages of a list, and get the text behind it.

```bash
localharness browser expand google                  # asks first; at a terminal
localharness browser expand google --off            # takes it back; no terminal needed
```

The question, for an invented sign-in `google` and agent `mail-reader`:

```
mail-reader reads these pages through sign-in google: mail.google.com/mail
It could then also open a row of a page it has read there: the harness clicks the row's one link.
  in a list of mails that opens the mail, and the mail may then be marked read; elsewhere it does what that link does on the site
  which rows it opens is its choice, and text on a page can ask it to
  the site sees which rows it opens; on a work or school account that returns read receipts without asking, so does each sender
  it can also read the next pages of a list at mail.example by clicking the button your config names there, "Show earlier items", which does what that button does on the site; which pages it reads is its choice, and text on a page can ask it to
  at most 5 times each time the agent is asked to open a row and 5 times to read a page, clicking that control at most 50 times in all, and you are not asked for each one
Let mail-reader open rows and read further pages of a list on these pages? [y/N]
```

With no entry for the reader's hosts, the paging line says your config has none and the last line is `at most 5 times each time the agent is asked to open a row, and you are not asked for each one`.

A sign-in with several readers needs `--agent`. `login` has no option for this: a new reader, and one you remove and add again, starts without it. It holds from the next time the agent is asked, and `--off` stops it with the agent's next call.

What the agent sees: a number as `[n]` in front of each row of a page it reads that can be opened. A row gets none when it has no single link, when another row has the same text, or when it was withheld, and a line that is not a row gets none. A number is drawn at random from 1000 to 9999, stays with its row for the run, and works while the latest read that showed the row showed it. A row a later read withholds loses its number.

The tool is `expand_email(n)`. The agent names a number and nothing else. The harness loads the page again, finds the row that number was given to, clicks its one link, and returns the opened page's text under every limit of `account_read`, withholding included. It makes no other click and types nothing. A click that leads to another page, opens a new window or posts a form returns nothing.

The provider may then mark the mail read. Whether it does depends on the site and on how the row opens, and nothing is put back.

The agent can call it five times each time it is asked. A call that was refused, or whose row had moved, is one of the five. A sixth call is answered with a line saying so and does nothing. When the row moved, the agent is told `That row was not found on the page. Read the list again with account_read once; if it is not found again, say so in your reply.`; when it could not be opened, `That row could not be opened. Do not retry in this turn.`; and when the click was made and nothing came back, `expand_email clicked the row and got nothing back. The mail may have been opened and marked read. Do not retry in this turn.` The agent is told to say in its reply which mails it opened. No image is fetched, an opened mail's included.

Who sees which rows are opened: the site. Where an account returns read receipts without asking, which some work or school accounts do, each sender sees it too. Which rows the agent opens is its choice, and text on a page can ask it to, so keep this off an account that returns receipts unasked.

It works on any page the agent can read, not on mail alone, and what a row's link does is the site's. Try it first on a mail you have already read.

It has been tested on an invented page in a real browser. How a given site's rows open is the site's.

[SECURITY.md](../../SECURITY.md#what-a-web-fetch-may-reach) states what signed-in reading guarantees and what it does not.

### Reading further pages of a list

`account_read` takes `next_page=true` for a reader you allowed with `localharness browser expand`, on a host that has an entry in your machine-level config (see the entry paragraph above). It gives the page after the one the agent last read at that address, from its top, with its rows numbered like the first, so `expand_email` can open a row of any page it was shown. `start_index` is ignored with it. Without an entry the agent is told `There is no entry for <host> in the machine's config that this session has, so the harness does not know which control turns its pages. Entries are read when a session starts. This does not say the list ends. Do not retry; tell the person.`

The harness finds the one button the entry names (its role and exact name, once, outside any row, form, link or dialog, with nothing ticked or typed in), clicks it, and proves the page by its rows. Each call starts a fresh visit, so page k is reached by k−1 clicks in that visit; the agent gives no address, key or position. The agent can ask five times each time it is asked, and the harness clicks a list's button at most 50 times in all. A call that ran out of time is given back, and its clicks stay spent; a call that found nothing to click returns its clicks.

What the agent is told when there is no page to give: the button is gone or switched off after it worked earlier (`The list's control for older items, which this entry named and which worked earlier in this run, is now switched off or not there, so this is probably the last page, or the list shifted. Say that the list may end here, and why you think so. Do not retry in this turn.`), or it was never found usable (`The harness found no usable control named "<name>" on this list and has not seen it work in this run, so it cannot tell whether the list ends: the entry in the machine's config may not match this list, or the list has one page. This does not say the list ends. Do not retry; tell the person to check the entry.`); it was not found exactly once outside a row, form, link and dialog, or something is ticked or typed in (`The list's control for older items was not clicked: it was not found exactly once outside a row, a form, a link and a dialog, or something on the page is ticked or being typed in. This does not say the list ends. Do not retry in this turn; tell the person, the entry or the page may need checking.`); no different page showed in time (`Turning the page ran out of time on <host> before a different page showed. The site may be slow, or its control may add rows instead of replacing them. This does not say the list ends. Do not retry in this turn; tell the person.`); the page left the list's address or the click tried to open another document (`The page at <host> left the list's address or the click made it try to open another document, so the harness stopped and returned nothing. Do not retry in this turn; tell the person.`); the page showed no rows that can be opened, or rows already read (`That page showed no rows that can be opened, which can mean the list ends or that the page did not load; say you cannot tell which, and why. Do not retry in this turn.`, `That page showed rows you have already read, which can mean there is no further page or that the entry's control does not turn this list. Say that the list may end here, and why you think so. Do not retry in this turn.`); and when the 50 clicks are used, `The harness has clicked a list's control 50 times in this run, the most it may. Do not read further pages or open rows of a later page again; say in your reply where you stopped.`

The click is the site's own control doing what it does, and a script of the page may send a request of its own with it; the harness stops a click that opens a window, posts a form or asks for another document, and does not check what the button does.

Not there: reaching far back by date, a view other than the entry's list addresses, and remembering where a reader stopped.

### What a sign-in does not cover

Signed-in reading does not guard against these:

- State-changing GETs (list only view prefixes) and redirects followed to any listed host with your cookies.
- The site's non-GET scripts.
- A listed host that lets others receive requests.
- Output leaving in a root-written address (plain shell, a later delegation to the web researcher).
- A permissions-only profile (a shell or code running as you can copy it, swap the browser or edit its grant; a re-enabled password manager stores a password) and an unproxied login window.
- Shell-run `login` (it adds a reader with no password where the site already reads, its question asked of whoever is at a terminal) and `forget`.
- What one reader's page stores, another's read can load, and a reader whose pages hold another's reads those by its own address.
- Project instructions in the reader's prompt (they can only reword its task).
- A lapse unseen on a site that serves signed-out visitors in place, its sign-in page returned as a page.
- With `--withhold`, what its judge misses, a page's own text steering which items it names (and so what their absence tells), the model server reading the whole page, and a project's choice of model and sampling.
- An opened mail may be marked read, text on a page can ask for rows to be opened, what a row's link does is the site's, and which rows it opens is seen by the site and, where it returns read receipts unasked, by the senders.
- Untested live use (`navigator.webdriver`).

## What it does not do

- No signed-in browsing through `browser_fetch` or the session tools: no cookies or storage survive a browser session, and within one session cookies persist. Each `browser_fetch` still gets a fresh context that is closed after it. Reading your own account's pages is `account_read` (above), whose agent holds none of these tools.
- Clicking and typing are in. Signing in (password fields are refused), posting forms (a POST navigation is refused and the page stays as it was), downloads and uploads are out.
- No screenshots.
- No plain-http pages: `browser_fetch` opens https only, and `web_fetch` reads http pages.
- No browser-backed search.
- No anti-bot stealth: its user agent is Chromium's own, which says HeadlessChrome, with LocalHarness and its version appended, so a site that refuses headless browsers refuses this one.
- No `localhost`: a browser session reaches public https pages only. No driving your own app under test; a config child with `bash_exec` does that.
- No reaching a private service (see the next section).

## What it reaches

Public addresses only, by the same rule as `web_fetch`, applied to every request the page makes: the page, each redirect, every script, image request, `fetch` and WebSocket leaves through a proxy the plugin runs on `127.0.0.1` for the life of the browser, with a user name and password made new at every launch. The proxy accepts only `CONNECT`, judges each one by the public-address rule and connects to the address it checked, never a fresh lookup. QUIC is off, WebRTC may not send UDP outside the proxy, and Chromium writes no crash dumps.

Every launch checks this before any page: a navigation to a loopback port must be refused by the proxy while a listener on that port sees nothing, and Chromium's command line must carry the proxy and the flags. A launch that fails the check keeps `browser_fetch` off, with "reach check failed" in `doctor`.

Images, media and fonts are not downloaded. A navigation waits for the page's `load` event and half a second more, at most 30 seconds. The page's text is cut inside the browser to 4,000,000 characters by default (`web_fetch`'s download budget, counted as the page's own string length counts characters) before it reaches the harness. At most two `browser_fetch` pages load at once (a third waits), plus one browser session at a time; a second agent that asks for a session is told to use `browser_fetch`. A session is released when its agent finishes, and one untouched for 600 seconds is closed (not a setting). Typed `text` is at most 256 characters and a `url` at most 2048.

`org.web_fetch_allow_private` is `web_fetch`'s alone. One GET with no origin can reach a service you named, but a page has an origin and runs code, so honouring the allowlist would let a public page rebind its own name to that service after loading, read its answers as same-origin and send it POSTs. Reading a private service stays `web_fetch`'s job.

See [SECURITY.md, What a web fetch may reach](../../SECURITY.md#what-a-web-fetch-may-reach).

## Not there yet

- The terminal prints `browser_fetch` and the four session tools as their own tool lines rather than in the `web_search · web_fetch` counter, and in `--verbose` gives its result no "web results — UNTRUSTED" close note (the result still opens with the untrusted banner the model reads).
- A `browser_fetch` or session-tool result takes the context store's generic large-result path, which evicts later than the early web-result eviction at half the window.
- The bench's ask-rate replay counts `browser_fetch` as an undeclared family.
- A config child that names the prefixed `plugin:browser.browser_fetch` keeps a copy not bound to its own store, so name it `browser_fetch`; the prefixed `plugin:browser.browser_open` copy answers with a line that the session needs an agent of its own, so name it `browser_open`.

## More

- [localharness.dev/plugins/browser](https://localharness.dev/plugins/browser/)
- [SECURITY.md, What a web fetch may reach](../../SECURITY.md#what-a-web-fetch-may-reach)
- [README, the bundled plugins](../../README.md#plugins)
- [Write your own plugin](../../examples/plugin-template/README.md)
