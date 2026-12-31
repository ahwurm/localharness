# The browser plugin

Turning it on costs about 100 MB on disk (Playwright's headless Chromium, kept in Playwright's cache, `~/.cache/ms-playwright` on Linux) and several hundred MB of RAM while a page loads (one measurement put the driver and the browser together at about 700 MB on a trivial page). The browser starts at the first `browser_fetch` or `browser_open` and is closed when the session ends, or after `browser.idle_close_s` seconds (120 by default) with no page loading and no browser session open. A browser session is a third context beside the two `browser_fetch` pages, so it adds to that RAM. On a machine whose GPU shares system memory, that RAM is memory the model's cache cannot use while the browser is up.

The `browser` plugin gives the web researcher and the search verifier `browser_fetch`: an https page opened in a real, sandboxed headless Chromium with its JavaScript run, its text returned the way `web_fetch` returns a page (a window of it, the full text kept for `web_page_query`, the next window one `start_index` away), and `browser_search`: a search of Bing in that browser, returned as title, URL and snippet (not offered while `LOCALHARNESS_SEARXNG_URL` is set). They hold them after `web_search`, `web_fetch` and `web_page_query`. The plugin also gives them `browser_open`, `browser_click`, `browser_type` and `browser_scroll`, which click through a page anonymously on element refs from an accessibility snapshot. The root agent never holds them, because it reads untrusted pages; an agent you define gets them with `tools.add` (for example `tools.add: [browser_fetch, browser_search, browser_open, browser_click, browser_type, browser_scroll]`). `browser_fetch`'s description tells the model to call it once, with the same URL, when `web_fetch` answered "low extractable text", and otherwise to use `web_fetch`. It ships with LocalHarness, is off until you turn it on, and its code is [`browser_plugin.py`](../../src/localharness/tools/builtin/browser_plugin.py), [`browser_tool.py`](../../src/localharness/tools/builtin/browser_tool.py), [`browser_search.py`](../../src/localharness/tools/builtin/browser_search.py) and [`browser_proxy.py`](../../src/localharness/tools/builtin/browser_proxy.py).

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

You sign in once, in a plain browser window on your own machine, and each agent you name can then read its own pages of that account as you, at any time and without asking, with nobody there. It reads through `account_read`, through `expand_email` if you turn that on (see Opening one mail) and through `move_email` if you turn that on (see Moving one mail), in a headless run of the same browser on a profile the harness keeps. Only the `login` command makes such a grant; no config key and no agent file can. `withhold`, `expand`, `move` and `forget --agent` change one. The agent holds no tool that sends anything bar the rows it opens and the mails it files with the keys your config names.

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

The harness ships no site's entry. To write one, open the list in your own browser and find the button that shows older items in the developer tools' accessibility view. Its role must be `button`; no other role is accepted. Copy its name exactly as shown, in your account's language, up to 40 characters. Put the entry under `browser:` in `~/.localharness/config.yaml`. Each address is the list's path as the address bar shows it once the list has loaded, with its # fragment if it has one: letters, digits and . _ ~ - between slashes, at most 80 characters with the fragment, and up to four of them; never a ? part. If a page turn stops before its first click, compare the entry's list address with the address bar once the list has loaded: a # part the site adds must be in the entry. A name that does not match is not harmful: the reader is told it cannot tell whether the list ends and that the entry may not match. A typo in the entry turns the whole browser plugin off until it is fixed; localharness doctor names the field. Entries are read when a session starts: run localharness doctor to see one in force, then start a new session.

```yaml
browser:
  site_entries:
    lists.example:
      lists: ["/box/u/0/", "/box/u/1/"]
      older: {role: button, name: "Show earlier items"}
```

An entry may also hold a part for moving a mail; see Moving one mail.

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

`account_read(url)` loads one plain `https://` address at or under a listed prefix and returns its text the way `browser_fetch` does, with `max_chars` and `start_index` for a long page. A plain address has no user name, port, query, fragment or `%` escape. The agent cannot click, type, upload or download. The harness itself clicks one thing for a reader you let open rows: a row's link, or, where your config has an entry, that list's control for older items (see *Reading further pages of a list*). A redirect the site sends is followed, and the text comes back only when it ends under a listed prefix. The browser connects to listed hosts only, and a host that is not listed is not even looked up. A page's own script cannot move the page elsewhere, and a window it opens is closed.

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

`localharness doctor` shows one row per reader of a sign-in: the agent, its pages, how many contact hosts, and its last result with its age (`ok 2 h ago`, `lapsed 3 d ago`). It warns when the sign-in has lapsed, when the last read failed or found it in use, when the last page asked for hosts off the list, when the agent's file is missing or shadowed by a project file, when the browser no longer passes, and when the folder is open to other accounts. The row is read from the sign-in's files; no browser is started for it. An agent's tools never write a sign-in's folder, in any mode; they can still read it, the profile's cookies included.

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
Let mail-reader open rows and read further pages of a list there? [y/N]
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

### Moving one mail

A reader that you allow can move one conversation of a list it has read to a place you name: `archive`, or a label of yours that already exists. It cannot create a label.

**The harness ships no site's entry**, so `localharness browser move` refuses every sign-in until you write one. To write the move part, in order:

1. Turn the site's keyboard shortcuts on (a setting of the site). Then run `localharness browser move <name> --check`: it ticks one mail, presses the menu key and closes the menu, and says whether the key acted.
2. Copy each value from your own browser: the key the site's own help names for archive and for opening its move menu, the attribute that names a conversation (read in the developer tools; it may sit on more than one element of a row, if they all carry the same id), the menu's entry that sends a mail back, the names of the site's own entries that must never be a place, and, optionally, the view addresses. A wrong view only makes a later put-back say it did not find the mail, but a malformed one turns the whole browser plugin off until it is fixed.
3. Put it under the site's entry in `~/.localharness/config.yaml`; quote the single-character keys. A key is one of the lower-case letters, digits and a few marks (`# ! ? / . , * = -`), never a chord, a named key or an upper-case letter, and the two keys differ.

```yaml
browser:
  site_entries:
    lists.example:
      lists: ["/box/u/0/"]
      older: {role: button, name: "Show earlier items"}
      move:
        archive_key: "y"
        menu_key: "m"
        id_attr: data-thread
        back_entry: "Home"
        archive_view: "#everything"
        label_view: "#tag/{name}"
        not_places: ["Dump", "Scrap", "Outbox", "Make one"]
```

`older` stays required, so a site that only moves also names its older-items button. `archive_key` archives. `menu_key` opens the site's menu of places, for a label and for put-back. `back_entry` is the menu's entry that sends a mail back to the list; it can never be a place, and nor can any name in `not_places` (the site's own system and action entries, written as your account shows them, compared without case). `archive_view` and `label_view` are optional fragments of the address of the archive's and a label's view (`{name}` once in the label's, spaces as `+`); put-back uses them, and a malformed one turns the whole browser plugin off until it is fixed.

```bash
localharness browser move google --place archive    # asks first; at a terminal
localharness browser move google --off              # takes it back; no terminal needed
localharness browser moves google                   # lists what was moved, newest first
```

`move google --place archive --place Taxes` lets the reader move to both; `--place` replaces the list, and adding a place asks only about the places added. `--place Archive` is read as a label named Archive; for the site's archive write `archive`. `move google` alone shows the places. A sign-in with several readers needs `--agent`. It refuses a sign-in none of whose pages is a host whose entry has a move part, and says which: no entry, an entry with no move part, or a browser section that is not valid (run `localharness doctor`). The question, for an invented sign-in `lists-mail`, agent `mail-reader` and the entry above:

```
mail-reader reads these pages through sign-in lists-mail: lists.example/box
It could then also move a conversation of a list it has read there: the harness ticks its row and presses the site's own key.
  it presses only this key, which your config's entry for lists.example (~/.localharness/config.yaml) names: y to archive
  to these places only: archive
  a move takes the whole conversation out of the list; a reply to an archived one may bring it back
  the harness does not know what a key does on the site: if the entry names a key that deletes, that is the key it presses; text on a page can ask it to move mails, which can take a mail out of your list without you seeing it
  which mails it moves is its choice; at most 10 times each time the agent is asked and at most 50 in any 24 hours through this sign-in, and you are not asked for each one
  each move is kept, without text, with the key that was pressed: localharness browser moves lists-mail lists them
  it needs the site's keyboard shortcuts on; answer no unless y is what the site does on your account today
Let mail-reader move mails to these places? [y/N]
```

When a place other than `archive` is listed the question also names the menu key, `Enter` and `Escape` inside the menu, the entry's menu word that puts a mail back, the names the entry refuses, and that a label is up to 40 letters, digits, spaces and `. _ -`. The keys are the entry's at the time of the yes; an entry edited afterwards changes what is pressed, and the record shows it.

**Asking you before each move.** `localharness browser move <name> --review` makes each move of that reader wait for your approval on your Discord channel; nothing moves unless you approve that call there, and `--no-review` (at a terminal) takes it off. A session with no way to ask (`--no-input`, `localharness run`, a channel with no owner) refuses every move. Only the owner's answer counts (`dispatch.discord.owner`), on Discord only. The card carries the reader, the place, the mail's number and the mail's sender and subject, cut and cleaned (control characters and backticks removed), sent to that channel; it carries no key. Each card waits 30 minutes (`permissions.ask.timeout_s` changes it), and that wait counts against the run's own time budget, so raise the run's budget with the timeout. After a denial or an unanswered card no more are asked in that run. A call that is held and not approved counts nothing toward the ten. The hold binds the reader's model and a plain write to the grant; it does not bind code an agent with a code tool runs.

**What the check does not say.** `move <name> --check` needs a reader that already has a place and a list with at least two mails. It ticks the first mail below the list's first row, presses the entry's menu key once and closes the menu with `Escape`; it chooses nothing, moves nothing and records no move, and the day's count does not change. It says that the menu key acted, not that the archive key acts, nor that the menu's entries can be reached, and it cannot see a later change of the site's setting. A menu that opens without a text field the harness can see is told as its own line (the shortcuts seem to work); no menu at all is told as probably off. It needs you at a terminal.

**The tool** is `move_email(n, to)`. `n` is a number that `account_read` showed as `[n]` in this run and `to` is one of your places. The harness loads the list, clicks the older-items button as many times as the row's page needs (inside the click budget of Reading further pages of a list), ticks that row's own tick box, checks that this row and no other box on the page is ticked and that nothing is typed in or open as a dialog, writes the record, presses the entry's key, waits a short, bounded time for the site to send the change, loads the list's address again in the same visit (sent with `no-cache`), goes back to the page the row was on, and reads the ids of that page's rows. It clicks nothing but the older-items button and tick boxes and presses only the entry's two keys and `Enter` and `Escape` inside the menu. The one text it ever types is a label's name, into the menu's own field. The agent gives no selector, key, position or address. The yes covers a mail the agent names, not each one.

The agent can call it 10 times each time it is asked, and a call that reached the page counts. Through one sign-in, at most 50 moves are made in any 24 hours, counted from the record and shared by the sign-in's readers; removing the sign-in resets it. A number never works again after its key was pressed, proved or not, and any key pressed and not proved ends the run's moves. The agent is told, when it has finished, to list in its reply every mail it moved, each with its move number, and every one it could not move.

What the harness proves: in a fresh look at the list, the mail's id is gone and no other id is missing. The order of the rows is not checked, and ids that are new are not a finding. The one exception is the last rows of a full page, up to three, that new mail pushed off it: they are not counted as missing when at least as many ids are new. The wait ends a short time after the row's key leaves the page and in any case 10 seconds after the key; the page's own requests are not read, so a site that sends its change later than that is cut off by the second load and reads as not kept. If the id is still there the move was not kept (`still`, its own word in the record); if a different mail is missing too, or the list cannot be read again, it is not proved. It does not prove that the key archived and did not delete, since nothing in the harness can tell, or that the mail was not deleted or filed elsewhere, or that a page that shows its own local state did not fake the load. **The harness does not know what a key does**: a key that deletes is pressed as a key that archives is. A move is two such loads: the list is loaded again after the key. Look in the list once by hand to see the same thing the harness saw.

A site may need hosts to send a change that it does not need to show a list. When a move was not kept or not proved and the page was refused hosts, the reply, `localharness browser moves <name>` and `doctor` name them. `moves` prints the commands to remove the sign-in and sign in again and, below them, each host as `--contact=<host>` for you to add by hand (the names are the page's own; add only a host you recognise). Removing the sign-in removes every reader of it and its record of moves, so put back first any mail you want back. Once the page has these hosts it may ask for more, so this may take more than one round. The harness never adds a host itself.

**The record** is `moves.jsonl` in the sign-in's folder, mode 0600: one line for each key pressed, written right before the key and closed afterwards, holding the number, time, reader, place, the key pressed, the site's id of the conversation, the list's address and page, and the result. It holds no text of a mail. The last 200 are kept. A record that is there and cannot be read stops every move and is never written over. `localharness browser moves <name>` prints the last 20 (`--limit`, `--agent`), newest first, with the key and whether a fresh look at the list showed the mail gone, and no id or address; at 50 counted moves it says when the next can be made.

When a move stops before its key, the agent is told only that the row could not be selected alone; the cause goes to the event, the audit entry and `localharness doctor`, which prints `the last move stopped before its key: ...` and what to check. The eight causes:

| Cause | What it means | What to check |
|---|---|---|
| `address` | `the page was not one of your entry's list addresses` | `compare your entry's lists, with any # part the site adds once the list has loaded, against the address bar` |
| `state` | `the page was not clear: something was ticked, typed in or open as a dialog, or its state could not be read` | `nothing in your entry is wrong; close or untick it and try again` |
| `box` | `no single tick box was found in the row, or its tick did not show` | `read the row's tick box in the developer tools: it needs role checkbox and an aria-checked that a click sets` |
| `id` | `no one id was read from the row: no element has id_attr "{id_attr}", its elements carry different values, or the value does not fit` | `compare id_attr with an attribute of the row in the developer tools` |
| `menu` | `the menu's field did not take focus after the key "{menu_key}"` | `check menu_key, and that the site's keyboard shortcuts are on` |
| `entry` | `the menu showed no one highlighted entry named {place}` | `check that the menu shows exactly one entry equal to the label's name and highlights it, and your entry's back_entry and not_places` |
| `record` | `the record of moves could not be written` | `check that moves.jsonl in the sign-in's folder can be read and written by you` |
| `view` | `the site did not show the view your entry names` | `compare archive_view and label_view with the address bar of the place's view` |

`menu` and `entry` belong to a label's move, and `view` to `put-back` alone; `doctor` prints the other six. `{id_attr}`, `{menu_key}` and `{place}` are filled in from your entry.

**A label.** The harness ticks the row, presses `menu_key`, waits until the menu's own field has focus (the focused element inside the menu's box with the role `textbox`, `searchbox` or `combobox`, or a plain `input` of type text or search that is neither disabled nor read-only, with or without a role), and inserts the place's name there as text (no key event carries a letter of it). It presses `Enter` only when exactly one entry of the menu equals the place's name and that entry is the highlighted one, and the selection is still that row alone; otherwise it presses `Escape` and nothing is moved. When the menu's field names an `aria-activedescendant`, that entry is the highlighted one and an entry merely marked applied does not count. No entry is ever created: with `Tax` and `Tax 2019` it moves to `Tax` only when the menu highlights `Tax`. A name with any mark but `. _ -` and a space (`Taxes/2019`, `R&D`, `Kids (school)`, `Bills: 2019`, `Scrap?`) cannot be a place: rename the label on the site.

**Put back.** `localharness browser moves <name>` marks a move that was put back and names the newest proved one that was not. `localharness browser put-back <name> [<number>] [--agent <agent>]` needs a terminal and asks nothing more. It loads the first page of the view your entry names for the place the mail was moved to (the first page of the list, enough for recent mail), checks the address's fragment is the one it built (a veto only: the id is the bound), finds the row whose `id_attr` holds the recorded id exactly once, ticks it, and moves it back with the entry's `back_entry`, then loads the list's address again in a fresh look and says it is back only when the mail's id is in that page. It reaches recent mail only, one that is still on the first page of that view. A second put-back of the same move is refused, since the mail may have been moved again by hand. It records that a move was put back only when the move was proved. With no view for the place in your entry it says so and does nothing. `move --off` does not stop it. The model cannot run it.

If a move was not proved, nothing may have happened (the site's keyboard shortcuts may be off), or another mail may have left your list: compare it with the one the agent read and look in the archive and the bin. A conversation moved to the archive may come back with a reply, and it may or may not be marked read; that is measured on your account, not shown by a test.

It has been tested on an invented page in a real browser, with its own tick boxes and keys. Nothing was run against a real site.

#### Measure before you give a reader the place

Do these in order, on mails you name. The first six change nothing in your account; the last four write and each is put back.

1. Read the site's help: whether keyboard shortcuts are on by default, the key that archives, the key that opens the move menu, which row the archive key acts on when the cursor is on another row, and whether moving to a label takes the mail out of the list.
2. On the list page, in the developer tools, count only. For each row: elements with role checkbox and whether each has `aria-checked`. Which attribute names the conversation, on how many elements of a row, whether they carry one value, and whether the ids differ and are 8 to 40 lower-case letters and digits. What has focus and whether a dialog is open after the load. Whether `document.hasFocus()` is true. Any checkbox outside a row. The page language.
3. Load the archive's view address and a label's (one with a space, one with a non-ASCII letter). Does each list, show the row's id exactly once, and which address and fragment does it show?
4. Click the older-items button once and twice. Note the address, the rows, that nothing is ticked or typed in, and whether the tick box and id attribute are the same on a later page.
5. With the harness, tick one row you name. Check that exactly one box is ticked, then the address, the focus, the unread marks and counts, and the row's text before and after.
6. Press the menu key and read the menu without choosing. Note its role, its entries' role and whether its field has focus. Note which attribute marks the highlighted entry, and which marker follows the keyboard when an entry is marked applied. Note the texts of the entries that create or manage labels. Type a label's name and note which entry is highlighted. Then press `Escape`.
7. Write 1: archive one unread conversation of several messages, with the cursor first on another row. Note whether the whole conversation left, whether it stayed unread, which write requests followed and when they finished, and how long after the key a fresh load shows it gone. Send a test mail to the account just before the key, to see the rows when new mail arrives. Then load the list in a fresh load and look for the conversation: the harness's proof is that look, so see it once by hand.
8. Write 2: put it back from the archive's view. Is it in the list in a fresh load, and is it still unread?
9. Write 3: move the same conversation to one label you name. Did it leave the list, and does it have the label?
10. Write 4: put it back from that label's view. Did the label stay? If it did, or if the menu does not highlight exactly the entry you typed, do not list labels.

If the site's shortcuts are off, turn them on first and back after.

### Reading further pages of a list

`account_read` takes `next_page=true` for a reader you allowed with `localharness browser expand`, on a host that has an entry in your machine-level config (see the entry paragraph above). It gives the page after the one the agent last read at that address, from its top, with its rows numbered like the first, so `expand_email` can open a row of any page it was shown. `start_index` is ignored with it. Without an entry the agent is told `There is no entry for <host> in the machine's config that this session has, so the harness does not know which control turns its pages. Entries are read when a session starts. This does not say the list ends. Do not retry; tell the person.`

The harness finds the one button the entry names (its role and exact name, once, outside any row, form, link or dialog, with nothing ticked or typed in), clicks it, and proves the page by its rows. Each call starts a fresh visit, so page k is reached by k−1 clicks in that visit; the agent gives no address, key or position. The agent can ask five times each time it is asked, and the harness clicks a list's button at most 50 times in all. A call that ran out of time gives its turn back, and keeps its clicks spent only if it clicked. A call that clicked nothing but got past the visit returns its clicks and keeps its turn.

What the agent is told when there is no page to give falls in three groups. A one-page list also reads as "check the entry": the harness cannot tell it from an entry that does not match.

| What it means | What the agent is told | What you do |
|---|---|---|
| The list may end, or the control does not turn it | The control worked earlier and is now gone or switched off ("probably the last page"); or the page showed no rows that open, or rows already read ("the list may end here or the entry's control does not turn this list") | Nothing is wrong; if it is not the end, check the entry |
| The harness could not turn the page | It ran out of time before a different page showed; the page left the list's address or the click tried to open another document; the control was not found exactly once outside a row, form, link and dialog, or something is ticked or typed in; or the 50 clicks are used. Each says not to retry and to tell you | Look at the site and the page |
| Check the entry | The harness found no usable control with that name and has not seen it work ("it cannot tell whether the list ends") | Compare the entry's name with the button, in your account's language |

Rows that carry a changing line, such as an age, get a new identity each time they are read, so a page shifted by new mail can be taken for a new page and its rows get second numbers; the harness cannot tell these from real rows.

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
- A moved mail can be hidden from the list: text on a page can ask for it, to any place you listed. The site's own limit on requests is not known. With conversation view off a row is one message. A reply may bring an archived conversation back. The harness does not know what a key does: if the entry, or a key you remapped, names a key that deletes, that is what is pressed.
- Untested live use (`navigator.webdriver`).

## What it does not do

- No signed-in browsing through `browser_fetch` or the session tools: no cookies or storage survive a browser session, and within one session cookies persist. Each `browser_fetch` still gets a fresh context that is closed after it. Reading your own account's pages is `account_read` (above), whose agent holds none of these tools.
- Clicking and typing are in. Signing in (password fields are refused), posting forms (a POST navigation is refused and the page stays as it was), downloads and uploads are out.
- No screenshots.
- No plain-http pages: `browser_fetch` opens https only, and `web_fetch` reads http pages.
- Search in the browser is `browser_search` alone, which reads Bing's results page and keeps no cookie; `web_search` is unchanged. `browser_search` is offered only with this plugin on and `LOCALHARNESS_SEARXNG_URL` unset; the Microsoft Services Agreement says not to circumvent restrictions on its services and limits Bing materials to your noncommercial, personal use, and Bing's `robots.txt` disallows `/search` to unnamed automated agents.
- No anti-bot stealth: its user agent is Chromium's own, which says HeadlessChrome, with LocalHarness and its version appended, so a site that refuses headless browsers refuses this one.
- No `localhost`: a browser session reaches public https pages only. No driving your own app under test; a config child with `bash_exec` does that.
- No reaching a private service (see the next section).

## What it reaches

Public addresses only, by the same rule as `web_fetch`, applied to every request the page makes: the page, each redirect, every script, image request, `fetch` and WebSocket leaves through a proxy the plugin runs on `127.0.0.1` for the life of the browser, with a user name and password made new at every launch. The proxy accepts only `CONNECT`, judges each one by the public-address rule and connects to the address it checked, never a fresh lookup. QUIC is off, WebRTC may not send UDP outside the proxy, and Chromium writes no crash dumps.

Every launch checks this before any page: a navigation to a loopback port must be refused by the proxy while a listener on that port sees nothing, and Chromium's command line must carry the proxy and the flags. A launch that fails the check keeps `browser_fetch` off, with "reach check failed" in `doctor`.

Images, media and fonts are not downloaded. A navigation waits for the page's `load` event and half a second more, at most 30 seconds; a sign-in's read goes on once the page's content is there, after at most 8 seconds for the load event, and reads what stands then (a page that draws its content later is read as it stood). The page's text is cut inside the browser to 4,000,000 characters by default (`web_fetch`'s download budget, counted as the page's own string length counts characters) before it reaches the harness. At most two `browser_fetch` pages load at once (a third waits), plus one browser session at a time; a second agent that asks for a session is told to use `browser_fetch`. A session is released when its agent finishes, and one untouched for 600 seconds is closed (not a setting). Typed `text` is at most 256 characters and a `url` at most 2048.

`org.web_fetch_allow_private` is `web_fetch`'s alone. One GET with no origin can reach a service you named, but a page has an origin and runs code, so honouring the allowlist would let a public page rebind its own name to that service after loading, read its answers as same-origin and send it POSTs. Reading a private service stays `web_fetch`'s job.

See [SECURITY.md, What a web fetch may reach](../../SECURITY.md#what-a-web-fetch-may-reach).

## Not there yet

- The terminal prints `browser_fetch`, `browser_search` and the four session tools as their own tool lines rather than in the `web_search · web_fetch` counter, and in `--verbose` gives its result no "web results — UNTRUSTED" close note (the result still opens with the untrusted banner the model reads).
- A `browser_fetch`, `browser_search` or session-tool result takes the context store's generic large-result path, which evicts later than the early web-result eviction at half the window.
- The bench's ask-rate replay counts `browser_fetch` as an undeclared family.
- A config child that names the prefixed `plugin:browser.browser_fetch` keeps a copy not bound to its own store, so name it `browser_fetch`; the prefixed `plugin:browser.browser_open` copy answers with a line that the session needs an agent of its own, so name it `browser_open`.

## More

- [localharness.dev/plugins/browser](https://localharness.dev/plugins/browser/)
- [SECURITY.md, What a web fetch may reach](../../SECURITY.md#what-a-web-fetch-may-reach)
- [README, the bundled plugins](../../README.md#plugins)
- [Write your own plugin](../../examples/plugin-template/README.md)
