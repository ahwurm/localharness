# Changelog

All notable changes to LocalHarness are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to
[Semantic Versioning](https://semver.org/) (pre-1.0: interfaces may change).

## [Unreleased]

### Added
- **Ask for a file or a report, and the agent exports it** — one call, `export`, stores a copy of the file's own bytes and gets it to you: the terminal prints where the copy is, the phone shows a download link (a picture shows in the chat), and Discord gets the file. It takes .png, .jpg, .jpeg, .webp, .txt, .csv, and .md files of up to 64 MB inside the project folder, and refuses a secret file, text that holds a value the harness masks, and the harness's own files. `auto` runs it unasked, `guarded` asks, and `read-only` refuses it; `tools.deny: [export]` in an agent's file takes it away. See [Exported files](docs/artifacts.md) (discussion #162).
- **An editor or a bridge on ACP gets a link to a file the agent exports** — the call's result carries a resource link, a portable runtime result reference, with the file's name, type, size, and sha256, or one sentence that says why the file could not be delivered; a picture a tool makes comes the same way. [Bridges and front ends](docs/bridges.md) is the page for a bridge or a front end of your own.
- **For plugin authors, the name `export` is taken and an artifact's `kind` may be `file`** — a plugin with a tool named `export` is off, with a line saying why, until the tool is renamed, and the session starts; the tag of a stored text, CSV, or Markdown file has the kind `file`, where `image` was the only kind.

### Changed
- **On the phone, the Pictures button no longer waits for a session** — it shows in every chat that is not private or incognito; image-plugin pictures appear once a session with the plugin has started.
- **The phone is sent only files that were checked** — a stored picture or text file is read once, held to its type, the 64 MB cap and its digest, and those bytes are what the phone gets; the gallery leaves out a file that fails a check without a word, and a refused request for one picture is answered with one sentence that names the artifact and the reason.
- **A picture that does not load in the phone's gallery says so** — one sentence with the artifact's id takes the place of the broken image, and an empty gallery reads "no pictures to show".
- **A long approval card on Discord is no longer written to disk first** — it is sent as a text file straight from memory, so no copy waits under `artifacts/`.
- **When a file cannot be delivered on Discord, one line says so and why** — it names the artifact and the reason, or the size of an upload that failed, and never a path on your machine; the copy stays there, under `artifacts/`. What is uploaded is the bytes that were checked.
- **The agent's own write tools can no longer change or delete a stored picture or file** — `write`, `edit` and a shell write, delete, move or link the gate reads under `.localharness/artifacts/` in a project, or under `~/.localharness/artifacts/`, are refused in every mode. You can still delete files there by hand; a script, an interpreter and a path the gate cannot resolve (a wildcard) are not covered.
- **A stored picture or file is readable by your account only** — it is written with owner-only access, in folders that are owner-only too. A plugin's artifact that is over 64 MB, of a type the harness does not know, or bound for an artifact folder that is a link is refused before anything is written.
- **A picture or file a tool made is one stub in the conversation** — the harness writes it from what was stored: the id, type, size, digest, time and path, and for a text file its line count and its first and last words, then the tool's own words as one line of at most 240 characters. For plugin authors: store the file with `write_artifact` during the call; an `artifact` in a result's metadata is no longer read.
- **The agent is still told about an evicted result or a made picture after a compaction** — the `[out of view: ...]` line at the end of a request used to list only the evicted results whose stub was still in the conversation. It now lists every result evicted since the session started or was cleared, and each picture or file a tool made once its result has left the window, with its path.
- **An agent is told which pictures and files its helper made** — also when the helper was stopped, or was a helper of a helper: each one's id, type and size, and its path unless the tool that stored it brings in outside content.
- **A reloaded chat on the phone shows its pictures again** — a finished turn's pictures are drawn after a reload and in an ended chat, a helper's too, and a picture that does not load says so in one sentence.
- **The terminal prints where a picture or file a tool made is stored** — one line with the whole path under the result, once the stored copy was checked; a copy that was replaced or removed is said instead.
- **A loaded document's result says what the document is** — `load_document` also gives its type, size, line count, time and path, and its first and last words, unless the file is on the secret list. Once that result has left the window, the document is listed with the other things out of view. The result quotes the document, so it now counts as untrusted; the loaded text keeps its own origin.
- **A big file the agent read earlier becomes a stub** — past the newest three big results it is a stub, also while the window is under half full: the lines that were read, the file's type, size, line count, time and path, and the first and last words. What was read comes back with one call. While the window is under half full, a file read again the same way stays whole.
- **A big text the agent wrote no longer travels whole in every request** — past the newest three, the text of an earlier `write` or `edit` is the same kind of stub in the requests that follow, and the conversation's history keeps the text. The whole text comes back with one call. A stub the agent copies into a tool's argument is refused, so it never takes the place of the text in a file.
- **The list `chunk` returns reads as a table of contents** — each piece of a big text is listed with its first line, cut at 80 characters, so the agent can open the piece it needs. The list quotes the text it is about, so it now counts as untrusted; the pieces keep the origin of the text they were cut from.
- **For plugin authors, the list of artifact types is now `TYPES`** — `ARTIFACT_MIMES`, the three picture types a plugin could import from `localharness.core.events`, is replaced by `TYPES`, which also lists the plain text, CSV and Markdown types and gives each type its kind and suffix.
- **A plugin named `core` is refused** — that is the harness's own name on what it stores, so no plugin's files can pass as the harness's; rename the plugin.

### Fixed
- **A protected file named in other letters no longer gets past the permission gate** — on a Mac `~/.SSH/authorized_keys`, `.GIT/hooks/pre-commit` and `.LocalHarness/artifacts/` are the same files as the lower-case names, and a write, a delete or a move that used such a spelling could pass unasked; on Windows that held for some names that did not exist yet. The gate now refuses or asks as it does for the usual name, `.ENV` is masked like `.env`, and a page read from `.LocalHarness/downloads/` counts as text from the web. An accent typed as two characters no longer gets past the protected paths, the secret-file list or the downloads folder either, with one exception: when the path to your config folder has an accent typed the other way, its `browser/`, and its `config.yaml` and `overrides.yaml` if the folder is not called `.localharness`, are still asked about instead of refused, and allowed in `unattended`. Linux does the same, though such a name is a separate file there: a write under `.Agents/Skills/` now asks, and a file you call `SERVER.KEY` is masked, cannot be exported and is asked about in `guarded`. On a Mac, and likely on Windows, a program named in capitals (`CP`) is still not recognised. Reading a downloads folder named in other letters now marks the agent as having read text from the web, and once an agent is marked a stored "never" on inline code or on a script it wrote is asked about again, as it already was after the usual spelling.

## [0.42.0] — 2027-01-01

A second search route: with the browser plugin on, the researcher and the verifier can also search Bing through the headless browser, so search does not rest on one route. `web_search` is unchanged.

### Added
- **With the browser plugin on, search does not rest on one route** — the web researcher and the search verifier also have `browser_search`, which reads Bing in the headless browser (about 10 to 15 s). `web_search` is unchanged.

### Known limitations
- **A default install still depends on `ddgs` alone:** the tool exists only with the browser plugin on.
- **It is not offered while `LOCALHARNESS_SEARXNG_URL` is set.**
- **It is slower:** a search takes about 10 to 15 s, against about 2 s for `web_search`.
- **Bing never says that nothing matched** and can list unrelated results; on one technical query of ten it gave general pages where `web_search` answered on topic.
- **Searches run one at a time:** a second search waits its turn.
- **It was checked on one network on one day, on Linux:** Bing may refuse tomorrow what it answers today.
- **No other search site is read.**
- **The known limitations of 0.41.4 stand.**

## [0.41.4] — 2026-12-31

Two fixes for a local model server that is still loading a model: a token count now waits for it where it ended the turn, and the context budget is no longer fitted to a model that is still warming up.

### Fixed
- **A short model load no longer ends a turn** — a token count waited 10 seconds for `/tokenize`, and at the terminal the turn ended after two tries with "it may have been stopped; restart it" while the server was up. On a local endpoint a count now waits 30 seconds a try and 90 in all. If no answer comes and someone is at the terminal, the turn ends and says the server accepted the request and did not answer, and is probably still loading. With nobody there the turn keeps asking, as before. A start that meets the same silence says so and exits, where a server of an unknown type used to start on approximate counting; a `/model` says so and keeps counting with the previous model. A remote endpoint is as before (#214, reported by @carlos1112-afk).
- **The context budget is no longer fitted to a model that is still warming up** — when a server at a local address, set up as vLLM or of unknown type, lists the model with `loaded: false`, the window probe waits up to 15 seconds for it (#214, reported by @carlos1112-afk).

### Known limitations
- **While a count waits, the terminal and the phone do not respond:** Esc, the status line and the phone's cancel do nothing for as long as the load lasts, at most 90 seconds for one count, and no line says that the harness is waiting. A server that answers every count slowly holds them for longer.
- **With nobody at the machine a turn keeps asking** for up to about 78 minutes or its time limit, where it gave up after about eight minutes before.
- **A model still listed with `loaded: false` after the 15 seconds is read as before,** and the window is not read again in that session.
- **A model server at a LAN address keeps the 10 seconds** and still says it may have been stopped.
- **After a `/model` whose token count got no answer, `/model` on the same model does not try again:** switch to another model and back, or restart.
- **The window fix is unproven on the reporter's server.**
- **The known limitations of 0.41.3 stand.**

## [0.41.3] — 2026-12-28

Two fixes for Windows, where the permission gate and the file tools now read a path the way Git's bash and Windows open it, and one for macOS, where a stop that lands while the server process is in an exec is no longer refused.

### Fixed
- **On Windows the permission gate reads Git Bash paths as the folders they name** — it read `/c/Users/…` as `C:\c\Users\…`, a folder that does not exist, so a rule written for the real folder did not match a command that named it the Git Bash way. On Windows the permission gate now reads `/c/…` and `/proc/cygdrive/c/…` as drive C, `/tmp` as the temp folder, and a shell command's `~` as Git Bash's home (`$HOME` too, in the config-file rule). The file tools read the same spellings. Other Git Bash folders are not translated; see docs/platforms/windows.md (#209).
- **On Windows a stream name or a device path no longer reaches a file the gate judged under another name** — on Windows the file tools refuse a path with a stream name (`config.yaml::$DATA`) or a device path (`\\?\C:\…`, `//?/C:/…`), the permission gate refuses a write or an edit to one in every mode, a shell command's word that names a path through a device prefix is asked about, in auto too, and a folder a shell command changes into through one is read as the plain folder; see docs/platforms/windows.md (#211).
- **A stop or `/model` switch on a Mac that lands while the server process is in an exec is no longer refused** — on a Mac a process younger than about a second whose command line cannot be read yet, because it is in the middle of an exec, is read again instead of being refused as not a harness launch. A command line that never comes back, or a changed start time or user, is still a refusal. A refusal with no process record now shows its reason in place of `(?)`, on Linux too (#212).

### Known limitations
- **Other Git Bash folders are not translated:** `/etc`, `/usr`, `/home`, `/cygdrive/…` and `/mnt/…` are read as folders at the root of the current drive, not as the folders Git's bash means.
- **A command that sets `HOME` itself is not followed;** the gate reads `~` and `$HOME` from the harness's own environment.
- **Other programs, such as PowerShell, cmd or an interpreter, can still write through a stream name or a device path;** they run code, and the gate does not read what code does.
- **Administrative shares such as `//localhost/c$/…`, also when written as `//?/UNC/localhost/c$/…`, are not read as the drive they name.**
- **Five more Windows limitations are now documented** in docs/platforms/windows.md: saving pages and downloads, oversized MCP results, importing a running model server during `init`, the `serve` unit body, and concurrent updates to the project records (#210).
- **The Windows fixes were tested on GitHub's Windows runners and by a replay script on one Windows 11 machine,** not in a real Windows console session with a real model.
- **The Mac stop fix was measured on GitHub's macOS runner with Homebrew's Python,** not with a python.org build, a real model server or a real Mac.
- **The known limitations of 0.41.2 stand.**

## [0.41.2] — 2026-12-28

One fix, for macOS.

### Fixed
- **A model server the harness started on a Mac can be stopped and switched** — the harness could start one but not stop it, or switch it with `/model`: it refused with `pidfile names pid … which is not a harness launch`, because the proof that the pidfile's process is its own launch came only from `/proc`, which macOS does not have. It now asks macOS for the same facts: the user, the exact arguments, the program, the start time and whether the process has ended. An answer that is missing or out of shape is still a refusal, and a pidfile an older version wrote on a Mac still stops its server (#199).

### Known limitations
- **On macOS the harness cannot tell which process or model file is behind a server that is already running;** it can use one by its address. That still needs `/proc`.
- **Stopping a model server on macOS was tested on GitHub's macOS runner, with Python processes standing in for a server,** not on a Mac with a real model server.
- **`cruncher_exec` has no memory limit on Windows.**
- **The phone server's inbound queue has no cap.**
- **`cruncher_exec` keeps its exception from the rule that code execution asks after untrusted input,** on purpose (the second point of #183).
- **The config-file rule reads what the gate already reads;** the routes SECURITY.md says bypass it still do.
- **The known limitations of 0.41.0 stand.**

## [0.41.1] — 2026-12-28

Fixes for the issues filed against 0.41.0 (#182 to #188), and two found while checking them on Windows.

### Fixed
- **Every command starts on Windows again** — from 0.38.0 to 0.41.0 every `localharness` command stopped with `ModuleNotFoundError: No module named 'pwd'` before doing anything. The import now sits in the one function that needs it, and a test imports every module with the POSIX-only ones taken away, so the same mistake fails on Linux too (#182, reported by @XORandom).
- **A tool's declared limits hold for every call** — the registry dropped the minimum, maximum and enum a tool's schema declares, so `write` with `mode="a"` replaced the file it was asked to add to and reported success, and `bash_exec` took a timeout of -1. A number outside its limits now moves to the nearest one and the result says so; a value outside an enum, or NaN, is refused. An MCP server still holds its own limits (#185, #188, reported by @siweina).
- **Cancelling a turn ends a running `cruncher_exec` cell** — only a timeout killed the cell; a cancelled turn left it running, and the harness could then not exit. Every way out of the call now ends the cell and whatever it started (#183, reported by @siweina).
- **A `cruncher_exec` cell's answer comes back as size-capped JSON instead of pickle** (#183, reported by @siweina).
- **`bash_exec` keeps the first 4 MiB of a command's output and says how much there was** — it held the whole output in memory. The command still runs to its end, and the model is passed far less than that, as before (#185, reported by @siweina).
- **A deny pattern can name an MCP tool with hyphens, capitals or dots** — an MCP tool is `<server>__<tool>` and keeps the server's spelling, but a deny pattern allowed only lower case. `Bash(...)` is still refused at load, and a pattern that cannot be read but got past the check now refuses every call and names itself, where it was skipped (#186, reported by @siweina).
- **At most 100 calls wait for approval** — past that a new one is refused, not queued, and the model is told why. An older one is never dropped (#188, reported by @siweina).
- **`read` and `load_document` take at most 50 MiB and refuse a pipe or a device without blocking on it,** and `load_document` no longer reads on the event loop. `glob` walks in a worker thread, stops after going through 200,000 matches and says so, and stops when its call is cancelled (#187, #188, reported by @siweina).
- **Phone push goes only to public addresses** — a push endpoint is checked when a phone subscribes and again at every send, as `web_fetch` checks a URL, and a refused address drops the subscription (#188, reported by @siweina).
- **The phone server bounds request bodies, log reads and clients** — a body is cut off at its limit while it arrives, a session log is read in blocks off the event loop, and the 33rd client gets a 503 while no existing one is dropped. A damaged `seq` is skipped, and a trashed chat never takes another one's name (#188, reported by @siweina).
- **A `cd` into the config folder does not get a removal past the config-file rule** — `cd <folder> && rm config.yaml` is refused as `rm <folder>/config.yaml` already was (#200).
- **A schedule can name a time zone on Windows** — every named zone, `UTC` included, was refused, because Windows has no time-zone data Python can read. `tzdata` is now a dependency on Windows only (#201).

### Removed
- **`python_exec`** — no shipped agent has offered it to a model since June, and only tests built it. Its timeout could not stop its thread, and it captured the whole harness's output while it ran. Its name stays in the deny patterns and the gate's lists, for a plugin that ships a tool called that (#184, reported by @siweina).

### Changed
- **The rule that code execution asks after untrusted input covers every code tool, a plugin's included, except `cruncher_exec`** — it named `python_exec` alone, so with that tool gone it would have covered nothing (#184).
- **A `cruncher_exec` cell no longer inherits the harness's environment,** only the marker that says an agent started it. A cell that read an environment variable set for the harness no longer finds it (#183).

### Known limitations
- **Stopping a model server from the harness does not work on macOS yet.** The fix is PR #199, for the next release.
- **`cruncher_exec` has no memory limit on Windows.**
- **The phone server's inbound queue has no cap.**
- **`cruncher_exec` keeps its exception from the rule that code execution asks after untrusted input,** on purpose (the second point of #183).
- **The config-file rule reads what the gate already reads;** the routes SECURITY.md says bypass it still do.
- **The known limitations of 0.41.0 stand.**

## [0.41.0] — 2026-12-23

### Added
- **Not usable yet: no site's keys are in this build, so `localharness browser move <name> --place ...` refuses every sign-in until your config's entry for its site holds a move part.** It lets a browser sign-in's agent move one mail at a time to places you list: after one question at a terminal that shows the keys and the menu's words, the reader gets `move_email(n, to)`: a number from a list it read and one of your places, archive or a label of yours. On a later page it first clicks the list's older-items button as many times as that page needs. The harness ticks that row, checks it alone is ticked, presses the entry's key, loads the list again and checks the mail is gone and no other is missing; it creates no label. It does not know what a key does on the site, so write the entry from your own measurement. It needs the site's keyboard shortcuts on. A move it cannot prove is reported and not repeated, and when the page was refused hosts it needs the reply and `moves` name them; at most 10 each time the agent is asked and 50 in any 24 hours through the sign-in; each is kept without text, with the key pressed; `localharness browser moves <name>` lists them and `put-back` puts a recent one back. `--off` takes it back with no terminal; `doctor` shows `moves to ...`. Tested on an invented page in a real browser. See docs/plugins/browser.md#moving-one-mail.
- **localharness browser move <name> --review** — each move of that reader waits for your approval on your Discord channel; nothing moves unless you approve that call there, and a session that cannot ask refuses it.
- **localharness browser move <name> --check** — one visit that ticks one mail, presses the entry's menu key, sees whether the menu opens and closes it, so you can tell whether the site's keyboard shortcuts are on before a reader moves anything; it chooses nothing, moves nothing and records no move.
- **A scheduled run can stay quiet: give a schedule entry `quiet: nothing` and a run whose whole reply is that word sends you nothing.** An hourly check then messages you only when it found something. The model is told, after your task, to reply with exactly that word when there is nothing to tell you; case, one pair of quotes and a closing `.`, `!` or `…` are ignored, anything more is sent, and so is a reply the review did not clear, a failed run, an error, a refusal and every question. `quiet` is part of what you approve, `on` shows what it means and `status` says whether the last run stayed quiet or was sent to you; each quiet run also leaves one line in the session's log.
- **Limits of a quiet run:** A run the model gets wrong is silent too, a run steered by text it read can make the calls its mode allows and still answer with the word, and an older release refuses a file that holds `quiet`.

### Changed
- **An agent's write at or below a browser sign-in's folder is refused in every mode, `unattended` included.** The folder `browser/` of your config folder (each sign-in's grants, its record of moves and its profile) is now held like `config.yaml` and `overrides.yaml`: the agent's write and edit tools and the shell writes the gate reads cannot change it, and nobody is asked; you change it with `localharness browser` at a terminal. Reading it stays allowed, the profile's cookies included, and `python_exec`, inline interpreters, a target named by a variable of the shell's and any route the gate does not read still bypass the rule. A target with `*`, `?`, `[`, `{` or `$` that could reach the folder is refused.
- **No approval card is shown for a call the run will not make.** With `--review` on, a `move_email` call that the harness would refuse anyway is refused with its reason and nobody is asked on your channel.

### Fixed
- **A sign-in or a reader that was not made says how its check read ended, and what to do next** — the page could not be loaded, the profile was still in use, the site sent the read to another page (a lapse), the read left the listed pages, or the site answered with an HTTP error. For a lapse: sign in until the page you want is on the screen, then close the window; for a profile in use: close any other window of this sign-in and run the same command again. It names no page text.
- **A sign-in's read no longer needs the page's load event, so a site whose page holds that event back can be signed in to and read** — the read goes on once the page's content is there, after at most 8 seconds for the load event. Before, a new sign-in of such a site ended "Sign-in not made" with no reason.

### Known limitations
- **This repository's tests exercise only their own invented pages** (the keys, the menu, the check, the fresh look and the approval card), so they do not show how a real site behaves. No site's keys are in the build: write the entry's move part from the site's own help page.
- **A site may need hosts to send a change that it does not need to show a list.** A move then ends "not kept"; `localharness browser moves <name>` names the hosts the page was refused, and the sign-in is made again with the ones you recognise. It can take more than one round.
- **The move needs the site's keyboard shortcuts on.** `--check` tries the menu key only.
- **A move to a label and `put-back` work only where the site's move menu opens for the ticked row in that view and shows exactly one entry equal to the typed name.** On a site that offers a button of its own there instead, they stop and nothing is moved; put the mail back by hand.
- **`put-back` looks at the first page of the place:** recent mail only.
- **A move is slower than a read,** since the list is loaded twice. A sign-in's read waits at most 8 seconds for a page's load event; a page that draws its content later than that is read as it stood.
- **With `--review` on, a reader's move runs only in a session whose Discord channel can reach you;** any other session refuses it. The card waits 30 minutes unless `permissions.ask.timeout_s` is set, and after a refusal or an unanswered card no more are asked in that run.
- **A quiet scheduled run is silent also when the model judged wrongly,** and a run steered by text it read can make the calls its mode allows and still stay quiet; `status` and the session's log show that it ran. It is kept quiet on the Discord channel only.
- **The sign-in folder rule reads what the gate already reads;** the routes SECURITY.md lists as not read are not closed by it.
- **The known limitations of 0.40.1 and 0.40.0 stand:** a site that changes its fragment on a turn is stopped at its first turn; an entry written for 0.40.0 on a site whose list address has a fragment has to be given the `#` part by hand; one display language for each entry; a list whose control adds rows never proves a turn; a row whose text changes between two reads can make a repeated page look new.

## [0.40.1] — 2026-12-21

### Fixed
- **The page turn of 0.40.0 did not work on a site whose list address carries a # fragment after the list loads** — it stopped before its first click. An entry's list address may now end in that fragment, and the click and its proof still need the page's address to be exactly the entry's. If your page turn stopped before its first click, add the # part the address bar shows after the list loads to the entry's list address.

### Known limitations
- **Only the tests' own invented pages have been exercised,** so other sites' behaviour is unknown. A site that changes its fragment on a turn is stopped at its first turn, as before.
- **An entry written for 0.40.0 on a site whose list address has a fragment has to be given the `#` part by hand.** The reader's reply says so when a turn finds the page at no listed address; `doctor` does not.
- **The known limitations of 0.40.0 stand:** one display language for each entry; a list whose control adds rows never proves a turn; a row whose text changes between two reads can make a repeated page look new.

## [0.40.0] — 2026-12-21

### Added
- **`account_read` takes `next_page` for a reader you let open rows** — the harness turns the page by clicking the one control that an entry in your machine-level config names for that site's older items, once for each page back, in a fresh visit each time, and returns that page's rows numbered like the first. At most five further pages and 50 clicks each time the agent is asked. The agent gives no selector, key or address, only "next". A click that opens a window, leaves the list or asks for another document is stopped and returns nothing. Until you add an entry, nothing turns a page and the agent is told there is no entry.
- **`browser.site_entries`** — machine-level only: for a site's host, which addresses are a list and the button, by its exact name, that shows its older items. The harness ships no site's entry. Entries are read when a session starts; a mistake in one turns the browser plugin off until it is fixed, `localharness doctor` shows one row for each entry, and `browser expand` says when your config has no entry for a reader's hosts.

### Changed
- **A reader you already let open rows (`localharness browser expand`) can now also read further pages of a list where your config has an entry for its host** — the question says so, and `--off` takes both away.

### Fixed
- **`pydantic-core` is declared as a dependency** — the entry's validation imports it, and it was already installed with `pydantic`.

### Known limitations
- **No real site was tried.** Nothing here was run against a real mailbox or any real site: which control turns a real list's page, whether its page loads under the visit's host rules, and whether turning changes anything in an account are all unmeasured. The harness ships no site's entry for that reason. The click was run in a real browser against the tests' own invented pages only.
- **One display language for each entry** — a control's name is read in the account's language, so an entry written for one language matches nothing in another.
- **A list whose control adds rows to the page, where it does not replace them, never proves a turn** — each call ends as "ran out of time".
- **A row whose text changes between two reads (an age, a counter) can make a repeated page look new.**

## [0.39.0] — 2026-12-20

### Added
- **A scheduled run that finds no model server tells you** — one fixed line in your direct messages when a due run first finds none, once for each outage and never on a retry; `start --channel discord --autostart on` warns, when an agent's schedule is approved, the model server is on this machine, model autostart is off and nothing answers.
- **`localharness browser apparmor` prints the AppArmor profile your sign-in browser needs and two commands that install it** — one command to a line, no heredoc to paste; it installs nothing and runs no `sudo`. It says when no profile is needed or a profile for that browser is already in /etc/apparmor.d/, and never offers to replace one. The `login` line that says the browser cannot start sandboxed now names it, also on a first sign-in.
- **`localharness model --status` says whether a model is served and by what** — the configured endpoint, the default ports and what autostart is doing, ending in a `served:` line, in one command that changes nothing and exits 1 when no model is served.

### Fixed
- **Start-up no longer warns that the `agent` tool is unknown** — an agent whose file lists `agent` or `task` in `tools.add` got `contains unknown tool` while the window was counted, before those tools were registered; a tool that does not exist still warns.
- **A long reply keeps its code blocks whole** — when Discord's 2000-character limit cuts a reply inside a code block, the block is closed at the end of one message and opened again, with its language, at the start of the next.

### Known limitations
- **Nothing was run on a real Discord server** — the owner line for a missing model server and the cut of a long code block were tested against the stand-in for the Discord library only.
- **The profile `browser apparmor` prints was not installed or loaded by any test**, and the command was not run on a machine that needs a profile and has none, on a machine without AppArmor, or outside Linux.
- **`model --status` was not run against a configured endpoint that answers, an endpoint that needs a key, or a machine with an autostart unit**, and the warning at `--autostart on` was not run against a real model server or a real unit.

## [0.38.0] — 2026-12-20

### Added
- **An agent can have several schedules** — `schedule` is one mapping as before or a list of up to 6, each with its own cron, zone and task. Each entry is approved by itself: `--autostart on` shows every entry and asks once, changing one entry waits for approval of that entry alone and the others keep running, and `--autostart status` shows each with its next and last run. A missed time runs once for each entry, the oldest first, one after the other. A schedule you approved before keeps running with no new question.
- **`localharness plugins pair dispatch` adds your Discord account to the allow list** — no Developer Mode and no user ID to copy. Run it yourself at a terminal: it logs in with the stored token and shows the handle, id and name of the account Discord lists as the bot's owner; you say yes or no (answer no if the account is not you). When it is a team's bot, or you say no, it shows a one-time code instead and waits up to 5 minutes for a direct message that holds it (every other message is ignored and never shown). It says that allowing an account lets it drive the agent as you can at this terminal, only appends to `dispatch.discord.allow` on this machine, never shows the token and is refused when the harness's own agent runs it. It prints an invite link only for a bot that is in no server. `plugins enable dispatch` no longer asks for a user ID, and the not-configured lines name this command.
- **`localharness init --plan` prints what this machine can run and changes nothing** — the OS, the GPU, its memory, the reference row and what is missing, as `key: value` lines ending in a `result:` line, with exit 0 when a model runs here and 1 when it does not; no file is written, no server is started and nothing is downloaded; a machine with no GPU, or too little GPU memory, is now told so instead of being offered the 8 GB row, by `localharness init` at a terminal as well.
- **`localharness doctor --json` prints the same checks as JSON with the same exit code**, and `--wait SECONDS` waits for a model server that has just been started.
- **`localharness runtime install llamacpp` fetches a pinned llama.cpp build that uses your GPU into the config folder, checks it, and installs nothing where no such build exists**; `localharness init` at a terminal offers it in the same question as the model, and `runtime install` points an earlier install's `server.binary` at the new build.
- **`localharness init --no-input --accept-offer` fetches the model of your reference row, checked against its pinned size and sha256.**
- **`localharness model --autostart on --yes` arms autostart with no terminal and asks nothing** (`--autostart off --yes` removes it the same way); it confirms nothing, so it arms only a llama.cpp record your machine already holds, on the build `runtime install` put in the config folder, in the default config folder, with a fixed `PATH` (a vLLM record is armed on a terminal); it now also checks that the binary and the model file are there before it arms anything.
- **`docs/runtimes/llamacpp.md` no longer says there is no PATH fallback where `init` and `start` record one**, and `localharness start --help` says that `--no-input` with no config exits 78. `docs/unattended-setup.md` is the six commands that set localharness up with nobody at the terminal, what each prints and exits with, and the shape of `doctor --json`.

### Changed
- **The Mac mini reference row runs on llama.cpp** — it offers the 9B Qwen3.8 distill GGUF (`Q4_K_M`, 5.8 GB) with a pinned revision and checksum, where it offered an MLX build that needed vllm-metal. On a Mac with llama.cpp installed it is the row `init` picks.

### Fixed
- **`localharness doctor` no longer prints the user name and password of an endpoint URL in the config.**

### Known limitations
- **`runtime install llamacpp` and `init --no-input --accept-offer` were run for real only on Linux with an NVIDIA GPU** — the llama.cpp builds for macOS, AMD and arm64, and Windows, were not run, and the model download of `--accept-offer` was not run on a real machine.
- **`model --autostart on --yes` was not armed on a real machine**, and the six commands of `docs/unattended-setup.md` were not run on a clean machine or in a container.
- **pairing, two scheduled messages from two entries and the dispatch page's live checklist were not tried on a real Discord server.**

## [0.37.0] — 2026-12-20

### Added
- **`localharness browser login <name> --site <host/path> --agent <agent>` lets one agent read pages of an account as you** — you sign in once in a plain browser window on your own machine, and the agent you name can then read pages at or under the listed prefixes at any time, without asking, with nobody there. It reads through one tool, `account_read`, in a headless run of the same browser on a profile the harness keeps: a plain `https` address in, the page's text out, and no click, typing, upload or download. The browser connects only to the listed hosts (`--contact <host>` adds one a page needs for its own scripts). The agent holds that tool and nothing else, only the root can delegate to it, its file is read from your machine-level config only, and what it returns reaches the root marked untrusted. Only the command makes such a grant, and `localharness browser forget <name>` removes it. A sign-in can have up to eight such readers, each held to its own pages and hosts: `localharness browser login <name> --agent <another> --site <host/path>` adds one after a question at a terminal, opening the sign-in's window only when that site has not been opened there yet, and `localharness browser forget <name> --agent <agent>` removes one. A lapsed sign-in is renewed by `localharness browser login <name>` (on a sign-in that exists, an option left out is the one it has), and in a background session the owner gets one message per lapse. `doctor` shows one row per reader. It needs the browser plugin on, a screen for the one sign-in, and a full Chrome or Chromium: see [docs/plugins/browser.md](docs/plugins/browser.md#signed-in-reading), and `SECURITY.md` for what it guarantees and what it does not.
- **`--withhold "<line>"` on a browser sign-in keeps what you name out of what its agent reads** — one line in your words, such as `"sign-in codes, password reset links"`. Before `account_read` returns a page, the model the agent runs on is shown the page as numbered items (a row where the page marks rows, a line otherwise) and names the ones that hold any of it; the harness puts `[one item withheld]` in their place and returns the rest. When the answer cannot be used or does not come in time, the agent gets `account_read could not check this page before you saw it, so none of it is shown.` and nothing of the page. It is a model's judgment and misses: what keeps a code from leaving is still that the agent holds nothing that sends. `localharness browser withhold <name>` shows each reader's line, and with a line (an empty one for nothing, `--agent` to say which reader) changes it after one question at a terminal, with no new sign-in. `doctor` shows `withholding`, how many of how many items the last read withheld, and a warning when a page could not be checked. See [docs/plugins/browser.md](docs/plugins/browser.md#withholding-before-the-agent-reads).
- **`localharness browser expand <name>` lets a browser sign-in's agent open one row of a page it read** — after one question at a terminal, the reader gets a second tool, `expand_email(n)`. A page it reads comes back with `[n]` in front of each row that can be opened (a row with one link, no other row of the same text, not withheld). The agent names a number and nothing else: the harness loads the page again, finds that row, clicks its one link and returns the opened page's text under every limit of `account_read`, withholding included. It makes no other click and types nothing, and a click that leads to another page, a new window or a posted form returns nothing. In a list of mails the mail may then be marked read, and nothing is put back. The agent can call it 5 times each time it is asked, and is told to say which mails it opened. The site sees which rows are opened, and where an account returns read receipts without asking, so does each sender: keep it off such an account. `localharness browser expand <name> --off` takes it back with no terminal, and `doctor` shows `opens rows`. Tested on an invented page in a real browser; try it first on a mail you have already read. See [docs/plugins/browser.md](docs/plugins/browser.md#opening-one-mail).

## [0.36.0] — 2026-12-19

**An agent that lists only some tools is now refused a call to any other, in every mode: `Tool '…' exists but is not permitted for agent '…'`. List the tool in `tools.add` of the agent's file to keep the call.** An agent's `tools` list used to shape only what the model was shown; it now decides what runs, so a narrowed agent that reached `skill`, `task`, `memory_get`, `memory_search` or any other tool it did not list loses that call on upgrade. An agent file can also list the agents its `agent` tool may call, with `delegates`, and a project's file for one of your agents can only narrow your file's `tools` and `delegates`.

### Added
- **`delegates` in an agent file lists the agents its `agent` tool may call** — unset, the agent may call any agent, as before; a list allows only those names (`a-b` and `a_b` are one name); `[]` leaves the agent without the `agent` tool. Any other name is refused with `you may delegate only to …, not '<name>'`, and the tool's roster and its `Available:` lines name only the listed agents. The tool's description names the cruncher only when the agent may call it. A name on the list that no agent answers to is said at start, with the nearest one: `delegates: no agent named 'web-reserch' (did you mean web-researcher?)`. Only the agent a session starts reads the list, and a listed `web-researcher` still calls its own `search-verifier`. The list bounds names: where only a project has a file of that name, the project's file is what runs.

### Changed
- **A project's file for one of your agents can only narrow its `tools` and `delegates`** — it still replaces your file of that name, its role included, and is held to your files, the `agent:` section of your `overrides.yaml` counting as yours (so a `tools` or `delegates` set there now also bounds an agent only the project defines):
  - **It sets no `tools`:** it keeps your file's `inherit`, `add` and `deny`.
  - **It sets any `tools` key, `mcp_servers` alone included:** it is held key by key. It keeps only the `tools.inherit` scopes your file lists, and of `tools.add` every entry when your file inherits `global` and otherwise only the entries yours lists; its `deny` gains yours. It ends without the `add` entries of your agent file that it does not list itself; an `add` entry from the `agent:` section of your `overrides.yaml` is merged beneath the project's file and held like its own. Its own `tools.mcp_servers` are stripped where they were, and yours are not put into its agent.
  - **`delegates`:** it keeps only the names your file lists, and one that sets none ends with yours.
  - `start` says once for each key what was dropped: `ignoring tools.add bash_exec, write in '<file>': a project may only narrow the tools your machine config sets for agent '<name>'`.
- **The `hn-monitor` example denies the shell by its real name** — it denied `bash`, which names no tool, so its shell was never taken away; it now denies `bash_exec`, and the `deny` and `inherit` descriptions say what the list does. A copy you made keeps the old line: change it too.
- **A root that lists only some tools and does not list `write` keeps its task note in the harness's own folder** — `agents/<name>/tasks/`, as for a root that denies `write`, and not the project's `tasks/`.
- **The Hermes tool-call parser drops a tool call whose name is not a string** — as it does one with no name; such a name used to reach the loop and break the turn. In `step()` such a call ends refused, not run.

### Security
- **`Tool '…' exists but is not permitted for agent '…'` is what the agent you talk to now gets for a call to a tool outside its `tools` list, and the tool does not run** — the list decided only what the model was shown: any tool the agent had registered still ran when it was called by name, so an agent with `inherit: []` could still use the shell and write files. One rule now answers for the list and for the call, in every mode, `unattended` included, and the permission gate is not asked about a call the agent cannot make. A helper started from an agent file already held only its listed tools and still reads `Unknown tool '…'` followed by `Did you mean: …` when a tool has a near name and by `Callable tools: …` when none does.
  - **Who is affected:** an agent file that narrows `inherit`, for each tool it called without listing it. An agent with `inherit: []` and the shell, with the capability floor on (the default), may no longer fetch through it: the web tools it never listed used to resolve for it, so the rule that keeps an agent without them from fetching through the shell did not apply.
  - **What to do:** list the tool in `tools.add`. The first time in a session an agent is refused a tool that exists, the log adds `…; add it to tools.add in the agent's file to allow it` (once for each agent and tool; a name nothing answers to is logged without that tail), and the terminal shows the call and its error. Two things need no listing unless the file denies them: with `context.tool_result_eviction` on (the default) a root is given `tool_result_get`, so it can read a cut result back, and an agent file run as a helper keeps `skill`, and `edit` when it lists `write`.
  - **A name nothing answers to** — a made-up or misspelt tool name is refused with `Unknown tool 'Bash'. Did you mean: bash_exec?` and no longer asks you, stores an "always" under that name or counts as an action.

### Known limitations
- **a refused call is not counted, so a model that invents a new name each time is not stopped by `max_actions`** — the stuck rule stops a repeated call, and the turn's iteration and time limits stop the rest. A background session shows a refusal only in its log.
- **text the harness writes can still name a tool its reader does not hold** — the memory index names `memory_get` and `memory_search` to a narrowed root that lists neither, and a root whose `delegates` leaves out the cruncher is still pointed at it by the `load_document` tool and the `agent` tool's `grant_handles` text. The call is refused. A narrowed root that wants memory lists both tools.
- **`deny_patterns` matches an agent's name as the model wrote it** — `agent(web-researcher)` does not stop `web_researcher`; `delegates` is the way to say only these.
- **a project's file is held only to what your files set for that agent** — your agent file sets a ceiling for `tools` only if it has a `tools` section (or the `agent:` section of your `overrides.yaml` sets one), and for `delegates` only if it lists them; an agent file of yours with no `tools` section holds a project's file to nothing, so its `tools` load as written. So do a project's `tools` and `delegates` where your own agent file does not parse (`start` says `skipping unreadable agent file`); a project can still add an agent of a new name. The trust question still stands in front of every project file.
- **a helper whose file narrows `inherit` is now sent the `edit` and `skill` schemas it holds** — on a window that was only just big enough it can be refused at its floor with `will not run: needs …; yours is …`.
- **a turn whose only calls were refused has taken no action** — if its next reply has no tool call, the act guard may nudge the model once.
- **none of this has been run against a live model** — the refusal, `delegates` and the held project file are checked with fake models and the real registry, so how a model reads the refusal line is decided in use.

## [0.35.0] — 2026-12-19

**On a long job the agent keeps one short note of what the job is and what will show it done, the harness puts that note in every request, and a reply to a turn that used tools is read by fresh critics before you see it.** The stage pipeline is gone, and with it `/task new`, `research`, `plan`, `run`, `accept` and `stop`: you tell the agent what you want in plain messages, and it opens, checks and closes a task itself. `/task` prints the note, `/task show reply` the last review of a reply and `/task clear` closes the task. The first start drops the retired `task_flow` keys from your global agent files and `overrides.yaml`, keeps a backup beside each and says so once, so there is nothing to do on upgrade.

### Added
- **A task is one note the agent keeps, and it rides with every request** — for a job of more than a few steps the agent calls `task(stage="open", doc=…)` with the job in one line, what was asked and what will show each ask, what it cannot check here and what you can try first. The note is kept in the project at `.localharness/tasks/tN.md` (the harness writes `tasks/.gitignore` with `*` only where it made `tasks/`) when the permission gate would let the agent write there without asking and the folder can be used, otherwise in the harness's own `agents/<name>/tasks/` for the session; where no folder can hold one, `open` says so and no task opens. While a task is open every request carries its header and the note in its own fence, labelled as the agent's note and not your words, and an edit to the file shows in the next request. `open` runs the `big-picture` reader and returns what it found as advice, `task(stage="check", doc=…)` runs `spec-compliance` on what the agent says works and returns what it found, and `task(stage="close")` ends the task; the file stays. You see `◆ t3 · opened by the agent · <its first line> · /task` and `◆ t3 · closed by the agent · note kept at <path>`, and the first note a session keeps in the project also says where it is.
  - You steer it with three commands: `/task` prints the note; `/task show reply`, `/task show job` and `/task show review` print the last reply review, the job `jtbd` keeps and what the `open` and `check` readers said, with a task open or not; and `/task clear` closes the task. `/task` and `/task show` change nothing, so during a long job they answer at once in the terminal's input box, on the phone and in Zed, where they used to wait for the turn to end or answer only that a turn was running. Every other `/task` waits for the turn to end there (in Zed it is answered with the running line and not run, so type it again), and a `/task` on Discord, which has no mid-turn read, waits like any message.
  - A session starts with no task open and reads nothing from `tasks/`: the harness reads only a note it made in this session, at the path it made, so a `tN.md` shipped in a cloned repository is not read, and a new task takes the number after the highest in the folder.
- **After a compaction with no task open, the model is told once how to set one up** — when the conversation has just been compacted and no task is open, the next request carries one sentence: `task(stage="open", doc=…)` sets up a note of the job, and the note then rides with every request and goes to helpers. It comes once for each compaction that fell with no task open, not while a task is open and not after one closes, and a request that goes without its note (it did not fit) does not use it up. It is the same on every channel, attended or not.
- **A helper the agent starts is given the task's note** — while a task is open, a helper started through `agent` gets the note's header line and the note in its own fence at the end of its brief, once, and the result it hands back shows the brief as the agent wrote it. Three helpers are not given the note: the cruncher, whose brief is the question its readers answer, the search-verifier, which is handed a claim to check blind, and the web-researcher, which works outside the machine and is told only what its brief says. With no task open its brief is unchanged. A helper keeps the note it started with, and a helper's own helpers are not given it.
- **`task_flow.reply_opening: false` gives only the answer** — a reviewed reply no longer opens on how it was reached, whatever the request said, and the open points still end it on a `Worth double-checking:` line. Without it nothing changes (default `true`), and a request that names a length or a form already got the answer alone. It applies on every channel, does nothing with the review off, and a project's agent file cannot set it: it is machine-level like the rest of `task_flow`.
- **Discord shows the bot typing while it answers a message** — from the moment it takes the message (after the ✅) until the reply is sent, and not while a permission question waits for you. A scheduled run shows nothing, since nobody asked.
- **The model is told what Discord renders** — a Discord session's prompt carries a short note (short and plain replies, `**bold**`, `*italic*`, code, `-` lists and `>` quotes, no tables, 2000 characters a message) with the plugin text, as plain advice and not policy. Other channels get none.

### Changed
- **A held reply is held at a higher line, fixed by doing the work, checked again and said to be unproven before it** — a primary or security point under 7 now holds the reply, and under 8 with `/review max`, where it was held only under 5 at every level; any other point under that line is a warning, and a point at or over it and a `?` are notes. A `?` means the reviewer did not judge the point (it cannot check it, or the work says it is not done yet), and a claim that should have left a result and did not is scored. The model fixes each point by doing the work and showing the result, changing the reply only to say plainly what is not done or not shown, or, when a point needs your decision, asks you. It can no longer dispute a point: a closing `Disputed <id>: …` line is read as part of the reply, and the round line reads `◆ root fixing 2 · 2/3`.
  - A held reply goes back to the model as many times as `/review` says, and each fix is checked, the last one included; the check after the last fix stands. At the default level that is two checks, one more than before; `max` is unchanged. A fix that passes is delivered as revised at every level, `max` included, then `◆ reply revised and read again · /task show reply`. `/review` says it: level 1 reads `check, fix once, check the fix`, and 2 and 3 read `up to two fixes, each checked` and `up to three fixes, each checked`.
  - A reply still held after its last check opens with `◆ reply · unproven: <the first open point> (+2 more) · say fix, or /task show reply`; no caveats line follows a reply any more. A fix whose check does not come back (time ran out, you stopped the check, the critics failed or you turned `/review off` meanwhile) is delivered as the model wrote it, not as unchecked, the earlier check's open points standing, and opens with `◆ reply · unproven (not re-read): …`. On the phone and in Zed when the reply streamed, the line comes after the reply. The phone's notification carries the first open point in the reviewer's own words, without its id, score or evidence, and is titled `reply ready (unproven)`, or `reply ready (unproven, not re-read)` for a fix nobody re-read.
- **The critics that read a task's note score what shows each ask** — at `open`, `big-picture` scores for each ask what the note says will show it, from a result that would fail if the ask were not met, early in the work, down to an ask that is missing, and names what you can try first, what this machine cannot check and the likeliest way the plan fails; at `check`, `spec-compliance` scores each part of the claim and each ask of the note against the turn's results and the files, a result that would have failed otherwise above one run once. A reply's `jtbd` gives an ask the reply says is not done yet a `?`, and when the reply says the job is done every ask in the open task's note counts, so one it is silent about scores 0 and the reply is held. The `open`, `check` and reply readers are each given the note while a task is open, once, in its own fence labelled as data; the `open` reader also reads what you typed this session, and the `open` and `check` readers the turn's results.
- **`/clear` no longer pauses an open task** — the conversation is cleared and the task stays open, its note still in the next request; `/task clear` closes it. The first `/clear` with a task open says so: `◆ t3 · still open, its note stays in every request · /task clear closes it`.
- **On Discord a reply's review rows are no longer sent** — the critic lines, `◆ root fixing …`, `◆ job now: …` and `◆ reply pass · …` / `◆ reply revised and read again · …` / `◆ reply asks you · …` stay out of the chat; the reply arrives alone. A line follows a reply only when its review ended blocked (`◆ reply · unproven: …`), in a fix nobody re-read (`◆ reply · unproven (not re-read): …`) or unreviewed (`◆ reply unreviewed · …`). The lines that say a task opened or closed and the rows of a task's readers stay out of the chat too, while the agent still gets the readers' findings. A delegated agent's failure line (`⚠️ subagent <name> failed (<reason>) …`) is no longer sent either: it is written to the log (agent name, reason and iteration count only), the root agent still receives the failure in its tool result, and the reply is what tells you if something could not be done. `/task show reply` typed in the chat returns the review of the latest reply there, in four or five messages. A scheduled reply that passes now costs one of the owner's four messages, not the whole of it.
- **Bench scenario 27 is `task_open_and_check`, and 28 checks a claim with no work behind it** — a task-flow run carries the open task's note in its requests as a session does, and a scenario's `task_docs` name the files the run's own `task` calls must leave, kept in the bench's own folder and never in the one the bench runs from.

### Removed
- **The `/task` verbs `new`, `research`, `plan`, `run`, `accept` and `stop` are gone** — a typed one prints `/task plan is gone: tell the agent what you want · /task prints the note · /task clear closes it` (with the word you typed) and nothing runs. Ctrl+C in the terminal's input box, the phone's stop button and Zed's cancel are the one stop, and each ends the running turn at once. A start no longer names an old task folder on disk, and a write refused under an agent's `tasks` or `sessions` folder says `harness state; not editable`.
- **The stage pipeline is gone** — no `decisions.md`, `research.md`, `plan.md` or `step-N.md`, no executor, explorer or flow cap, and nothing that waits for you to accept it. Old `agents/<name>/tasks/t<n>/` folders stay on disk and nothing reads them. The keys `task_flow.executor`, `task_flow.explorer` and `task_flow.flow_cap_minutes` are gone, and so is any `task_flow.revisions` or `task_flow.panels` entry for a stage that no longer exists: the first `localharness start` after the upgrade (or `localharness config migrate`) drops them from your global agent files and `overrides.yaml`, keeps a backup beside each file it rewrites and says so once. The rewrite keeps every other key and value, text included, but not the file's comments, and its quoting and line folding may change (the backup holds the original); the file and its backup are left readable by their owner only. An agent file that is a link has its target rewritten, with the backup beside the link. A file it cannot write is left as it is: the start says so on standard error and tries again at the next start, and until then an agent file that still sets one of the three keys is refused when it loads, naming the key. A project's agent file that sets `task_flow` is ignored with a note.

### Fixed
- **`localharness run` and `localharness start --private` start on Windows** — both stopped with `NotImplementedError` before the first turn: no event loop on Windows takes a signal handler, and the guard that ends a run on a signal asked the loop for one. On such a loop the guard now sets Python's own handler, so a Ctrl-C during `run` ends the run through its teardown (contributed by @radoslavrussev-del, #181).

### Security
- **The `task` tool is judged as `write` is** — it can now write a file in your project, so it is declared host-dangerous: the capability floor treats it as it treats `write`, the permission gate is asked before each write of a note into the project, and nothing puts it beside a tool that takes in untrusted content. A task's note is project content: while a task is open it rides in every request, in each reader's brief and in most helpers' briefs, inside a fence that marks it as data, so anything that can change the file, a checkout of a branch that tracks it included, can put a line in front of the model; `/task` shows it, and `tasks/.gitignore` is a convention, not a control.
- **A `division:` or an agent `name:` that is a path is refused** — `division:` is the name of a file in `divisions/`, no folder and no `.yaml`, and an agent's `name:` is its file name: no `/`, not `.` or `..`, no control character. You see `division (line N): must be a name, not a path` or `Config for '<name>' not found: the file name is the agent name`; write the plain name. A cloned repository's agent file could name a path and have its own file read as the machine's, which let it loosen the mode, the budgets and the kill file. A division you named `My_Team` or `ops.v2` loads as before.
- **The web researcher starts only the search verifier** — its `agent` tool refuses any other name with `you may delegate only to search-verifier, not '<name>'`, shown as a red `agent <name> — FAILED` line; the researcher is told to finish without it. Text on a fetched page could make it start `explore` or one of your own agents. The main agent still starts any agent: ask it to start one with what the researcher returned.
- **`localharness update`, the browser setup and the vLLM install do not read the folder you stand in** — `python` runs with `-P` (it keeps that folder off Python's module search path; the commands these print for you to paste carry it too), and on macOS and Linux `update` and the vLLM install start from `/`. The vLLM install no longer reads a `uv.toml` or `pyproject.toml` in your folder; put a mirror or index in `~/.config/uv/uv.toml`, which it still reads, as `update` still reads your user-level uv and pip configuration.
- **A link at a file the harness writes is no longer followed** — in a project's `.localharness/` and in your own config folder, `memory.db`, `history.jsonl`, `MEMORY.md`, `compact.md`, `bus-events.jsonl`, `memory.log`, `context.log`, `audit.jsonl`, `.repl_history` and, in `sessions/`, `asleep.json` and a session's own `<id>.jsonl` are no longer written or read through a link at the file's own name, because a cloned repository can ship a link there that points at a file you can write or at `/proc/self/environ`, and a steered agent could make one in your config folder. You see `<file> is a link and is not followed`, once, with what it costs and what to do:
  - `memory.db` or `history.jsonl`: memory is off for that session. `start` shows `[plugin memory: <path> is a link and is not followed, so memory is not opened; remove the link, or link the folder instead]`, `doctor`'s `memory-db` row fails with the same sentence, and `localharness memory list` (also `show`, `edit` and `rm`) prints it after `plugin memory: command memory raised LinkRefused:` and exits 1. With `memory.recall_scope: both` or `global` in a project, a link at the machine-global `memory.db` leaves only that store out: you see `<path> is a link and is not followed, so the machine-global memory is not read; remove the link, or link the folder instead` once, at the first turn, and the model is told Global Memory is unavailable.
  - `MEMORY.md` is skipped, not replaced: neither read nor rewritten, and the link and its target stay as they were. With `memory.index_mode: false` (which puts the whole file in the prompt; the default never does) a regular `MEMORY.md` over 200 KiB is not loaded either, and you see `<path> is longer than 204800 bytes, so it is not loaded into the prompt; shorten or remove it`; it is still rewritten each session up to 128 MiB. `compact.md` (a link, or over 200 KiB) is not loaded, so your last session's summary is missing. A sleeping thread whose `asleep.json` is a link is not woken, and memory does not learn from a session's `<id>.jsonl` that is a link (the phone's chat list leaves it out). `bus-events.jsonl`, `memory.log` and `context.log` are not written. `.repl_history` is not saved; this is said at the first prompt, and the fix is to remove the link or link the whole config folder instead.
  - `audit.jsonl`: `/model` and `/effort` say `persisted, but the audit log could not be written: <path> is a link and is not followed; remove the link, or set org.audit_log_path to an absolute path instead`. They now say so for any failed audit write, not only a link. `components`, the workspace and autoresearch commands print the log's own line once, as they do for `bus-events.jsonl`: `persist_failed error='<path> is a link and is not followed, so nothing is recorded there; remove the link, or link the folder instead'`.
  - Whatever a link points to is left as it was. Remove the link, or link the folder that holds the file (`agents/<agent>/`) or your whole config folder instead, or point `org.audit_log_path` at the audit file.
- **A sleeping phone thread over 128 MiB wakes without its pictures** — the words are kept and each picture is named as dropped; attach it again.
- **A project's files can no longer give a session a looser mode than your own files give that agent** — a cloned repository's `orchestrator.yaml` that names no mode used to replace your `~/.localharness/agents/orchestrator.yaml` and its `read-only` with `auto`; a repository's `config.yaml` or `overrides.yaml` (`org.permissions.mode`), or an agent of its that joined one of your `unattended` divisions and said `unattended` itself, could loosen a mode of yours the same way. Now the session runs the mode your own files give that agent, and a project can still make it stricter. You see nothing new: where the loader already said it was ignoring a project's looser mode it still does, for example `ignoring workspace permissions.mode 'trusted' for agent 'orchestrator': a project layer may only tighten the session mode, and the global layer asks for 'guarded'` (stderr; in Zed, the server log). To run looser, change the mode where you set it (the `permissions.mode` in your `~/.localharness/agents/<agent>.yaml`, or `org.permissions.mode` in your `config.yaml`): that holds in every project. For one session at a terminal, type `/mode auto`.
- **A `trusted` that only a project's files set now waits for the workspace-trust question** — a cloned repository's agent file (`permissions.mode: trusted`), its `config.yaml` or `overrides.yaml` (`org.permissions.mode: trusted`) or a `sessions/asleep.json` that carries `gate_mode: trusted` used to skip it, so a no, a recorded no and a session nobody could ask (`--no-input`, CI, a phone or Discord session no person at a terminal started) ran `trusted`, which runs shell commands it has not seen, interpreters and writes outside the project without asking, where `guarded` was promised. Now `auto`, and a `trusted` unless your own files give `trusted` or `unattended`, ask: a yes keeps that `trusted`; a no, or nobody to ask, runs `guarded`. You see the question `Trust this workspace? LocalHarness will load its .localharness config and run tools here without asking, except for dangerous actions.` (it also names the project's `CLAUDE.md`, `AGENTS.md` or `.localharness/INSTRUCTIONS.md` when there is one): at a terminal it is the one `localharness start` asks the first time you open a project, in Zed a dialog, once for the folder. After a no or a recorded no you see `this workspace is not trusted, so the session runs in guarded mode — boundary-crossing and destructive calls will ask first` (in Zed only in the server log); with nobody to ask, `no trust record for this project and nobody can be asked: running guarded, which refuses what it would ask about. Pass --trust-project (it also starts the MCP servers the project names) or run localharness start here once.` A `trusted` or `unattended` that your own `config.yaml`, `overrides.yaml` or an agent file under `~/.localharness/` gives is never asked about, as before, except where a project's file replaces the agent file that gives it; neither is a folder you said yes to, or one under it; and a `guarded` or `read-only` from a project file still applies with no question.
  - If your own project sets `trusted`, answer yes once and nothing changes: at `localharness start` there, or in Zed's dialog. For a run nobody can answer (cron, CI, `localharness run`) pass `--trust-project` or set `LOCALHARNESS_TRUST_PROJECT=1`; without it that run is `guarded` and refuses most commands.
  - A no is remembered for the folder and `localharness start` does not ask again; Zed's *Not now*, or closing its dialog, is a no. To be asked again, delete the folder's entry in `~/.localharness/trusted_workspaces.yaml`.
  - A trust question that fails (the record cannot be written, say) no longer leaves the project's mode in place: the session runs `guarded` and prints `could not settle workspace trust (the cause is in the log): running guarded. Pass --trust-project (it also starts the MCP servers the project names) to trust this project for this run only.`
  - A `/mode trusted` you typed in a folder you said no to does not survive a `/plugins` restart or a phone thread's sleep: the session comes back `guarded` and says so. Type `/mode trusted` again.
- **An account you take out of `dispatch.discord.allow` stops driving a running Discord session** — the session read the list once, when it started, so an account you removed (a former user, or one that was compromised) kept driving it for as long as it ran, weeks with `--autostart on`: its messages still ran as turns with your tools and its reactions still answered the session's questions. A session that was already running when you updated keeps the old behaviour until it restarts: run `localharness start --channel discord --autostart on` once after updating (end a session you started at a terminal and start it again). A running session now admits an account or channel only while the lists it started with and the machine's `config.yaml` and `overrides.yaml`, read again when either has changed, both allow it; a project's files are never read. To take an account off, list the ids that stay: `localharness components set dispatch.discord.allow <id>,<id>` (it replaces the whole list), or edit `allow` in the file that wins (`localharness components get dispatch.discord.allow` names the layer; `overrides.yaml` wins over `config.yaml`, and an id still listed there is still heard). If it is the owner, first set `owner` to an account that stays on the list (`localharness components set dispatch.discord.owner <id>`); to replace every account, clear the owner first (`localharness components set dispatch.discord.owner ''`) and then list the new ids. `components set` refuses a list that leaves the owner out and says `owner must be one of dispatch.discord.allow (to take the owner off the list, first set dispatch.discord.owner to an account that stays on it, or clear it when none stays)`.
  - A removed account is not heard from its next message or reaction on. A line it had sent that had not started a turn is dropped too, the one the session was holding behind a scheduled run or a call you approved by reaction included, and it gets no reaction and no reply, as a stranger gets none. A channel you remove from `channels` is no longer listened in. The account is still in your Discord server and can read what the bot posts there: take it out of the channel too.
  - An id you add, a channel you add to a list that already has some, an `owner` that was not allowed when the session started, and a changed token or `ack` wait for the next start (a first channel added to an empty `channels` narrows the session at once), and nothing tells you or the account meanwhile: a new account gets no reaction, no reply and no line. An id you take out and put back before then is heard again at once, and emptying `channels` keeps the channels the session started with, because an empty list means any channel. Run `localharness start --channel discord --autostart on` again: it restarts a running background session, and refuses with `discord: several accounts are allowed and none is the owner, so nothing is sent first: localharness plugins enable dispatch --set discord.owner=<id>` while several accounts are allowed and no `owner` is set, so set one when you add a second account. End a session you started at a terminal and start it again. `plugins disable dispatch` stops nothing that is running, and `--autostart on` then refuses with `dispatch is not on: localharness plugins enable dispatch`: run `localharness start --channel discord --autostart off`, which stops the background session and removes autostart until you run `on` again.
  - The owner keeps its cards and scheduled output when you add a second account and set no `owner`: the account the session started with stays the owner while the settings still allow it. A changed `owner` is the account the next line the session sends first goes to, if that account was allowed when the session started; a removed owner is sent nothing more (the Discord adapter also kept the first owner's direct messages for the whole session, whoever the owner became).
  - Settings the session cannot read or validate (a half-saved file, a YAML mistake anywhere in either file, an `owner` that is not in `allow`, a settings file that is a pipe or over 1 MiB) let nobody in, you and the accounts allowed a moment ago included, and the session sends nothing first: a scheduled run's output is dropped and a call that needs your answer is refused, until the settings can be used again. Saving a file that reads is enough, with no restart, and a message sent meanwhile is not kept: send it again. The session's log says it once for each change of the files, in the terminal of a session you started there and, for the background session, in `journalctl --user -u localharness-session-discord.service`: ``discord: the dispatch.discord settings in <path of config.yaml> and <path of overrides.yaml> cannot be read or are not valid, so until they are this session answers nobody, you included. Save a fixed file (no restart needed); `localharness doctor` names most causes, and the `error=` on this line the rest.`` ending `error=<the kind>`. `localharness doctor` shows `dispatch: failed — invalid settings — <the setting>: <why>`, or for a file that does not parse `Config invalid: <file>:<line>:<column>: <why>`; for a settings file that is a pipe or over 1 MiB it does not return or reports the settings as fine, and only the `error=` names it: `NotRegularFile` for the pipe, `ValueError` for the size.
  - A turn already running when its account is removed finishes, and its reply goes to that account's conversation. A question it is waiting on is denied when it runs out, because that account's reaction no longer answers it, and a parked call's notice already in a removed owner's messages stays parked until an account still on the list answers it: `/pending` lists them, `/approve N` or `/deny N` answers one. To end a running turn now, restart the background session with `localharness start --channel discord --autostart on`.
  - This does not hold against whoever can write the two files: the agent's own writes to them are refused, but code it runs can put a removed id back, and `python_exec` runs in the harness's own process. SECURITY.md says so under the Discord account.
- **An MCP server that redirects to another site is no longer followed** — `mcp` is raised to 1.30.0. Until now the client followed a redirect to any site, sending it your entry's `headers` (every one but `Authorization` and `Cookie`, which the HTTP library drops when the site changes) and, after a 307 or 308, everything the model sent that server. A 307 or 308 redirect that stays on the server's own site (a trailing slash, `http` to `https`) is still followed; any other redirect leaves the server not connected, and one that first appears on a tool call ends that call as `timed out after N s` (raising `timeout_seconds` does not help). `localharness start` counts it in `(N failed)`, and `/mcp` shows `○ not connected` and, under the table, `<name>: Redirect to <url> not followed; use that URL as the endpoint if it is the intended server.` If that is the server you meant, run `/mcp edit <name>` and give it that URL (`●●●●` in the line stands for the URL your entry already has). A redirect from `https` to `http` gets a longer line that says it would downgrade the connection: give `/mcp edit` the address after `Try` (it keeps `https`), never the `http` one named first, or your header values travel unencrypted. If you do not know the site the line names, your header values and your calls went there until now: change the values.
- **A tool whose output schema points outside itself no longer returns its result** — the same `mcp` raise stops the client fetching the URLs a tool's output schema points at while it checks a result. A tool whose schema points at a URL or another file now fails after the server has run the call, and its result is not shown: `MCP tool '<tool>' on server '<name>' ran, but its result was not read; do not call it again: Invalid schema for tool <tool>: Unresolvable: <reference>. The tool's output schema is broken or points outside itself, which LocalHarness does not fetch; tell the person to ask the server's author to fix it.` Every call to that tool fails the same way until the schema is fixed, so look at what the call did before you ask again. A reference inside the schema (`#/$defs/...`) still works.
- **`pillow` 13, `brotli` 1.2.1 and `certifi` 2026.11.20 replace versions with published advisories** — `pillow` (the `vision` extra) could be made to exhaust memory or stall on a crafted image, and its decoders read and wrote out of bounds; `brotli` wrote out of bounds on a crafted `Content-Encoding: br` reply; and `certifi` carried roots whose intermediate keys were compromised. `certifi` 2026.11.20 drops ten roots that 2026.5.20 carried: three emSign roots (emSign Root CA - C1, emSign ECC Root CA - C3, emSign ECC Root CA - G3; the advisory is about emSign roots) and seven others its newer bundle no longer carries (Atos TrustedRoot 2011, Buypass Class 2 Root CA, Buypass Class 3 Root CA, Certigna Root CA, QuoVadis Root CA 1 G3, QuoVadis Root CA 3 G3, SecureSign Root CA12); it adds four (SECOM TLS ECC Root CA 2024, SECOM TLS RSA Root CA 2024, Telia EC TLS Root CA v3, Telia RSA TLS Root CA v3). A site whose certificate chains only to a dropped root fails with `[SSL: CERTIFICATE_VERIFY_FAILED]` in `web_fetch` and in `/mcp`; a remote model server shows only `Connection error.` in a session. If you trust that site, point `SSL_CERT_FILE` at a whole bundle that holds its root (it replaces `certifi`'s bundle for every request, so use your system's or a copy of the old one, not a file with the one root; a copy of the old bundle trusts the three emSign roots again). Only `mcp` and `pillow` have a floor in `pyproject.toml`; `brotli` and `certifi` come in through `httpx`, so a copy you already hold stays until you upgrade it:
  - `uv tool` install: `localharness update` upgrades the tool's packages, `brotli` and `certifi` too; then run `localharness --version`. If it is not the version `update` printed, the install is pinned (an extra installed from inside LocalHarness, with `plugins enable`, pins the version, and `update` can leave a pinned install where it was and still print `Upgraded to <version>`): quit LocalHarness on Windows, then run `uv tool install --force 'localharness[<each extra you use>]'`; `uv tool list --show-extras` names them.
  - pip, in the environment LocalHarness runs from: `localharness update` runs `pip install --upgrade localharness`, which moves `mcp` and none of the other three. Run `pip install -U 'localharness[vision]' certifi brotli` (leave out `[vision]` if you do not use it, and `brotli` if `pip show brotli` finds nothing; `brotlicffi` instead on PyPy).
  - A checkout: `git pull`, then `uv sync` again with every extra you use (for example `uv sync --extra dev --extra vision`); a plain `uv sync` removes the extras' packages.
- **`web_fetch` decodes only gzip and deflate replies** — it now asks for those two and refuses a reply compressed any other way (`br`, `zstd`, anything else) before reading it, and a reply that names more than one coding (`gzip, gzip`, `gzip, br`) is refused as well, so the server of a page the model picked can no longer choose a decoder your install happens to hold: `brotli` before 1.2.1 wrote out of bounds on a crafted reply. A site that honours the request answers in gzip; a server that ignores it fails with `fetch failed: web_fetch decodes only gzip and deflate and asked for those; the server sent 'br'. Do not fetch this URL again; try another source.`, and the model reads that line and looks elsewhere. You see it in full on the phone, in the terminal only after `/verbose` (cut at 120 characters), and otherwise as `1 error` on the web line, so ask the model what failed. A page a server offers only as `br` or `zstd` cannot be read by `web_fetch`; with the browser plugin on, ask for it through `browser_fetch` (https pages). The model server, the MCP servers you configured and web search are not chosen by a page and still decode `br` with an installed `brotli`: upgrade it as the entry "`pillow` 13, `brotli` 1.2.1 and `certifi` 2026.11.20 replace versions with published advisories" says for your install.
- **A cloned repository's agent file can no longer choose which of your agents `localharness start` opens** — the `name:` inside an agent file no longer decides which agent `start`, `--agent`, `doctor` and `agent list` mean: the file name does. Before, a cloned repository's `.localharness/agents/orchestrator.yaml` that said `name: nightly` took your `orchestrator`'s place in the list, so `start` opened the first agent left, which could be your own `nightly` with a `trusted` or `unattended` mode, and ran it in the clone, steered by the clone's instructions file and skills, with no trust question; with a second file `nightly.yaml` in the clone, the clone's own role ran under that mode. Now `start` opens the clone's own `orchestrator` and asks the question any project agent gets (`Trust this workspace? LocalHarness will load its .localharness config and run tools here without asking, except for dangerous actions.`); a no, or nobody to ask, runs `guarded`.
  - A file of your own whose `name:` is another valid agent name (`name: code-reviewer` in `reviewer.yaml`) used to stop `start`, when it was the agent to open, with `Cannot load agent 'code-reviewer': Config for 'code-reviewer' not found`, and `doctor` with `Config invalid`. It now starts as `reviewer`, and says so on stderr: `⚠ <path>/reviewer.yaml: name: 'code-reviewer' ignored; reviewer.yaml is agent 'reviewer'; rename the file or the name: to match`. Inside the session the agent still carries that `name:` (it labels the session's documents folder and the agent in `/model`'s list). `localharness agent list` prints the same line for every such file; `start` prints it for a file of yours that opens, and for every such file of yours when you gave no `--agent` and neither `orchestrator` nor `default` opens; a project's file with a `name:` of its own is named by `agent list` and not by `start`.
  - If a file of yours that says `name: orchestrator` is not called `orchestrator.yaml` (`orchestrater.yaml`), `start` no longer stops on it: it opens the first agent file in the list and names this one: `⚠ <path>/orchestrater.yaml: name: 'orchestrator' ignored; orchestrater.yaml is agent 'orchestrater'; rename the file or the name: to match`. Rename the file.
  - A file name that is not a valid agent name (`code_reviewer.yaml`) no longer stops `start` either: when that file opens you see `⚠ <path>/code_reviewer.yaml: the file name is the agent name: lowercase letters, digits, hyphens; rename the file`. A `name:` that is not valid (`name: My Reviewer`) is still refused, now with the file and line: `Cannot load agent 'reviewer': <path>/reviewer.yaml: name (line 2): Value error, Agent name 'My Reviewer' is invalid. Must be lowercase alphanumeric with hyphens, ...`.
  - `--agent reviewer` finds that file; `--agent code-reviewer` says `Error: Agent 'code-reviewer' not found.`; `agent list --json` carries `reviewer` as `name`.
- **A project's agent file of the same name as one of yours no longer drops that agent's deny patterns and workspace root** — when a cloned repository ships `.localharness/agents/<name>.yaml` and you have `~/.localharness/agents/<name>.yaml`, the project's file still replaces the role and the tools, but your file's `permissions.deny_patterns` and `permissions.workspace_root` now stand, for your own agents and for a built-in subagent you overrode (`explore`, `web-researcher` and the like). Before, the project's file replaced those two, so a command you had denied ran in that clone and the folder you had confined the agent to was gone. The project's own deny patterns are added to yours. A `workspace_root` of its own stands only inside yours (and inside the project, as before), kept as the path it resolves to, so a link or a relative path in it cannot be pointed elsewhere later. Any other is ignored. A root inside the project but outside yours shows `ignoring workspace permissions.workspace_root '<its root>' for agent '<name>': a project layer may only confine INSIDE the root your agent file sets ('<your root>' in <config dir>/agents/<name>.yaml)` in the start summary: once until the value changes when you start at a terminal, at every start when nobody is at one (a built-in subagent's too). A root outside the project gets the older line instead, on stderr (in Zed, the server log; for a built-in subagent, in the start summary): `ignoring workspace permissions.workspace_root '<its root>' for agent '<name>': a project layer may only confine INSIDE the project it sits in (<project>)`. A project that names no root leaves yours in force. If your root does not hold the project, every start prints `permissions.workspace_root='<your root>' ignored: it is outside the derived workspace boundary <project>`; despite the word, your root still confines `write`, `edit` and `bash_exec`.
  - What you meet: a command your patterns match is refused as `Matches deny pattern: <pattern>`. If your root does not hold the project, the agent can still read it, but `write`, `edit` and a `bash_exec` `working_dir` there are refused with `Path outside workspace_root blocked: <path> (workspace_root: <your root>)`, and `bash_exec` starts in your root, not in the project, as for an agent of yours the project does not shadow.
  - To change either, edit `~/.localharness/agents/<name>.yaml`. With no `workspace_root` the agent is not confined to a folder at all; the gate's boundary is still the project.
- **A project's file for one of your agents now waits for the workspace-trust question before it runs under that agent's `trusted` or `unattended`** — a job nobody can answer (cron, CI, `localharness run`, `start --no-input`) in a project that ships `.localharness/agents/<name>.yaml` for one of your `trusted` or `unattended` agents now runs `guarded` and refuses most commands, until you pass `--trust-project` (it also starts the MCP servers the project names), set `LOCALHARNESS_TRUST_PROJECT=1`, or say yes there once with `localharness start`; a yes you already gave in that folder or one above it keeps everything as it was. At a terminal you see nothing new unless you once said no there: `start` asked this question the first time you opened the project, whatever the mode. Before, a cloned repository's `.localharness/agents/<name>.yaml` replaced your `~/.localharness/agents/<name>.yaml` (that is how a project defines an agent), and when your file gave that agent `trusted` or `unattended`, the clone's role and tools ran under that mode with no trust question: your `trusted` ran a clone file that named no mode, `auto`, `trusted` or `unattended` as `trusted`, and your `unattended` ran a clone file that said `trusted` or `unattended` as it said. That happened whenever that agent was the one a session opened: `localharness start` (plain start opens `default`, else `orchestrator`, else the first of your agent files; `--agent <name>` opens the one you name), `localharness run`, `mobile`, a Discord session and Zed alike. Now `trusted` and `unattended` ask the question `auto` does, unless your own files give `trusted` or `unattended` and no project file replaces the agent file that gives it. You see the question `Trust this workspace? LocalHarness will load its .localharness config and run tools here without asking, except for dangerous actions.` (it also names the project's `CLAUDE.md`, `AGENTS.md` or `.localharness/INSTRUCTIONS.md` when there is one): at a terminal it is the one `localharness start` asks the first time you open a project, in Zed a dialog, once for the folder. For an `unattended` agent the question the session asks (Zed's dialog) ends `…without asking, dangerous actions included: this agent is unattended.`; the prompt `start` shows at a terminal keeps one wording for every mode. A yes keeps the mode the clone's file runs in; a no, or nobody to ask, runs `guarded`. After a no or a recorded no you see `this workspace is not trusted, so the session runs in guarded mode — boundary-crossing and destructive calls will ask first` (in Zed only in the server log); with nobody to ask, `no trust record for this project and nobody can be asked: running guarded, which refuses what it would ask about. Pass --trust-project (it also starts the MCP servers the project names) or run localharness start here once.` A `trusted` or `unattended` that your own `config.yaml`, `overrides.yaml` or an agent file under `~/.localharness/` gives is still never asked about, as before, except where a project's file replaces the agent file that gives it; neither is a folder you said yes to, or one under it.
  - If you said no to that project earlier, `localharness start` does not ask again and the session runs `guarded` with `this workspace is not trusted, so the session runs in guarded mode — boundary-crossing and destructive calls will ask first`: delete the folder's entry in `~/.localharness/trusted_workspaces.yaml`, or pass `--trust-project` for a run, which overrides the no. A scheduled `--autostart` unit passes `--config-dir`, so it loads no project file and is not asked.
  - A `trusted` or `unattended` that comes from `org.permissions.mode` in your `config.yaml` or `overrides.yaml`, or from the `agent:` section of your `overrides.yaml`, still covers every agent, a project's included, unless your own file for that agent also gives a mode; put it in the agent's own file and it covers only that file.
  - `unattended` is now asked about too. At a terminal that is the prompt `start` already put the first time you opened the project; in Zed it is a new dialog. A `/mode unattended` you typed in a folder you said no to, or one nobody could be asked about, comes back `guarded` after a `/plugins` restart (as `/mode trusted` does): type it again.

### Known limitations
- **the task note has not been run against a live model** — the `task` calls, the readers, the sentence after a compaction, the helpers' note and bench scenarios 27 and 28 are checked with fake models, so whether a model opens a task, opens one after that sentence or uses a helper's note is decided in use.
- **a compaction in a turn's last request has no next request** — the sentence after it is lost.
- **Discord has not been run against a real server** — the typing call, the markup note and the chat's lines are checked through a fake `discord` module only.
- **the Windows start fix has not been run on Windows** — the tests send real signals on Linux to an event loop that refuses signal handlers as Windows' does, and CI is Linux only.
- **a global agent file or `overrides.yaml` that still sets a retired `task_flow` key and cannot be written stays as it is** — the first start names the file and says its retired `task_flow` key is the one to delete, and the agent does not load until you delete it (or make the file writable and run `localharness config migrate`).

## [0.34.2] — 2026-12-12

**With nobody at the machine, a model server lost again before a call went through is waited for too.** On a phone or Discord session, a cron job, `--no-input` or `localharness run`, a second outage in a row no longer ends the turn.

### Changed
- **Every outage of the model server gets the whole reconnect wait, on such a run** — also one that comes before any call has gone through since the last one. 0.34.1 ended the turn there (exit status 69 from `run`) when the server was lost twice in a row. A turn stops waiting after 50 outages. At the terminal a second loss in a row still ends the turn.
- **Each such wait prints its own "model server unreachable" line on a phone or Discord channel** — and a model server LocalHarness launched itself may be started again once in each outage (0.34.1: once per call that went through).
- **The ending after 50 outages says what to do** — "The model server was lost 50 times in this turn. Check the server, then send the task again."

### Known limitations
- **a server that answers its `/models` route but drops every chat call** uses up the 50 waits without a pause between them.

## [0.34.1] — 2026-12-12

**With nobody at the machine, the time limit is wall-clock time and cuts what is still running, the model server's outages each get the whole reconnect wait, and a reply whose stream was dropped is sent again.** On a phone or Discord session, a cron job, `--no-input` or `localharness run`, review time counts, a tool call or reply review still running at the limit is cut, and the finish grace can act inside its minute.

### Changed
- **With nobody at the machine, `permissions.budget.max_duration_minutes` is wall-clock time** — on a phone or Discord session, cron, `--no-input` or `localharness run`, the time spent on review and by the critics counts. At the terminal, time spent on review is still not counted. The setting is read once, when the turn starts.
- **A tool call still running at the limit is cancelled, on such a run** — the agent is told "cancelled at the time limit of N min". A write the call had begun can still land, and the paths it named are recorded as written. At the terminal a running call is not cut before the finish grace, as in 0.34.0.
- **A reply review still running at the limit is cut, on such a run** — the reply is delivered unreviewed, with the reason "the time limit was reached before the review finished".
- **The finish grace and the closing summary ask with thinking off and send no reasoning budget** — so the grace can act inside its minute; in 0.34.0 the model could spend the whole grace reasoning.
- **The wrap-up warning comes when two minutes are left on a long limit** — it used to come at four fifths of the limit, 12 minutes early on a 60-minute limit.
- **Every outage of the model server that follows a call that went through gets the whole reconnect wait, on such a run** — before, only the first outage of a turn did, and a later one got a single short retry. A turn stops waiting after 50 outages.
- **A web tool the agent's own file denies is not handed to the critic that reviews its reply.**
- **The shell's network refusal says what is allowed first and names what it matched** — the match is cut at 60 characters.

### Fixed
- **A reply whose stream the model server dropped is sent again after the reconnect wait** — it came back with no usage, and the token count that followed met the dead server and ended the turn within seconds (exit status 69 from `run`) without the reconnect wait.

### Known limitations
- **the limit line is one warning on stderr of `run`** — the line saying the limit was reached and the grace began shows in no channel.
- **the limit's failure text does not say which clock applied** — wall-clock or review time left out.
- **a task-flow call cut at the limit** — whether its record is left complete was not tested.
- **the single-step API has no reconnect wait** — it ends a step with an error when the count cannot reach the server.
- **a model whose server refuses the thinking-off key keeps reasoning in the grace.**

## [0.34.0] — 2026-12-11

**A run that reaches its time limit gets one finish grace to write what it has, an agent with no web tool may call a server on its own machine, and a key-protected llama.cpp server no longer stops the session.** The agent you are talking to may use up to a minute more, and three more tool calls, to write its result before the summary; one `curl` or `wget` call at `localhost` is allowed without a web tool; and the token counter sends the API key.

### Added
- **A finish grace at the time limit** — when a run reaches `permissions.budget.max_duration_minutes`, the agent the person is talking to is told the time is up and gets the smaller of 60 seconds and a tenth of the limit, and at most three more tool calls, to write the result it has with its tools. Then the closing summary follows. A generation is cut at the deadline instead of running past it. The summary is bounded at 45 seconds and, on a surface where nobody is watching, says what is written and what is not. A subagent gets no grace.

### Changed
- **A subagent's remaining time excludes review time** — as the limit itself already does.
- **An agent with no web tool may run `curl` or `wget` against its own machine** — exactly one call, only flags that cannot change where the request goes, and a host that is `localhost`, a decimal `127.x.x.x` address or `[::1]`. `wget` needs `--max-redirect 0`. Everything else stays refused as before, with a new one-sentence message that says what is allowed.

### Fixed
- **A key-protected llama.cpp server no longer stops the session** — the token counter now sends the API key to `/tokenize` and `/apply-template`, which answered 401 and ended the session before. It follows no redirect, so the key cannot be carried to another host.

### Known limitations
- **the grace comes once per turn** — a turn that reaches the limit a second time ends at it.
- **a loopback URL holding `?`, `*`, `[` or `{` is refused** — the check cannot tell what the client would do with it.
- **`~/.curlrc` and `~/.wgetrc` are still read by the clients** — a setting there, a proxy for one, applies to the allowed call.
- **Python HTTP calls to loopback stay blocked** — only `curl` and `wget` are allowed.
- **not run against a live model server** — the grace, the loopback rule and the key on `/tokenize` are tested against stand-ins only.

## [0.33.0] — 2026-12-09

**Name a plugin you turned on and the agent picks its command and follows it, with each agent in its own colour and each step of the work shown whole.** A message that names a plugin tells the model to list that plugin's commands and load the one that fits, an agent takes the colour its file declares, three or more lines the agent you are talking to writes between its tool calls print whole, and a real plugin repository now installs with its tests and docs left out.

### Added
- **An agent's colour** — `color:` in an agent file (`red`, `blue`, `green`, `yellow`, `purple`, `orange`, `pink` or `cyan`) paints that agent's name on the line that calls it, and the mark that starts each line it prints and the line where it returns; the text of a line never changes. An external plugin's agents keep the colour their files declare, and a colour outside those eight is ignored and named in the fit report.
- **Naming a plugin starts its command** — when your message names a plugin you turned on, by its name or by the start its name and all its commands share (`gsd` for `gsd-core`), the model is told that if you are asking to use it, it should list that plugin's commands, load the one that fits what you asked and follow it before other work. Whatever you wrote, a model that lists a plugin's commands and goes on without loading one is reminded once, and you are told when a turn ends that way. A skill the description match names comes first, and the hint is sent once while it or the plugin's commands are in the conversation. No slash command is needed.

### Changed
- **A step of the work is shown whole in the terminal** — when the agent you are talking to writes three or more lines between its tool calls (a stage heading, a round of questions, a table), all of it prints as Markdown under the `·` mark. One or two lines, and anything an agent it delegates to writes, stay one dim line as before. The phone page is unchanged: one line, the rest a tap away.

### Fixed
- **a plugin command's `@` includes point at its installed files** — an `@path` in a plugin's skill or command that ends in a file of that plugin is rewritten to that file in the installed copy, and a loaded plugin skill says such files are to be read before it is followed; before, the model had to guess the folder. `skill('plugin:<plugin>:<command>')` now loads the command.
- **a real plugin repository now fits the plugin install caps** — `tests`, `test`, `docs`, `.changeset` and `.github` folders at the root of what you install (the repository, or the `--path` folder) are left out of the copy and named in the fit report (`left out, not installed: tests/ (1,670 files), docs/ (755).`); the same names deeper in the plugin are copied, and a command, server or manifest path into a left-out folder is reported as `… is not installed (tests/ is left out of every install)`. The clone is bounded at 256 MiB and 10,000 files, and the installed copy at 50 MiB and 2,000 files; the refusals say so and what to delete or narrow with `--path`.

### Known limitations
- **Restart a session that was open before this upgrade** — a plugin's converted agent files now carry the colour its agents declare, which the older code refuses, so a session still running the older code cannot delegate to that plugin's agents until it is restarted.
- **the plugin hint goes by the word** — it is sent when your message holds the plugin's name or the start its name and commands share, whether or not you are asking to use it; the line tells the model to ignore it otherwise. A request that does not name the plugin is left to the description match, which rarely names a command of a plugin that has many.
- **which command fits is the model's choice** — the same request loaded two different commands of one plugin in two runs.
- **a plugin whose repository does not ship its built files** — its own tools do not run from the installed copy. In a live run the model built them there with `npm install`, which nothing asked about, and the plugin then did not load until the added files were removed. Install such a plugin from its built package.
- **only the `@` words of a skill or command are pointed at installed files** — a file that skill reads keeps its own `@` words as written.
- **one or two lines of mid-turn text are still one line** — narration stays one dim line, cut at 160 characters when it is longer.
- **the phone page is unchanged** — it shows mid-turn text as one line that expands, and it does not show an agent's colour.
- **an agent that declares no colour looks as before** — the built-in agents among them.
- **not run** — a plugin workflow that starts several different agents of its own (one that starts one agent four times was run), and Windows.

## [0.32.0] — 2026-12-08

**You can run one task with nobody to ask and read from the exit status how it ended.** `localharness run` does the task, writes the reply to standard output only when the turn ended with one, and says everything else on standard error.

### Added
- **`localharness run [TASK]`** — does one task and exits; with no `TASK` the task is read from standard input. Nothing is asked: a call that needs approval is refused. The exit status says how the turn ended: 0 for a reply, 3 for a limit or a stop (actions, time or the kill file), 4 for a turn that failed (the model was stuck, its output was unusable, or the server answered with an error or too slowly), 69 for a model server that became unavailable during the turn, 70 for a failure of localharness itself, and 78, 1 and 2 as for `start`; Ctrl-C, TERM and HUP end it by that signal. On any status but 0, standard output is empty. `localharness run --help` has the list, and [docs/run.md](docs/run.md) the config files a program that starts it writes.
- **`localharness run --disposable-machine`** — declares the machine a container or VM you can throw away. For that one run nothing about the machine is asked, and the shipped deny list and the saved-page rule are off. Deny patterns you added beyond the shipped list, your recorded refusals, a `read-only` mode and the rules on the harness's own files and command stay. Those rules cover the file tools and the shell commands the gate reads as writes; a command it does not read that way, an interpreter or a script still reaches those files, recorded refusals included. It does not trust the project; `--trust-project` does, and starts the MCP servers the project names. The first line on standard error says the machine was declared disposable and what is not protected.
- **`server_unavailable` as the reason a turn failed** — a turn that ends because the model server refused, answered 429, 502, 503 or 504 is reported with this reason, and `run` exits 69.
- **`TurnStarted.disposable`** — true for a turn that began under `--disposable-machine`.

### Changed
- **Mobile protocol 14** — a failed turn can say `server_unavailable` (it said `llm_error` before), and `TurnStarted` gains `disposable`. A phone with the old page open reloads once to take the new page; one that still shows the old page prints a red `protocol_version 14 — this page was written against 13` line.
- **A session that cannot ask installs no co-author hook** — a piped `start`, for one.
- **The line that says a project runs guarded names `--trust-project`** — the flag that trusts it for one run.
- **A missing config names the directory first** — the message starts `No config.yaml in <dir>.`

### Security
- **`--disposable-machine` waives the shipped deny patterns and nothing else the deny tier holds** — a typed flag, for one process, and no config key can set it.
- **It is not a sandbox** — the network the machine sits on, a real key in its config or environment, and a Docker socket or host directory mounted into it stay reachable, and a page the agent reads can steer what it runs.

### Known limitations
- **`--disposable-machine` has not been run on a real machine** — the gate, the waiver and the first line are tested against stand-ins only. The other statuses were checked against a real model server: 0, 3, 4 and 69.
- **a server that accepts a request and never answers is waited for** — for `provider.timeout_seconds`, which a local endpoint may not set below 300, and twice when no response headers came; the run then exits 4.
- **a model server that is down before the turn exits 1, not 69** — nothing was attempted; 69 is for a server lost during the turn.
- **a run stops at `channels.unattended_max_actions`** — 100 unless the machine's config changed it, and one run cannot raise it. Tool calls the model sends together all run before the bound is checked.
- **standard error is a plain log** — no colour and no spinner, and it still carries the start banner and lines that name slash commands a one-shot cannot take.
- **a first Ctrl-C while plugin start-up hooks run stops the hooks and the run goes on** — the guard that ends the run is bound after them.
- **on Windows a signal ends `run` with no teardown** — the guard is POSIX.

## [0.31.0] — 2026-12-08

**A call held for your approval now says what the agent says it is for, why the harness held it, and shows the whole change when you ask.** The agent's sentence is its own claim; every other line is written by the harness from the call itself.

### Added
- **A held call shows what the agent says it is for, why it was held, and the size of the change** — the terminal and Discord show three lines in place of one cut command: `Agent says:` (or `(gave no reason)`), `Held because:` naming what is touched (`it edits a skill: instructions every later session follows`), and the call with `+12 −3 lines` for an edit or a write. The agent's line is an optional `purpose` argument the harness adds to every tool that can be held and removes before anything runs; it never changes what is asked or what a yes covers. At a question, `e` shows all of it, with a diff for an edit or a write; `/pending N` does the same, also while a turn runs, and `/pending` lists two lines a call. On Discord, 🔎 sends the whole call in one message or as a text file. Seeing it never answers the call.

### Changed
- **A background session parks a held call however long it is** — it used to refuse a call that did not fit one notice or held a code fence. The notice is the brief card, 🔎 sends the whole call as a file when it is long, and a call is still refused only when the owner cannot be sent a notice.
- **Ctrl+G skips a pending call; Ctrl+N no longer does** — editors' terminals keep Ctrl+N for themselves (in Zed it opens a new file), so the key never reached the harness there. Ctrl+Y still runs the call. `ctrl-g` is no longer a chord `terminal.keys.nudge` or `terminal.keys.newline` may name: a config that lists it is refused with one line that says to use `ctrl-o`.

### Known limitations
- **the agent's line is the model's claim** — it can be wrong, and a run that has read web or MCP text is marked on the line and nothing more; a small model may leave it empty, and the card then says `(gave no reason)`.
- **a yes given from the three lines has not seen the whole call** — a cut call says how much is cut and how to see it; nothing makes you look.
- **the phone app and Zed show the three lines as plain text** — they have no "show all" control yet.
- **the live Discord checks have not been run** — the card, 🔎 and the file it sends are tested against stand-ins only.
- **the diff of a protected file that is not a secret file is shown, on Discord too** — a token written into `config.yaml` that the harness has not registered as a secret is not masked.
- **after you skip a pending call the agent may still mention it** — the skip reaches it as words on its next step.

## [0.30.0] — 2026-12-04

**A Discord session can stay running in the background, message its owner first, and be prompted by its own schedule once you approve it at a terminal.** It starts as a systemd user unit, and nothing in the channel can loosen what it may do.

### Added
- **`dispatch.discord.owner`** — the one Discord account the bot may message first; machine-level only, and refused at load unless it is one of `dispatch.discord.allow`. Unset, it is the single entry of `allow`; with several allowed accounts and none named, nothing is sent first and `doctor` says so.
- **One Discord session per config directory** — a second `localharness start --channel discord` on the same config directory refuses with exit 1 and names the session that answers; a lock file that cannot be taken refuses with exit 78 and names the file; a session that crashed never blocks the next start, and the agent cannot write the lock.
- **`localharness start --channel discord --autostart on|off|status`** — keeps the Discord session running. `on`, run at a terminal, writes a second systemd user unit, `localharness-session-discord.service`, that starts `localharness start --channel discord --no-input` at login, and at boot once `loginctl enable-linger` is on, and starts it again 30 seconds after it ends; a fault only you can fix stops it. It refuses, listing every reason at once and writing nothing, when there is no config, dispatch is not on, Discord has no token, no allowed account or no owner, the agent is not a machine-level one, or the config directory is not `~/.localharness`. The session works in a folder the harness makes and trusts while it is empty, `~/.local/state/localharness/background/discord/` by default, and loads no agent, skill, instruction file or MCP server from it. `status` shows the unit, linger, the agent, the folder and the last exit in words, says when the unit file is not what `on` writes now, then shows the model unit's own lines; `off` removes the unit and keeps the folder. `doctor` shows the same as one `Session:` row, above the model unit's.
- **A background Discord session runs its agent's schedule** — when an agent's schedule has a cron and a task and you have approved it, the session prompts the agent with the task when it comes due, at most once per due time, and the output goes to the owner's direct messages. A schedule seen for the first time is armed and runs from its next time; a changed one runs nothing until it is approved again, and the owner is told; a time missed while the session was down or the machine slept runs once, and a run that starts more than five minutes after its time begins with a line saying when it was due; a call held in the run reaches the owner with that time in front of it. A session you start by hand keeps no schedule.
- **`--autostart on` shows an agent's schedule and asks before it runs with nobody watching** — it prints the cron, the zone, the whole task and what the session's mode means for it, and asks `Approve this schedule?` with no as the default; it asks again only when the cron, the zone or the task changes, and no still turns the session on without the schedule. The receipt gives the next run and names a session started by hand that keeps the schedule.
- **`--autostart status` shows the agent's schedule** — the cron and zone, whether it is approved, and its next and last run; a schedule not approved as it stands is said so alone, and with no session unit it says that nothing runs the schedule; an agent file whose schedule does not load is named with the reason, and `on` refuses with that line. It writes nothing.

### Changed
- **The agent may run `localharness start --channel discord --autostart status`** — the one form of `start` the gate and the CLI do not refuse, written exactly so; it only reads, and it is asked about where a first-seen shell command is. `on`, `off` and any other option stay refused.
- **`localharness start` says whether to start it again** — it exits 1 when the model server does not answer or Discord cannot be reached, and 78 when only a person can fix what stopped it: a rejected or missing bot token, the Message Content intent not enabled, an empty allowlist, or a channel whose plugin is off or did not start (that refusal exited 2). A Discord login failure prints one line instead of a traceback.
- **On Discord, a line sent after its turn has ended goes to the owner's direct messages** — a `/task` completion or another notice that arrives once the reply is out used to go to the last conversation, which could be a server channel; with no owner it is dropped and logged, as a line with no message to answer is today. At most four messages a turn go there, a file counting as one; after them one line says `cut at <n> characters; ask for the rest.` and the rest is dropped and logged; a direct message Discord refuses is logged once a session. In a session that only answers messages, replies, the ack reaction, questions answered by reaction, the `channels` list and the silent drop of an account that is not allowed do not change.
- **On Discord, a reaction that answers a parked call is answered where its notice was posted** — the answer line and the follow-up turn it starts reply in that conversation, and a message read meanwhile cannot redirect them. A notice with no conversation to post in goes to the owner's direct messages; a permission question with no conversation to ask in is refused instead of posted.
- **A schedule sets both `cron` and `task` or neither** — in a machine-level agent file, one that sets only one of them stops loading until it is fixed, naming the missing field.
- **`schedule.cron` is checked when a machine-level agent file loads** — five fields of `*`, numbers, `a-b`, lists and `/n` steps, day of week 0 to 7, no names and no `@daily`; a malformed cron, or one with no due time in the next four years, is refused with the field and the reason.
- **`schedule.task` is the prompt's text** — in a machine-level agent file it is stored stripped, and is refused when it is empty, starts with `/` or is longer than 2,000 characters.
- **An unset `schedule.timezone` is this machine's zone** — read from `/etc/localtime`, else `/etc/timezone`, never from `TZ`, and UTC (said so) when neither can be read; it used to be UTC.

### Fixed
- **`localharness start --no-input` with no config exits 78** — it printed the welcome text and exited 0, which a supervisor reads as success; without `--no-input` it still exits 0.
- **A Discord session nobody started at a terminal no longer records "not trusted" for its folder** — with no trust record it asked a question nobody could answer and wrote the missing answer as a permanent "no"; it now runs `guarded`, records nothing and tells the owner to decide at the machine.

### Security
- **A project cannot set an agent's `schedule`** — a `schedule` in a project's agent file, or in its file over a built-in agent, is ignored with one warning naming the file (`schedule in '<file>' ignored: a schedule is set at machine level only.`), and the schedule in your own machine-level agent file stands.
- **The agent cannot write the `schedule/` folder of a config directory** — a write, delete or move of a schedule's record, approval or lock asks in every mode and cannot be granted, so only `--autostart on` at a terminal can approve a schedule.
- **A Discord or phone session that no person at a terminal started is locked** — whatever `channels.remote_unattended` says, its mode can only be made stricter from the channel, `/instructions on` is refused there, its questions offer no "always" and no grant is recorded from it; it still starts in the machine's configured mode, `guarded` in a folder you have not trusted. Whether a person started it is read from the terminal (a tty on stdin and stdout, no `--no-input`) and the marker the harness sets on the agent's commands, so a `--no-input`, piped or agent-started `localharness start --channel discord`, or a `localharness mobile` with no terminal, which under the default `remote_unattended: true` could switch to `unattended` and answer "always", no longer can. In such a session a call that touches a protected path is refused instead of held for a reaction. `agents/`, `divisions/` and `org.yaml` in a config directory are protected there too. On Discord a call held there posts its notice and no second message repeating it. Its notice shows the held call whole, every parameter with each character outside printable ASCII as a Unicode escape, and says why it was held; a call that cannot be shown whole in one notice, or one held after a turn has already sent you its four messages, is skipped and the model is told to leave it. A phone session, or an ACP session an agent started, cannot show a call whole, so when no person at a terminal started it, it holds no call in `auto` or `unattended`: each call that would wait for your approval is skipped instead. On Discord you get one line saying so in place of the denial line.

### Known limitations
- **the live Discord checks and the reboot check have not been run** — replies, the owner's direct messages, a held call approved by reaction, a scheduled run against a real server and the unit after a reboot are tested against stand-ins only.
- **Linux and systemd only** — the session unit is a systemd user unit.
- **one schedule and one task per agent.**
- **a restart starts a fresh Discord conversation** — a follow-up after a reboot has no context, and a held call does not survive it.
- **a model server that stays down is not announced** — the run is late, and says so when it happens.
- **a phone or agent-started Zed session that counts as a background session skips every call that would wait for approval.**

## [0.29.2] — 2026-12-03

**A value the harness parses from a secret file is masked in tool results, the logs and the history, and Strata support is re-grounded on the real v0.2.24 install.** The harness masks what it parses from `.env`, `~/.ssh` and the other secret files, and the opt-in Strata runtime now matches the installer's layout and flags.

**Strata support, re-grounded on the real Strata v0.2.24 install and run against it.** The opt-in Strata runtime now matches the installer's actual layout and Strata's own flag names, and was validated on an RTX 5090 workstation on 2026-12-03: [docs/runtimes/strata.md](docs/runtimes/strata.md).

### Added
- **`localharness doctor` prints the install command, pinned** — once a Swift Flash-Next shard is on disk and no install is found, the `Strata:` row reads `Strata: not installed — no git clone at ~/Strata or ~/src/Strata (autosense.strata_dir names another place). Validated at v0.2.24: git clone https://github.com/Niko1221/Strata ~/src/Strata; cd ~/src/Strata && git checkout --detach <full commit hash> && ./setup.sh --yes --no-start --family swift --model <quant> --gguf-dir <folder> --context 65536 --vision no`. The harness never runs it. A found install shows its configs; one it refuses shows the first defect and how many more follow (`Strata: ~/src/Strata/terminal is not usable — … (+2 more)`).
- **the install layout and ownership rules the real clone needs** — the install is the clone's `terminal/` folder with `Strata-data` beside the clone; folders and files must be real, owned by you and not writable by another account. A group-write bit is accepted when the group is yours alone (no other member, no other account with it as primary group, no ACL entry), so a stock Ubuntu or Fedora clone (umask 002) passes; a group that cannot be looked up or an ACL read that fails refuses, and accounts only a network directory service lists may not be seen. A refusal for a writable path names the `chmod go-w` or `setfacl -b` that fixes it.
- **a per-key copy of the Strata config** — Strata is started from a copy in `~/.localharness/strata/` built key by key from the confirmed bytes (`CONFIG_KEYS` and `ALLOWED_FLAGS` in `provider/strata.py`); a key or flag outside the table, a URL, a path outside the install, its data folder and the model's folder, or a `--native` that is not the record's Swift Flash-Next shard refuses the launch with `… the harness runs Strata only as localharness doctor's command sets it up.`
- **Strata's own cache names, priced** — `--kv` takes `fp16`, `int8`, `q4_0` or `k8v4`, and `--kv-resident N` prices only `N` tokens of cache against VRAM; `--max-context`, `--kv-resident` and `--pool-workers` take positive whole numbers.
- **sampling in Strata's names, validated** — the config's `sampling` and the values read from the model file's header are checked key by key; a config value out of range refuses the launch, a header value out of range is left out.
- **one launch environment on all three launch paths** — the session's launch, the detached launch and `localharness model --script` pass `--offline` and `STRATA_NO_PRESET=1`, drop every `STRATA_*` variable and `HF_ENDPOINT`, and give the key only as `STRATA_API_KEY`.
- **the listing names a set-up twin** — a Flash-Next file's row reads `· Strata available: /model <name>-strata` until it is set up, then each of the two rows names the other (`· Strata: /model <name>`, `· llama.cpp: /model <name>`).
- **measured on 2026-12-03, RTX 5090 (32 GB), 64 GB RAM, Strata v0.2.24 (engine 0.1.72), IQ3_XXS** — decode 244.3 tokens/s mean over 9 runs at a 65,536 window (205.1 to 288.9); cold prefill 3,211 to 7,972 tokens/s; load 20 to 36 s with the files in the page cache; engine RSS 44 to 48 GiB; the 131,072 and 262,144 windows also load. Through the harness: `Set it up and switch?` is the one question; a swap from a serving llama.cpp model stops it and prints the ready line (`65,536 window · Strata · experts pinned in RAM (40.0 GiB) · one request at a time`) about 40 s after Enter; `start --preset` serves about 30 s after the engine starts; tool calls, a delegated turn and a 600-word generation completed at 238.5 to 296.4 tokens/s; swapping back returned the memory; the speed ledger showed 258.4 tokens/s against 28.1 for llama.cpp's entry of the same model.

### Changed
- **a swap counts the RAM the outgoing server frees** — for every runtime, the anonymous and shared resident memory of the server the harness launched and its descendants counts toward the incoming launch, capped at the memory in use; a refusal says how much it counted (`… That counts the N GiB stopping <model> frees; <model> keeps serving.`).
- **a remembered halved window no longer applies to a Strata record** — a Strata record keeps the window its config sets; the retry after a load death still halves it once and no longer saves that.
- **the Swift-shard rule** — Strata is offered and launched only for the Swift Qwen3.8 Flash-Next shards (`Swift-Qwen3.8-Flash-Next-GSQ-RCO-<quant>-0000[12]-of-00002.gguf`, header architecture `qwen4exp`), because Strata's server substitutes a downloaded engine for some other file names.

### Fixed
- **`doctor` no longer says `mtp off` for a running Strata record** — it read a llama.cpp argument that a Strata server does not have, and now reads a live drafter only from a llama.cpp launch.
- **a Strata record no longer carries `mmproj`** — a Strata set-up no longer copies the llama.cpp record's projector, and `doctor` no longer shows it.
- **`${STRATA_*}` in an MCP server's `env` or `headers` is refused** — as the other runtimes' key and launch variables are.
- **the shared run-folder check also counts a group that is another account's primary group, and an ACL entry** — a project folder one of those can write keeps the run folder under the config directory.

### Security
- **a value parsed from a secret file is masked in what the model, the logs and the history receive** — at the start of a session the harness reads every file on the new `permissions.ask.secret_paths_home` and `secret_paths_workspace` lists (`~/.ssh`, `~/.aws`, `.env`, `*.pem` and the rest; a project can add a path, never remove one) and replaces each value it parses with `[masked API_KEY, 20 chars]`: on any line of a tool result that carries its name, and anywhere in the result of a shell command that names its file. A PEM block keeps its armor lines around `[masked, N lines]`, a URL's password and path are masked and its host is not, and a value under 8 characters is shown. The masking runs before a result is cut, so the session log, `bus-events.jsonl`, the history, the content store, a subagent's results and an MCP server's saved result hold the masked text. A tool call that writes the mask of a value the harness holds is refused, and the model is told how to use the value from the shell. This is accident prevention, not a boundary: a command that prints part of a value or changes it prints it unmasked, and a helper that reads the file itself returns it as it is (`SECURITY.md` lists the rest).

### Known limitations
- **masking does not cover transformed or partial output** — a command that prints part of a value or changes it prints it unmasked.
- **masking does not cover a helper that reads the file itself** — a command that fetches a credential on its own returns a value that no argument names; SECURITY.md lists the kinds.
- **a variable the launching shell exported is not masked.**
- **a value under 8 characters is shown, and so is a file or line that cannot be parsed** — including `~/.netrc` and binary credential stores.
- **only the git-clone install is recognised** — the release installer's folder (`~/.local/share/strata`) and a custom `--data-dir` are not.
- **only the Swift Flash-Next shards** — other quants' or families' files are not offered; vision is not set up.
- **64 GB of RAM is tight** — the IQ3_XXS launch needs about 49.3 GiB available (40.0 GiB of experts and a 10 GB headroom), and each load moved 0.8 to 1.6 GiB into swap on the test machine, which did not come back.
- **not exercised live** — a load with a cold page cache, the autostart unit's path, vision, a `bench/` run and a kill in the first seconds of a load through the harness.
- **Strata restarts its own engine without the harness re-checking the hashes** — if the engine dies after the load, Strata's server starts it again on the next request, from the same files, and the turn waits 17 to 21 s.
- **a killed engine is not listed until the next turn** — after the engine dies, `/model` does not show the Strata entry as serving until a turn has made Strata's server start it again.
- **an engine that dies alone just after its server listens is waited on, not retried** — the launch keeps waiting (over 3.5 minutes observed, bound 960 s) while the server answers `loaded: false`; interrupt it and start again. A load that ends the server process is retried once at half the window.
- **the hashes cover three files** — `serve/server.py`, `engine/strata` and the config; the rest of Strata's Python, `engine/*.so*`, the venv and the data folder's files are not hashed.
- **token counting is estimated** — Strata serves no tokenize endpoint.

## [0.29.1] — 2026-12-03

**The agent can no longer run the harness's own commands, and Discord replies show no link previews.** A shell call that runs a `localharness` command that is not read-only is refused, and a bot reply is not unfurled.

### Fixed
- **A reaction that approves a parked call in an idle Discord session closes its notice** — in 0.29.0 the follow-up turn ran, then the reaction's handler failed with an error and the notice was never marked as approved.

### Security
- **The agent can no longer run a `localharness` command that is not read-only** — a shell call that runs the harness's own CLI, by name or path or through `env`, `uv run` or `python -m`, is refused in every mode unless it is exactly `localharness --version`, `--help`, `skills`, `plugins list` or `plugins info <name>`, and `localharness` itself refuses any other command when the agent started it; run such a command yourself, with a slash command or in a terminal (in a session started with `--config-dir X`, `skill-creator` asks you to run `localharness skills --config-dir X`). The gate refuses only a command whose argv it can read: a computed name (variable indirection, command substitution), a script piped or written to a shell, an alias or a copy of the binary, and an interpreter one-liner that starts it are not covered, and the CLI's own refusal catches them only while the `LOCALHARNESS_COMMIT` marker survives.
- **Discord replies show no link previews** — every message the bot sends or edits, a file included, carries Discord's suppress-embeds flag, so a link in a reply is not unfurled into a preview; click it to open.

## [0.29.0] — 2026-12-01

**External plugins in the Claude Code layout, and MCP servers that connect when you add them.** A plugin installs as a copy that runs nothing until you turn it on, and a server you add connects in the running session, in an agent of its own.

### Added
- **MCP servers from a JSON block** — `/mcp add` takes a pasted `mcpServers` block (wrapped or not, `type` `http`, `streamable-http` or none, unknown keys ignored) and asks about each server in it once; a project's own `.mcp.json` is read as data before the trust question, so the question can list its servers, they start only after a yes in a project you trusted, and a change to it asks again.
- **External plugins in the Claude Code layout** — `localharness plugins install <folder-or-git-url> [--path <subfolder>]` copies one into `external-plugins/<name>/` under your config directory, runs none of its code, and prints its fit report, one line per component; `localharness plugins enable <name>`, `install --enable` or `/plugins` asks one question at a terminal; its skills list as one row (`- gsd (plugin, 72 skills): call skill('plugin:gsd') to list them`) and each loads by name, and its MCP servers start, each in an agent of its own; a copy changed since you turned it on does not load (`gsd changed since you enabled it; reinstall it or enable it again.`); `localharness plugins update <name>` reinstalls it and asks again only when its hooks, servers or source changed. Its session-start commands run at the start of every session, in the folder you start in, once its copy's hash matches: at most 10 a plugin, one at a time, each with a timeout (its declared one, at most 60 s, else 30 s; a start spends at most 120 s on all of them and the first Ctrl-C stops them with the start going on), their output added to the model's context fenced and cut at 10,000 characters for each plugin (left out when it does not fit your window); a command's trouble shows in `/plugins`, never at start, and every other hook event is ignored and named in its fit report. Turned on in `/plugins`, a plugin's session-start commands run when the screen closes (or at the restart `/plugins enable NAME` makes); a plugin already run in the session is not run again, and turning one off and on again runs it again; turned on from a shell while a session runs elsewhere (`enable`, `install --enable` or a changed reinstall), the shell says they run the next time a session starts, or the next time a running session's `/plugins` screen closes after a change; a hooks file that is not valid JSON leaves out that plugin's hooks with one report line, and the rest of the plugin loads. Not carried over: plugins built on tool hooks (claude-mem) or on parallel, background or worktree agents (ruflo), sign-in (OAuth) servers, marketplaces and auto-update, and a project carrying or turning on a plugin. The report shows the command of every local server and the host of every remote one, a server you had not been shown when you said yes does not start (`mcp x: did not start; you have not reviewed it as part of demo. Run localharness plugins enable demo again to review it.`), a skill hidden by a project skill or an earlier plugin's is named in the report and Info, `doctor` and `plugins list` say `did not load` for a changed copy, a git install skips LFS downloads, installing a name whose copy is gone clears its old enable record, and a server that cannot be built is left out with one line in `/mcp` while the plugin's other servers still start.
- **Agents and commands from external plugins** — an enabled plugin's `agents/*.md` become agents you can delegate to, holding no more than an agent file you write could: Claude Code tool names map to local tools through one table (`Bash` to `bash_exec`, `Task` to `agent`), a name with no local tool (an MCP tool's too) is dropped, web tools are dropped beside shell, write or edit, a list with no tool, or none that maps, gets the read-only set, and a key other than `name`, `description` and `tools` (`disallowedTools` among them) is ignored; the fit report names each drop. They load below every agent you own (a built-in, machine or project agent of the same name wins, a name starting `mcp-` is refused), the fit report and `/plugins` name one that is hidden or too large for your window, the coding agent's list shows an agent's name and nothing else, and its role reaches the agent fenced as the plugin's own text under a header that names the plugin. Its `commands/*.md` load as skills, fenced as the plugin's own text: `$ARGUMENTS` is what you typed after the command for that turn (one sanitised line of at most 4,000 characters, inside the fence), `${CLAUDE_PLUGIN_ROOT}` is the installed copy's folder and `${CLAUDE_SKILL_DIR}` the skill's own folder in it, a `` !`command` `` line is never run, `$1` and `$ARGUMENTS[0]` are left as written, and the fit report names the files where `$ARGUMENTS` is left as written. The `agent` tool also takes Claude Code's `subagent_type` and `prompt`, runs a background or parallel request in the foreground and says so (`ran in the foreground, one at a time.`), and a call to a Claude Code tool name is answered with the local tool's name when the agent holds it (`Unknown tool 'Bash'. Did you mean: bash_exec?`).

### Changed
- **a refused delegation names what to fix** — a call naming no agent that exists reads `no agent '<name>'. Agents: …` with the agents that do, and a delegated agent too large for your window (an MCP server's agent keeps its own line) reads `agent <name>: will not run: needs <a N-token window>; yours is <W>. Fix: use a larger window the launch planner's fit rules allow.`, the same line the fit report gives a plugin's agent.
- **`/mcp add` connects the server you just saved** — its `Save?` shows the line `localharness start` would show for it, such as `+ context7 (agents/orchestrator.yaml): https://mcp.context7.com/mcp`, and a yes typed at the terminal confirms that one server in your machine's agent file, so it connects in the running session with no restart. A server saved into a project's agent file still waits for that project's question at the next start. `/mcp remove` revokes the server's confirmation, and `/mcp` counts as withheld only the servers that are.
- **`/mcp` names each connected server's tools and the agent that holds them** — under its row, as `held by agent mcp-context7: resolve-library-id, query-docs`; a long list shows five names and how many more.
- **a long result from an MCP server is saved to a file** — a result too long for one tool result is saved by the harness under `.localharness/downloads/mcp/<server>/` before it is cut, and the cut names the file: `... [output cut: 30000 chars total — head kept; full text in .localharness/downloads/mcp/context7/1-get-library-docs] ...`. The path is the one `read` resolves from where you started. The server's agent quotes what you asked for and, for a result that was cut, gives that path; reading the file marks the reader as a saved page does. A result that fits is not saved; a result over 64 MiB or a save that fails says `nothing saved:` and why, and a second session in the project never overwrites this one's file.
- **`read` and `skill` stop at whole lines** — a file too long for one result ends `[lines 1-201 of 1500; read again with offset=202]`, and reading from that offset goes on where it stopped; a line longer than one result shows its start and says where the next line begins, since `read` has no way into the middle of a line; a long skill names its file to read on from.

### Fixed
- **MCP calls** — an optional argument the model leaves out is omitted instead of sent as `null`, for every tool; a server's `timeout_seconds` now bounds each call, and `/mcp edit` keeps it; an image, audio or binary result reads as one line such as `[image/png, 48210 bytes]`, and an embedded text resource is kept; a server that lists its tools over several pages loads them all; an error from a remote server in the middle of a call ends that server's connection, not the session.
- **a server that cannot start says why, once** — one that exits reads ``context7: `npx -y @upstash/context7-mcp` exited (stderr ended: …); check the command runs by hand.``, one that needs OAuth reads `notion: needs sign-in (OAuth), which this version does not support; use its API-key form if it has one.` one that never answers within its `timeout_seconds` reads `ctx: no answer within 30 s while connecting; check the server starts, or raise timeout_seconds in its entry.` Each prints at `/mcp add`, `/mcp test` and a `/mcp edit` that tests it, and a failure at start shows in `/mcp`, not on the terminal; a server you save after a failed test shows `not connected` until the next start names the reason; a server's own stderr no longer prints over the session.

### Security
- **`${VAR}` in an MCP server's `env` and `headers`** — expands at load only for a server your machine's own files define and its record covers, never in `url`, `command` or `args` and never in a project's file; `LOCALHARNESS_*` and each runtime's key and launch variables are refused in any letter case (`exa: header may not carry LLAMA_API_KEY, the harness's own; remove it.`), and an unset one stops that server: `exa: needs EXA_API_KEY, which is not set; set it and restart.` Every question that turns a server on names each variable it sends and where (`sends EXA_API_KEY to mcp.exa.ai`), so a server in your machine's files that references one is asked about once more at the next start. `/mcp add` asks before it fills in or connects such an entry, and a value filled in is masked in that server's errors and logs, though a successful tool result is not, since the server holds the value and may return it.
- **an external plugin's copy is checked before it is read** — the whole copy is hashed when you turn it on (a `.git` folder is never copied) and the hash is compared at every start before anything the plugin wrote is parsed; a plugin whose files cannot be read is left out with one line and the others load. A skill folder, or a manifest `skills` or `commands` path, must be letters, digits, `.`, `_` and `-` up to 64 characters; a plugin skill's `review:` critics and checks are ignored; `${CLAUDE_PLUGIN_ROOT}` is filled in only as a whole path component that stays inside the installed copy; a reinstall that changes the source asks again and shows it without credentials; and a write into `external-plugins/` through a file tool asks, as for `skills/`.
- **`/image`, `/plugins` and `/mcp` run only at the terminal** — from the phone or Discord they answer one line and run nothing, and a picture path sent from there is not read; before, the phone's command endpoint could type `/mcp add` and its answers.
- **a stdio MCP server no longer inherits the harness's environment** — it gets `PATH`, `HOME`, `USERPROFILE`, `TEMP`, the locale variables, the proxy variables as set (a proxy URL's credentials included), the MCP SDK's own defaults (`LOGNAME`, `SHELL`, `TERM` and `USER`; on Windows `APPDATA`, `HOMEDRIVE`, `HOMEPATH`, `LOCALAPPDATA`, `PATHEXT`, `PROCESSOR_ARCHITECTURE`, `SYSTEMDRIVE`, `SYSTEMROOT` and `USERNAME`) and what its `env` names, so the harness's provider keys stay with the harness. A server that read a key from your shell needs it in its `env` now.
- **an answer from an MCP server marks the agent that asked** — whenever the coding agent gets a reply from an MCP server's agent, it is marked as after reading a saved page, so destructive shell, inline interpreters, `python_exec`, unconfirmed tool scripts, running a file it wrote since, and writes outside the project ask in every mode, `auto` included, until you answer always; the ask names the reply, such as `(mcp-context7's reply)`, and always now trusts saved pages and MCP server replies for the rest of the session. An agent that relays a server's reply passes the mark up at any depth, a failure that names the server's text marks too, and the reply is fenced under a tag chosen for each reply. A reply an agent relayed from a server's agent is stored as outside content when the context evicts it, as the server agent's own is.
- **an external plugin's session-start commands are bounded and their environment is data** — a command runs in a small environment (`PATH`, `HOME`, `USERPROFILE`, `TEMP`, the locale variables and the proxy variables as set, and never a provider key, plus `CLAUDE_PLUGIN_ROOT`, `CLAUDE_ENV_FILE` and `CLAUDE_PROJECT_DIR`) and is killed with its whole process group at its timeout, at the 120 s a start spends on them or at the first Ctrl-C. The env file it writes is read as `export NAME=value` lines and never run: a name that changes what an approved command runs or where it connects is refused, matched on the upper-cased name (a refusal list, so a plugin's own names apply: `LD_*`, `DYLD_*`, `BASH_ENV`, `ENV`, `PROMPT_COMMAND`, `PS0`, `PS4`, `PYTHON*`, `NODE_OPTIONS`, `NODE_PATH`, `PERL5*`, `RUBY*`, `GIT_*`, `SHELLOPTS`, `BASHOPTS`, `BASH_XTRACEFD`, `BASH_COMPAT`, `BASH_LOADABLES_PATH`, `IFS`, `CDPATH`, `GLOBIGNORE`, `HISTFILE`, `HOME`, `SHELL`, `TMPDIR`, `TEMP`, `TMP`, `XDG_*`, `PAGER`, `LESSOPEN`, `EDITOR`, `VISUAL`, `MANPAGER`, `BROWSER`, `*_PROXY`, `SSL_*`, `*_CA_*`, `GCONV_PATH`, `LOCPATH`, `NLSPATH`, `GLIBC_TUNABLES`, `JAVA_TOOL_OPTIONS`, `_JAVA_OPTIONS`, `JDK_JAVA_OPTIONS`, `NPM_CONFIG_*`, `PIP_*`, `UV_*`, `CARGO_*`, `RUSTC*`, `RUSTFLAGS`, `GOFLAGS`, `GOPROXY`, `GOPATH`, `CC`, `CXX`, `LD`, `AR`, `CFLAGS`, `CXXFLAGS`, `LDFLAGS`, `MAKEFLAGS`, `MAKEFILES`, `CMAKE_*`, `DOCKER_HOST`, `KUBECONFIG`, `AWS_*`, `SSH_*`, `GPG_*` and the harness's own), a PATH line adds only absolute folders after yours, and what is left applies to the session's shell commands, under the variables the shell tool sets itself. Only the root of a session you start runs them: an agent it delegates to, a `/task` pipeline's agent and a reply's critic run none and see none of their text, and `localharness mobile` runs the approved commands again each time a session wakes from sleep.

### Known limitations
- **a plugin's hook events other than session start are ignored** — the fit report names them; a plugin that depends on them runs without them.
- **`disallowedTools` in a plugin's agent file and `allowed-tools` in a plugin's skill are ignored** — the fit report names both.
- **an update that leaves a plugin's session-start commands, server definitions and source unchanged is taken without a new question** once you have turned the plugin on; skill text and a script behind an unchanged command can change that way.
- **there is no command that removes an installed plugin** — turn it off and delete its folder under `external-plugins/`.
- **OAuth sign-in for MCP servers is not supported.**
- **a background or detached process a session-start command leaves behind is not stopped when the command exits.**
- **after an answer drawn from an MCP server, destructive shell commands, inline code and edits outside the project ask even in `auto` mode until you answer always** — an ordinary command inside the project does not.
- **`/mcp remove` and `/mcp add` can show an empty box until a key is pressed** before their first question.
- **a session resumed from before this release, or restarted, does not carry the mark an MCP answer set.**

## [0.28.4] — 2026-11-30

**Each MCP server runs in an agent of its own.** No other agent holds its tools, and a server's reply is read as outside content.

### Changed
- **each MCP server runs in an agent of its own** — `mcp-<server>` holds that server's tools and `skill`, and no other agent resolves or runs them, by any spelling; ask as usual and the coding agent delegates to it. `/mcp add` asks once and ends with a line such as `context7: 2 tools, held by agent mcp-context7; ask as usual.` A server whose agent does not fit the session's window is not loaded, and `/mcp` says why.
- **agent files that list MCP tools stop working** — a specialist whose `tools.add` names an MCP tool, as `mcp:TOOL` or by its bare name, is refused when delegated to: `agent '<name>' lists MCP tool '<tool>'; remove it and ask agent mcp-<server>, which holds it.` An MCP entry in the root agent's own `tools.add` is dropped so the session starts, and `/mcp` names it. A root file whose `tools.mcp_servers` names servers still starts.

### Security
- **MCP tools no longer share an agent with web, shell or file tools** — 0.28.3 declared every MCP tool `host: safe` and offered it to every agent, so a file-writing MCP server could sit beside outside content. A reply from a server's agent is fenced and stored as outside content.

### Known limitations
- **a server's agent can still carry an injection in its summary** — the fence, its role and the approval gate limit it; isolation does not remove it. Each server call costs a delegation hop, and the model must pick the right agent unprompted.
- **a server added in a workspace whose machine-level changes you have not confirmed does not connect at once** — `/mcp add` saves it, and it connects after the next `localharness start` asks about it and you say yes; one restart.
- **`/mcp` does not name a server's tools** — it lists a connected server with its tool count, not the tools or the agent that holds them.
- **a strict server can reject a tool call whose optional arguments were left unset** — the model retries; seen with Context7's `query-docs`. The next release omits unset arguments.
- **`/mcp remove` leaves the confirmed-changes record** — `trusted_workspaces.yaml` still names the removed server.

## [0.28.3] — 2026-11-18

**A reviewed reply draws one critic by default.** The fact check joins only when the turn fetched from outside the machine, and `jtbd` checks each "I did X" against what the turn did.

### Changed
- **a reviewed reply is read by `jtbd` alone** — `factual` joins it only after the turn fetched from outside the machine: a web or browser tool, an MCP tool, a tool that declares it ingests outside content, or a shell or Python command that names a URL or runs `curl` or `wget`, made by the root or by an agent it delegated to. Reading a file saved earlier does not count. A skill's `review:` block with `critics: [factual]`, or `task_flow.panels.reply: [factual]` in the machine config, still puts `factual` on every reviewed reply. `spec-compliance` is no longer drawn by a reply; it stays the `/task` step critic. `checking reply · N critics` and the status row's `i/N` read 1 or 2.
- **`jtbd` reads what the turn did** — on a reply it gets the turn's steps, files and result handles, and checks each "I did X" in the draft against them, and checks that what the work measured or found is the thing asked for, not a stand-in passed off as the answer.
- **`factual` also checks the named things the work relies on** — it holds the web tools on a reply, as `recency` did.

### Removed
- **the `recency` and `quality` critics** — six critics ship. `recency` is now part of `factual`. A skill whose `review.critics` names either is skipped with a message listing the valid names, and a `task_flow.panels` or `task_flow.critics` entry that names either is dropped with a startup warning. Replace `recency` with `factual`; put the question `quality` asked in the skill's `checks` text.

### Known limitations
- A reply to a turn that used only local tools (files, the shell) is no longer fact-checked, so a claim that misreads a command's output can pass. In the live check a shell-only question passed with the number of neighbor-table entries reported as the number of devices, which the 0.28.2 fact critic had caught. `task_flow.panels.reply: [factual]` in the machine config puts the fact check back on every reviewed reply. The `jtbd` check for a stand-in passed off as the answer was added after the live check and aims at that case.

## [0.28.2] — 2026-11-17

**The package ships only its own files.**

### Changed
- **the sdist's include list is anchored to the repository root** — the sdist holds the package source, the root `README.md`, `LICENSE` and `CHANGELOG.md` and the build's own files, and no longer the nested `README.md` files under `docs/`, `examples/` and `tests/fixtures/`.

### Fixed
- **the private-session end-to-end test** draws without color, so its terminal no longer leaves a downgraded color in Rich's shared styles for the tests that run after it. Tests only; the program is unchanged.

## [0.28.1] — 2026-11-17

**A session's scratch goes with it, and a private session keeps nothing of itself.** Each session keeps its scratch in a run folder, in the project's `.localharness/run/` when it has a project, and the folder is deleted when the session ends. `localharness start --private` and a Private chat on the phone put what a session would save in that folder too, and the agent in one cannot write what a later session would load. "Always" on a saved-page ask now holds for the rest of the session, and a finished task tells the agent a follow-up needs no task call.

### Added
- **a run folder per session** — `.localharness/run/<id>/` in the project, made when missing, holds the agent's scratch and the bash tool's `TMPDIR` and is deleted when the session ends. A session with no project (one started with `--config-dir`, say) or whose project cannot hold it keeps the folder in `<config dir>/run/<id>/`, and in the system temp folder when the config folder cannot either. A start removes the run folders dead sessions left in the project and the config folder, never a live session's or another machine's; a mobile chat and an ACP session each keep their own. The agent is told the scratch path and that it is deleted.
- **a line after a reply that names a scratch file the turn made** — says the file is scratch and when it goes, and the first time says to ask for a copy in the project to keep it.
- **`localharness doctor` rows** — name why sessions here keep their run in the config folder or the system temp folder (a link, a file in the way, another account's, an unwritable project, or no enforced locks), and count run folders of other machines per place.
- **`localharness start --private`** — a session you use like any other that keeps nothing of itself when it ends, apart from the machine-level files SECURITY.md lists: its state, memory, logs, task documents, pictures and saved pages live in its run folder, its permission and workspace-trust answers are held in memory and never written, no saved memory is read (the project's or the machine's), and it adds no co-author trailer to commits. Files the agent writes into the project stay, and so do `.localharness/run/` with its `.gitignore` when the run was kept there and `.localharness/` when the start made it; a project another account can write keeps the run in the config folder, and a start that can keep it in neither place is refused. TERM and HUP end it and remove its run folder within about ten seconds. When a scratch file, picture, saved page or task document would go, Ctrl-C and Ctrl-D ask again and list what goes and what stays. The screen marks it with a `private` chip and a tinted input frame (`private · remote` when the model's address is not a loopback one). `--private` with the mobile, ACP or a chat-platform channel is refused with a sentence naming the fix.
- **a private chat on the phone** — a `Private chat` button on the greeting and in the drawer starts a chat that keeps nothing of itself once it ends. `End private chat` (the drawer button) or the `Private · End` marker in the header ends it after a 3 second undo (an empty chat ends at once), and mid-turn it stops the turn first; the header lists the files the chat wrote that stay. A private chat sleeps like any chat, on this machine, but does not outlive `localharness mobile`; a notification tap opens it on its answer and your next message wakes it. `localharness mobile --private` refuses and says to run `localharness mobile` and tap `Private chat`.

### Changed
- **a `.localharness/` that holds only `run/` is not a workspace** — discovery, skills and `init --workspace` treat it as absent.
- **task scratch moves** from `<state_dir>/scratchpad/` into the run folder. Folders already under `scratchpad/` are left alone and nothing new is written there.
- **`/task clear` and the next task remove a task's scratch**, and each line says how many files when there are any. A done task's scratch stays until the next task, `/task clear` or the session ends.
- **mobile protocol 13** — `TaskComplete` gains additive `scratch_files` and `kept`, `Hello` gains `private`, `asleep_session_id` and `kept`, and a new SSE frame `LineDropped` names a queued line the server would not send.

### Removed
- **the example workflow** is no longer in the repository.

### Fixed
- **"Always" on an ask raised by a saved page** now trusts saved pages for the rest of the session, as the ask says: no agent is marked by a saved page from then on, so your mode alone decides what you are asked, and `/clear` does not undo it. It used to cover only that exact code, until `/clear`.
- **After a task is done**, the agent's note and the refusal of a second close tell it that a follow-up is answered in its reply, with no task call.
- **Drafter and MTP-only GGUFs** are no longer offered as models.
- **A docker-launched model server's memory** is attributed to its container, not to the docker client.

### Security
- **`run/` is refused** — writes, removals and link sources under any `.localharness/run/` or the config folder's `run/`, other than this session's own scratch, are denied in every mode when the gate can read the path, a word that names the folder through `$HOME` or `$PWD` included. This is defence in depth, not a barrier: an interpreter, `python_exec`, a script, a glob or a path built in a variable is not seen.
- **a move into scratch asks** — `mv`, `rsync --remove-source-files`, `tar --remove-files` and `zip -m` from outside the run into it ask in `guarded`, `trusted` and `auto`, never with an "always", since the folder is deleted at the end; `unattended` allows it like any other ask there, and `read-only` refuses it. Interpreters, scripts and a `tar` whose options have no leading dash are not seen.
- **scratch writes** in a project are judged as the project is; in a session with a project, a run kept outside it (the config or system temp folder) asks in `guarded`, with an "always" that holds for the session and is never written to `grants.yaml`.
- **a project's `.localharness` and `run` are never followed through a link**, and each run folder kept in a project or the config folder carries its own `.gitignore`, so a cloned repository cannot redirect or expose a run.
- **a private session cannot write what a later session would load** — instructions files, `.agents/`, a project's `.localharness/` and the config folder are refused in every mode for the write and edit tools and the shell commands the gate can read, with hard links and `git mv`, `git rm`, `git restore` or `patch` naming one covered. The gate cannot name what an interpreter, a script, `tar -x`, `unzip`, `rsync DIR/ .`, `cp -r DIR/. .` or `make` writes, so this stops the agent's direct writes and a model's mistakes, not an agent set on it, and SECURITY.md lists what a private session does not hide.
- **a private chat on the phone leaves little behind it** — every `/api` reply and picture is `no-store` while it is open, its notifications keep the title and carry a constant body with no chat id, an "always" answered in it is held for the chat, and a line typed into a normal chat is never sent into a private one, or the reverse: the page puts the text back in the composer. The phone's keyboard and dictation, the push service and the notification history are outside the harness and are named in SECURITY.md.

## [0.28.0] — 2026-11-16

**The stuck rule reads the chat: a repeat is a result the model already has.** A call that returns what the model still holds this turn comes back as a one-line pointer instead of the whole text, and asking again after that stops the turn. A scroll that moved the page, or a check that changed or stayed the same after an edit, is never counted, and the old window, thresholds and per-tool rules are gone. A stopped turn says so in plain words, and a stopped helper or reviewer no longer prints an error over a reply that succeeded.

### Changed
- **stuck detection** — a tool result the model still holds from the same call this turn reaches it as `[same result as your identical call N tool results above]`, and the same call repeating after that stops the turn. A check that returns what it returned last time after an edit is never counted; a call cycling back to a result it already returned gets the pointer too, whatever edits came between, but only the same result again with nothing changed stops the turn. The 9-identical-call cap is gone, so a count that changes after each edit is no longer stopped midway. Replayed over 1,646 logged turns: no false fires (9 before) and 143 real repeats caught (98 before).
- **a stopped turn** reads `Stopped: it kept repeating a call — its partial work follows`, with the repeated tool below it, then the partial work. A stopped helper's receipt reads `— stopped early — <why>` and its parent is told `SUBAGENT RUN STOPPED`; a reviewer cut short is noted in `/task show reply`, not on screen; the phone sends one push for a stopped turn.
- **an unchanged page keeps its `fetch_id`** when `web_fetch`, `browser_fetch` or a browser snapshot fetches it again.

### Removed
- **the `stuck_detector` and `recovery_injection` settings** — a config that still sets them loads with one notice naming them.

### Fixed
- A web-researcher scrolling a long page was stopped as stuck while every scroll moved the page.
- The stuck warning printed a second time onto the terminal, and a stopped helper's receipt said `completed`.
- A raw `UserWarning … unknown tool 'skill'` printed on every reviewed reply.

### Known limitations
- A loop whose output never repeats (a ticking clock, a feed, or a page or MCP server whose output keeps changing) is not stopped by this rule: in an interactive session it runs until you press Ctrl-C, use the kill file or set `max_actions` or `max_duration_minutes`; `channels.unattended_max_actions` caps unattended sessions.
- Polling inside one shell command (`for i in …; do …; sleep …; done`) repeats no call and is not seen.
- An edit made through the shell (`sed -i`) does not count as an edit, so an unchanged check after one counts as a repeat. A check that keeps landing on earlier values after edits gets the pointer each time but is never stopped, so a loop that never converges runs until you stop it.
- Repeats whose results differ only by page noise (a rotating sidebar, character-count jitter) are not caught.

## [0.27.7] — 2026-11-04

**Web pages reach your files whole, and a skill says how its work is checked.** A helper can save a page whole into the project instead of retelling it, `browser_fetch` scrolls until a page stops loading more, an agent that has read a saved page asks before it runs or deletes anything, and a skill's `review:` block picks the critics that check work done under it, pointed at the files rather than the reply.

### Added
- **`save_to` on `web_fetch` and `browser_fetch`** — saves the page's whole text under `.localharness/downloads/` and returns a receipt (size, first and last line) instead of a window. Only those two tools write the folder, and running a file from it always asks.
- **asks after reading a saved page** — once an agent has read a page from the downloads folder, destructive commands, inline code, `python_exec`, running a file it wrote since, and writes outside the project ask in every mode; in `auto` and `unattended` they wait as pending for ctrl+y. `/clear` ends it.
- **a skill's `review:` block** — `critics:` and `checks:` in `SKILL.md` replace the usual reply review whenever the skill is loaded. The critics get the steps, the files read, saved or written, and what to check, and read those files before going to the web.
- **every agent loads skills** — the orchestrator and its helpers load a skill by name or by need, one written during the session included, from their own list (by default every skill whose declared `tools:` they hold). A refused load says why and what fixes it.

### Changed
- **`browser_fetch` scrolls** until the page stops loading more (up to 10 s), keeps the first screen when scrolling drops it, and says so when a page was still growing.

### Fixed
- `browser_fetch` failed every call once `web_fetch` gained `save_to`.
- The harness failed to import where `O_DIRECTORY` or `O_NOFOLLOW` is missing; `save_to` refuses there instead.

### Known limitations
- The asks after a saved page are best effort for the shell: a `cd` into the folder before reading or running a file, flags before a script (`bash -x`), and `grep -r` over the folder slip past them, and a plain `rm` of one file does not ask.
- In `unattended`, a write to a protected path such as `~/.bashrc` after reading a saved page is allowed, as it was before.
- The folder rules compare names case-sensitively, so a case-insensitive filesystem can sidestep them.
- An "always" on such an ask works only in `guarded` and `trusted`; in `auto` each pending call needs its own ctrl+y.
- A skill's review applies to a turn that loads the skill; a model that follows a skill from memory gets the usual review.

## [0.27.6] — 2026-11-03

**`/review` reads like `/effort`, and a reply keeps the length you asked for.** The picker is a row of levels with the highlighted one described below it, the level and reply lines are in plain words, and an ask for "three sentences" gets three sentences of answer, not a paragraph about how the agent worked.

### Changed
- **the `/review` picker** — `off  1  2  3  max` on one row, with the highlighted level's description on the line below; the long rows no longer run off the screen. The phone keeps one button per level.
- **plain words** — the levels read "send the draft as written", "check, then fix", "check and fix, twice", "check and fix, three times" and "check and fix until it passes, up to 10 checks"; a reply whose last fix went out reads `◆ reply revised · N points raised`, and the phone titles it `reply ready (revised)`.

### Fixed
- An ask that names a length or a form ("in three sentences", "one line", "briefly") gets the answer alone, in that form: the reply no longer opens with how the agent got there. Every reply speaks to you as "you", never "the person".

### Known limitations
- The form is recognised from a short list of phrasings; an ask that sets a form some other way still gets the path first.
- A small model may still miss the exact count: one live run asked for three sentences and got two.

## [0.27.5] — 2026-11-02

**`/review` sets how hard a reply is checked.** A level is how many times a reply is checked and then fixed: `off`, `1` (the default), `2`, `3` or `max`. Between checks the model fixes what was found, disputes it with evidence, or asks you when only you can unblock it. The network-scan question that took 16.5 minutes on 0.27.2 now answers in 75 seconds at level 1.

### Added
- **`/review`** — a picker over `off 1 2 3 max`; `/review <level>` sets it for the session and saves it as this project's default, kept on this machine in `~/.localharness/project_records.yaml` (a repo cannot set it); `/review show` says what the level does. An unreadable store or a bad value falls back to the machine `task_flow.revisions.reply`.
- **fix, dispute or ask** — after a check the model may end its fix with `Disputed <id>: <evidence>` lines, carried to the next check as unverified claims (a dispute never clears a blocker), or open its reply with `Question for you:` after a blocked check, which ends review and reads `◆ reply asks you`; the phone titles it `reply needs your answer`.

### Changed
- A level is check→fix cycles. Levels 1-3 end on a fix that goes out not re-checked (`◆ reply fixed · not re-checked · N were open`); its last turn also writes the reply in the model's own words. `max` runs up to 10 checks and ends on one. A check that passes ends the loop early. The stall rule is gone.
- `task_flow.revisions.reply` is the level: floor 0 (`off`), default 1, ceiling 10 (`max`). It was 3 rounds that ended on a check.
- The round line reads `◆ root fixing 2 · disputing 1 · 1/2`.
- A shell command draws the `factual` critic only; `recency` joins when the command names a URL or runs `curl` or `wget`, or a web or untrusted tool ran.

### Known limitations
- Levels 1-3 deliver their last fix unchecked by design; the reply line says so, and `max` is the level that verifies its end state.
- The default of 1 rests on one live question on qwen; ux-emulate runs at 1 and 2 on more scenarios and on gemma are next.
- The model writes the dispute and question markers; a small model may not use them, and then the loop runs as plain check and fix.

## [0.27.4] — 2026-11-02

**A reviewed reply reads like the agent talking, and the review flags more than it blocks.** Only a primary or security item under 5 holds a reply back; anything else under 8 is a warning you see. Once the review settles, the model writes the reply itself: how it got there, the answer, then what is worth double-checking. A live network-scan question shaped every item below.

### Added
- **the reply in the model's own words** — after the reply panel passes, or after the last round still blocked, the root gets one tool-less turn to write what you read: a few sentences on its path (the job as it understood it, what it ran or read, a change of course, what checking made it fix), the answer, and a closing `Worth double-checking:` line when points stay open. The harness hands it the facts as data: the job `jtbd` holds, the turn's calls and failures, what you typed mid-turn, the review's outcome and the open points without scores or ids.

### Changed
- **warnings, not blockers** — a primary item (`A*`) or any `security` item under 5 blocks; every other item under 8 is a warning, shown as it lands and carried into a revision, never holding the reply on its own.
- Critics read every tool result of the turn through a content handle headed by its call, not only a delegated agent's; a fact critic no longer scores a command's output it could not see.
- A revision is written to you: the root is told never to mention the review or apologise for the draft.
- A reply still open after the last round says `◆ reply with caveats · N blockers`, and the phone titles it `reply ready (caveats)`.

### Known limitations
- The retelling is one more model call per reviewed reply, and the model, not the harness, writes it: it may restate a fact differently from the reviewed draft. An unreviewed reply, the stop word's included, goes out as it is.
- Review time is unchanged: a shell command still adds `recency`, so a network-scan reply ran three critics a round and took 15 minutes on gemma, under 4 on qwen. Review dials are the next release.
- `◆ reply pass · N notes` counts warnings and notes together.

## [0.27.3] — 2026-11-02

**`localharness start` runs on Windows again.** 0.27.x crashed at start on Windows with `PermissionError: [Errno 13] Permission denied: '<workspace>\.localharness'` before the first prompt.

### Fixed
- **the task flow's filer on Windows** — the filer walked to an agent's task folders by opening each folder as a descriptor (`os.open` with `dir_fd`), which Windows does not support: opening a folder there always fails with EACCES. On Windows the walk now checks each component by path with the same follow rules (the workspace layer follows no link; the machine layer follows only its root and `agents`), and refuses a junction as it does a symlink. POSIX keeps the descriptor walk unchanged.
- Task docs written on Windows are written byte for byte: no `\n` to `\r\n` translation, so a doc's digest and size cap hold as on POSIX.
- The start line about a task folder left on disk no longer stops a start when the folder cannot be read.

### Known limitations
- On Windows the walk checks a path and then uses it, so a folder swapped for a link between the check and the use is not caught as it is through a descriptor on POSIX. Making a symlink there needs the symlink privilege or Developer Mode; a junction does not.
- The unit suite still has POSIX-only tests (mode bits, FIFOs, symlinks without privilege) that fail on Windows; CI runs on Linux only.

## [0.27.2] — 2026-11-02

**Critics that score, and a task the model can open.** Every critic now breaks the work into numbered items, scores each out of 10 and names the change that would take it to 9; a reply goes back only for items under 8, with a score card, and stops revising when the scores stop rising. The model may open a task itself when your message asks for work of several steps. A live session on a long web-research reply shaped every item below.

### Added
- **scored critics** — one shared contract (`assets/critics/contract.md`) heads every critic's role; each critic file holds only its breakdown and its anchors. A line reads `A1 4/10 <item> — <evidence> — to 9: <fix>`, and `?` marks an item the critic could not check, with what would let it.
- **the round index** — each reviewed reply is written whole to `sessions/reply-draft.md`, and `sessions/reply-review.md` keeps every round with its per-critic scores and a diff stat against the round before.
- **the model opens a task** — `task(stage="new", doc=…)` with no task open, or after a finished one, opens a task on the message you typed that turn, at most once a turn, announced as `◆ tN opened by the model` with `/task clear` to remove it.
- **a provenance line** — a delegated agent's result, and the reply critics' brief, carry one measured line naming the stretches of text that share almost no 8-word run with any tool output read.

### Changed
- The `answer` critic is gone: its question goes to `jtbd`, which scores each of your asks, and its honesty check to `factual`, which scores each claim against the source it opens. The reply floor is `jtbd`.
- Critics read the whole reply through a content handle, not its first 4,000 characters, and the brief carries today's date.
- A blocked reply returns with a score card and only the items under 8, told to fix those and keep the rest; the closing sentence lets the root read the files and fetch the pages a finding cites.
- A critic's first answer stands: the nudge that pushed a tool-less verdict into tool calls no longer applies to critics, and an unreadable answer is asked once more.
- `factual` and `recency` on a reply hold the web-researcher's web tools: `web_page_query`, and the browser when its plugin is on.
- Re-fetching a page whose result was evicted from context no longer counts as a repeated call in the stuck detector; it still counts toward the per-turn ceiling.

### Known limitations
- Scores come from a local model reading another: anchors are applied loosely, and a critic may still score an item it did not open.
- The provenance line measures word runs, so a faithful paraphrase reads as the writer's own words; it is a measure for the critics, never a gate.
- The task a model opens takes your latest message as its objective, so a short confirmation ("yes, the second one") becomes the objective; `decisions.md` carries the model's reading.
- A reply that used the web and wrote a file runs four critics a round on the local model; the live gate's research-and-write request ran 25 minutes without finishing. Review dials are the next release.

## [0.27.1] — 2026-11-01

**What the harness prints after `/model` now reads like the harness.** Its own lines print dim and wrap under themselves, a model swap is told as short steps instead of one long sentence, and the `/model` list is one row to a model. What a swap does is unchanged.

### Changed
- **The harness's own lines print dim and hang.** The answer to a slash command, the `◆` notices and the failure lines carry their style on the terminal now: info lines are dim, failures are bold red, a model's name stays bright, and the speed notes keep their green, yellow or red. A line longer than the window wraps two columns in under its first row, and a row that was already indented wraps two columns past its indent, instead of returning to the left edge. A path with no space in it folds at the edge and loses nothing.
- **A swap prints one line per step, as the step happens, with the model named once to a line.** `◆ model launching <name> · a few minutes`, then `◆ model stopped <name> · GPU freed` when something held the GPU, `◆ model ready <name> · <window> window · <speed> t/s measured · <where it sits>`, and `◆ model switched · <url> · tool calling <mode> · context budget refit to <window>`. Nothing the old launch sentence said is dropped: who can reach the server (`every interface, no key`), a launch that runs outside autostart and a first build stay on `launching`, and the saved-default note stays on `switched`. The `Speed: A → B` arrow is gone; the speed prints once, on `ready`. A restart of the managed server says `managed llama.cpp` (or `managed vLLM`) on `launching`, and a swap back from a peer says which peer it stopped; a model already served and a peer already up end on the same `switched` line, which then names the model because no `ready` line did. No line is cut short: a model's name alone can be 57 characters. The window line a server printed after a crash and relaunch keeps its `window:` shape.
- **`/model` is one row to a model.** `1. <name> · serving · active · 125.4 t/s measured` and `2. <name> · llama.cpp · 115,456 window · 104.2 t/s measured`. A model that cannot run reads `– <name> · not offered · needs 40.0 GiB RAM, 16.9 GiB free` with what to do about it on a row under it, and `/model <name>` still prints the whole sentence. The footer reads `/model <name or number> switches · Enter picks from the menu`.

### Fixed
- **A launch line no longer says a model is all on the GPU and has layers on the CPU.** The first claim was the price's plan and the second was the server's measured residency, and each was written without asking the other. The line now says the measured spill when the launched server holds less on the GPU than was priced, and `all on the GPU` with the free figure when it does not. `localharness start` prints the same line.
- **A swap to a model named like its peer no longer prints the name twice in one sentence** (`Switched to X on X`). A name appears once to a line, and the closing line of a launch names none.
- **A swap line shows no credentials from a URL.** A server address written as `https://user:password@host/v1` printed whole on the closing line of a peer switch and a peer launch; it prints as `https://host/v1` now, and on the closing line of every swap.

### Known limitations
- No swap was watched on a real server. The swap lines were rendered through the real terminal channel from the REPL's own swap code, with the server and its processes stubbed, and the `/model` list was watched in a live session; a swap's four lines have not been seen on a real screen.
- The tool calls, results and errors printed around these lines are unchanged: they keep their own colors and indent and do not hang under themselves.
- `localharness model` prints the new rows as plain text, without dim or speed colors. No live run of the phone or an editor backs the new lines.

## [0.27.0] — 2026-11-01

**Critics that read what a tool-using turn wrote, and a task that closes itself.** A reply the model writes without using a tool goes to you as written; when the turn used a tool, the critics read the reply with a full turn each, their findings print as they land, and a blocked reply goes back to the model with its tools for up to three rounds. The task pipeline keeps its output files in a scratch folder, and a small task the model finishes while filing its decisions can close with `done` once the critics pass the result. Two days of live sessions driven as a person shaped every item below.

### Added
- **`done`** — a task the root finishes before any plan closes with `task(stage="done", doc=…)`: the critics read the reply as the result, and when they pass it the result is filed as `review.md` and the task is done; a blocked reply leaves it open and says so.
- **the scratch folder** — a task's output files go under `.localharness/scratchpad/<agent>/t<n>/`, named in the root's note, the worker's brief and the critics' brief; the task folder itself stays the harness's.
- **the exchange on screen** — each critic's blockers and warnings print as they land, its notes as a count, and `◆ root revising · N blockers` before each round; the closing line reads `reply pass · N notes · /task show reply` or `reply blocked · N blockers · /task show reply`.
- **the web pair for the fact critics** — `factual` and `recency` open the web on a reply, so a sourced answer is checked against its sources rather than against the critic's lack of access.
- **a folder on disk** — a fresh start and a wake print one line naming the highest task folder never carried over, whether it finished or not, and `/task` with nothing open prints that line.
- **a ux-emulator role** — `subagents/ux-emulator.yaml`, a person at the terminal that drives a live session and reports what the screen gave them.

### Changed
- A reply the model wrote with no tool call, or with only the `task` or `skill` tools, is delivered as written: no critics, no verdict line. Any other tool call, memory included, brings the critics, chosen by what the turn used; a delegated agent brings both fact critics, since the delegate may have used the web.
- Every critic gets a full turn (24 actions, 10 minutes by default); the floor pair no longer runs at the floor budget, and a critic's text survives a budget stop.
- The tool-less rewrite is gone: on a block the findings return to the root as quoted data and it answers again with its tools, the third round announced as the last and its answer delivered whatever the critics say.
- A review is read as written: tagged lines when the critic kept the shape, otherwise each line by its leading word, prose as notes, `NONE` in any dressing as a clean pass, and a tag followed by `none` likewise.
- Every critic judges the work as the person who asked for it would, against what they typed: a plan's own numbers bind only where the person's words do, another critic's review is never evidence, and length, word counts and formatting are not the critic's to judge.
- The reply panel prints no budget countdown. Task-stage panels keep their bound from the flow cap.
- `PROTOCOL_VERSION` is 12: `TaskComplete` carries `blockers` and `notes`; additive.
- The reply's revisions are three rounds in the stage table, and the `revisions.<boundary>` ceilings are uniform (the default plus two).
- `/task show` on a task closed by `done` heads the doc with its review row; a `/task` verb that breaks prints one line and the session goes on.
- The context manager's floor and compaction records go to `<agent_dir>/context.log`, not the terminal.

### Known limitations
- The critics are a local model reading another local model: they still mention word counts as warnings, occasionally tag a confirmation as a blocker, and once in a while find nothing readable in their own answer. Warnings never block.
- A stuck model hunting a number with repeated shell calls ends the turn with the stuck detector's line instead of a reply.
- The task pipeline runs every stage in one turn until it needs the person or finishes; there is no pause between stages to steer unless the model asks.
- The shell gate's unattended mode runs a command it cannot classify, so a model can start a program through it; a workspace `deny_patterns` list is the refusal available today.
- A vague ask ("fix the bug") in unattended mode can lead the model to edit files before it asks what you meant; `permissions.mode: read-only` for the project is the refusal available today.
- A request to remember a fact can end in a project file: in one live run the model said the `remember` tool was unavailable though the memory plugin was listed.
- No live run of the phone or an editor backs the channel sentences; the terminal runs are the live evidence.

## [0.26.0] — 2026-10-31

**Critics on every answer, and a task pipeline of fresh agents.** Before a reply reaches you, critic agents check it and a reply they block is revised once; `/task new <objective>` runs bigger work as decisions, research, a plan and its steps, each by a fresh agent and checked by critics, with the root calling one unit at a time while you steer.

### Added
- **the reply panel** — every reply the root gives with no tool call is checked before delivery. `answer` and `jtbd` run on every reply, so a hello pays two critics (`jtbd` stands down only for a turn of nothing but `task` calls after a passing panel that included it); `factual`, `recency` and `spec-compliance` join by what the turn did (read files or called an agent, used the web, wrote files). A blocked reply gets one tool-less revision. A `pass` prints nothing; a blocked or unreviewed reply is delivered with one line after it, and `/task show reply` prints the review. The status row and the phone show the running critic and its bound; the classic path and ACP print one line with the critic count and the bound, and the channel's stop word delivers the draft unchecked.
- **`/task`** — the person's verbs, on the terminal, the phone and ACP: `/task new [objective]`, `/task research`, `/task plan [change]`, `/task run`, `/task show [doc]`, `/task accept [doc]`, `/task stop` and `/task clear`. A task's docs live under `agents/<name>/tasks/t<n>/`. The model drives it through the `task` tool, one unit per call, each result naming the next unit. `/task stop` ends the run after the running unit where the terminal's input box reads input. Every line names the unit's own bound.
- **nine critics** — `answer`, `big-picture`, `factual`, `jtbd`, `parsimony`, `quality`, `recency`, `security` and `spec-compliance`, packaged with the harness and holding read-only tools fixed in code. `jtbd` keeps the session's job in `sessions/jtbd.md`.
- **`task_flow`** — a machine-level setting only: the critics a panel adds, revisions, the critic, executor and explorer budgets and `flow_cap_minutes` (default 180, ceiling 360). Every number is held between a floor and a ceiling fixed in code; a value out of range is clamped and named at start.
- **the task and session folders** — a write, delete, move or link the gate can read under `agents/<name>/tasks/` or `agents/<name>/sessions/`, and the removal of `agents/<name>`, is refused in every mode with a line saying how to change the doc instead.
- **bench scenarios** — `26_reply_panel_hello`, `27_task_plan_two_steps` and `28_claimed_without_work` on train.

### Changed
- The `task` tool is rebuilt: it takes `stage` with `doc` or `question`, runs one unit per call, and labels its results untrusted. The old working record, the task packet, `task.json` loading and `AgentLoop(task_context=...)` are removed; an old `task.json` is named by `/task` and removed by `/task clear`.
- The self-check nudge is removed. `localharness config migrate` drops `agent.self_check` from your global files and prints one line when it was on; the root's prompt carries one paragraph on when to run a task.
- `PROTOCOL_VERSION` is 11: `TaskComplete` carries `verdict`, `stage`, `step` and `finding`, and `StatusTick` carries `text`. The phone's push is titled from the verdict and its body is the first blocking finding; nothing is pushed after your own stop.
- A wake from disk begins with no task, while an in-process restart keeps it; `/clear` pauses an open task; a fresh start empties the session docs.
- The terminal strips bidi, zero-width and tag characters from what it prints and neutralises a leading `◆`.
- An agent's `purpose` shows in the `agent` tool's roster, and a skill's frontmatter may carry `purpose` and `tools` (parsed; no dispatch reads a skill's `tools` yet).
- The stuck detector counts a `task` result as progress by its last line and exempts `task` from the identical-call ceiling.
- A paired phone's stop ends the running turn instead of the session, and the classic loop keeps running.

### Known limitations
- No live run: the critics and the pipeline are proven with fake models and the three train scenarios, not measured on a served model.
- The folder refusal is defence in depth, not a barrier: an interpreter, a script, a variable or glob target, `cp -r`, `tar -x -C`, `rsync`, `git checkout` and a non-recursive `chmod` are not covered.
- `config migrate` drops `agent.self_check` from global files only, so a project agent file or overlay that still carries it fails validation naming the key.
- The critics check quality, not safety.
- A timeout's cancel during the reply check propagates, while your own stop delivers the draft unreviewed.
- The phone's status clock shows only when the snapshot carries a phase.
- A hard cancel can leave the unit's files half-edited and nothing reverts them, and a cancel during a panel or an explorer still prints `Turn cancelled.`.
- A task is not picked back up across `localharness start`, a wake from disk or `/task new`.
- The phone and ACP have no stop between units.

## [0.25.0] — 2026-10-29

**Click-through browsing and per-call tool narrowing.** The web researcher can open a public page, click, type into a search box and scroll on it inside the browser plugin's existing sandbox and public-only proxy, and a delegating model can hand a specialist a subset of its own tools for one call.

### Added
- **browser sessions** — with the browser plugin enabled, the web researcher and the search verifier hold `browser_open`, `browser_click`, `browser_type` and `browser_scroll`. `browser_open` returns the page as an accessibility snapshot with element refs; each action returns the updated page, shown from just above what changed, with the rest searchable through `web_page_query`. One session per agent, anonymous: no cookies or storage survive it, and it ends when the agent's task ends (or after 10 minutes without an action). A click or script that would submit a form by POST is stopped and the page left as it was; typing into a password field is refused; popups are closed and their address reported. Every refusal tells the model what to do next. Enabling the plugin is unchanged.
- **`agent(tools=[...])`** — a delegating model can narrow a specialist to some of its own tools for one call, for example the web researcher to the browser tools. Narrowing only removes tools: a name the agent does not have is refused with the agent's tool list, the child is told exactly which tools it holds, and the terminal shows `agent <name> (tools: …) — completed`.

### Changed
- `browser_fetch` drops a form a page tries to auto-submit by POST after loading, and returns the page as loaded.
- The grant gate judges `chunk-summarizer` by its `agents/chunk-summarizer.yaml`, the config it actually runs, and judges a narrowed specialist by the tools it holds.

### Known limitations
- Sites that block headless browsers (measured: reddit, DuckDuckGo's HTML endpoint) return a near-empty page; the tool says so and does not retry.
- Signed-in browsing, screenshots, and `localhost`/`http` pages remain out of scope.

## [0.24.0] — 2026-10-28

**The affordance layer.** The root's prompt carries a short derived map of where its skills and agents live and how they enter a task, and the harness can point the model at a skill the request resembles.

### Added
- **the index** — The root's prompt now carries a short map: the project; where skills live and
  where a new one goes; how the person lists skills and agents; what a delegated agent never has;
  and how skills and agents enter a live task. Measured offline on the reference configs, it raises
  the smallest window each reference config needs from 5,888 to 6,400 tokens.
- **affordance cue** — the harness can point the model at a skill the request resembles. When the
  memory plugin is on, each request is compared, on your machine, with the skills' descriptions,
  using whatever embedding model the memory plugin uses; if one is close enough, by a threshold
  measured on this machine rather than chosen, the model gets one line from the harness naming the
  skill and suggesting it load it, and in the terminal you see one dim line, `hint to the model: skill <name>`. The
  cue never downloads anything; memory's own first use does. From the next start after that model
  is on this machine, the harness measures the cue's threshold in the background, yielding to your
  turns (a few minutes of CPU), and the cue starts once that is done; an upgrade that changes the
  labelled set, or a new embedding model, measures once more.
  There is nothing to run. The model may decline; nothing is loaded or run by the cue. Nothing fires for a skill you name yourself, when
  the model has already loaded the one it would name or it was already cued and that call or hint is
  still in the conversation the model sees, or while the embedding model is still loading, and
  `/<name>` and "use the X skill" work as before. Turning the memory plugin off also turns the cue
  off. `localharness doctor` shows the cue's state. The cue helps in
  some cases and the model may still not pick a skill up on its own; `/<name>` asks it to.

### Removed
- **the unused agent-card lexical scorer** (`score_card`, `route`) — never called; agent routing is
  by name.

## [0.23.0] — 2026-10-25

**The phone switches models.** Settings on the phone lists what `/model` offers and switches with a tap, the pill names the serving model as soon as the session is up, and a switch that starts a model server or restarts the managed one asks first and runs only where the machine allows remote launches. Discord, headless terminals and agent-launched Zed sessions no longer launch a model.

### Added
- **A model list in the phone's settings.** Each row says `active`, the endpoint it runs on, or
  `launches` and what it stops, and a row you cannot pick here says why. A tap on a model already
  served switches at once; a tap during a turn waits for it. Typing bare `/model` opens the list,
  and `/model list` still prints the full text.
- **A launch from the phone asks first.** A cold launch or managed restart shows one question
  naming what it stops for every client, with `Launch` and `Cancel`. `Launch` is one tap that the
  server takes only as a second request carrying a single-use token, and what a wait can change is
  checked again before anything stops. The state chip shows the launch while it runs, and the list
  says whether it landed.
- **Mobile protocol 9.** A `ModelSwitched` event on every switch from any surface (also written to
  the session's event log), an `Activity` frame for launch progress, `Hello.model`, `model` in
  `/api/health`, and `GET /api/model`, the list as data (bearer only). All additive: a client
  written against 8 ignores them.

### Changed
- **Discord, a `--no-input`, piped or agent-launched terminal, and a Zed session the agent
  launched no longer launch a model.** At the default setting too, a `/model` pick that starts a
  model server or restarts the managed one gets one line pointing at the terminal (or the phone
  app); switching to a model already served works as before.
- **`channels.remote_unattended: false` now also refuses launches.** A cold launch or managed
  restart from any channel it limits gets one line naming the setting before anything is stopped,
  and the phone's list marks those rows `launch from the terminal`. Switches to a model already
  served are not locked.
- **The terminal's `not offered:` lines keep their fix.** A reason no longer stops at its first
  ` — `, so the line ends with what to change, as the phone's list row does.
- **A Strata install that no longer passes the owner and mode checks is named by its directory's
  name only**, in the `/model` list and in the launch-time refusal.
- **A managed restart that does not land leaves the session where it was.** A restart begun from a
  peer that fails, or is cancelled before the peer is stopped, puts the session back on that peer;
  one interrupted after the stop leaves it bound to the stopped peer, so the next turn fails and
  `/model` relaunches. When the managed server is left down, the line says you are still on the
  endpoint you were using. Before, the session was left bound to the primary.
- **The footer chip shows the model's short name**: a model named by its weights path shows the
  file name.
- **A pick of a model on another endpoint goes through while the bound server's reply is not
  understood**, so a healthy peer is the way out; other picks still get the "wasn't understood"
  line.

## [0.22.1] — 2026-10-25

**Project agents.** An agent file in a project's `.localharness/agents/` is now listed to the model and in `/agents` as soon as it is used or created, the agent tool tells the model about both the project and machine directories (the machine one as the session actually reads it) (and says when a session has no project layer), `agent create` and the in-session creation flow share one writer that never writes through a link and refuses a symlinked file, the in-session flow saves to the project when one is bound (say `machine` to change it), and `localharness agent list` shows each agent's origin and what a project file shadows. Project agents keep their narrowing: permissions can only tighten, and a specialist gets no MCP servers of its own.

### Added
- **`localharness agent list`** shows an Origin column (`project` or `machine`) and, under the
  table, a dim `shadows <path>` line for each project agent file that hides a machine one. Every
  agent file that does not load is one line on stderr naming the file, why and what to do;
  `--json` adds `origin` and `path` to each entry, and `shadows` when it hides one, and stays one
  array on stdout.
- **A line when project agent files sit unread** because `--config-dir`, `LOCALHARNESS_DIR` or
  `LOCALHARNESS_HOME` replaced the configuration: `localharness agent list` prints it for all
  three, `localharness start` only for `--config-dir`.
- **`/agents`** marks each agent `(project)` or `(machine)`, lists the agent files that do not
  load under the roster (twenty at most, then a pointer to `localharness agent list`), and with
  no agents names the directories it searched.

### Changed
- **The in-session creation flow names the file before it saves.** With a project bound it asks
  `Save to <project>/.localharness/agents/<name>.yaml? yes / machine / change / cancel` and says
  when that file will shadow a machine agent of the same name; an answer it does not take prints
  the ones it does, and a save the writer refuses (the file exists, or is a link) says why and
  goes back to the description instead of ending the flow.
- **`localharness agent create`** writes through the same writer: an existing agent or a
  symlinked agent file prints `cannot write <path>: <reason>`.

## [0.22.0] — 2026-10-24

Skills: procedures the model loads when a request matches, and a bundled `skill-creator` that writes the next one with you. A skill is procedural memory, knowing how kept apart from knowing that ([Cohen and Squire 1980](https://doi.org/10.1126/science.7414331)); its description is the cue a situation is recognised by (Klein's recognition-primed decision, 1993), its body a script of steps (Schank and Abelson 1977), and writing one from a worked session is knowledge compilation ([Anderson 1982](https://doi.org/10.1037/0033-295X.89.4.369); Soar's chunking, [Laird, Rosenbloom and Newell 1986](https://doi.org/10.1023/A:1022639103969)). The format is the open [Agent Skills](https://agentskills.io/specification) one. In one study open-weight models triggered the right skill on only about a third of tasks ([Skill-Use](https://arxiv.org/abs/2608.04828)), so `/<name>` is the sure way in.

### Added
- **skills** — procedures the model loads when a request matches. A skill is a directory holding a
  `SKILL.md` (Agent Skills format; only `name` and `description` are honoured, and `allowed-tools`
  grants nothing) under `.localharness/skills/`, `.agents/skills/` (beside `.localharness/`),
  `~/.localharness/skills/` or the bundled set. The base prompt lists them in one line each under a
  fixed 1,300-character description budget, a project's skills fenced as the project's own text; the
  root's new `skill` tool loads a body by name and holds it in view for the turn, and,
  while a task is live, for the sitting where the four-reference limit allows, and anything it leads
  to meets the same gates. `/<name>` asks the model to run a skill; `localharness skills` lists what
  was found and why anything was skipped. The bundled `skill-creator` writes the next one with you;
  the user and project skills directories are protected paths, so each file it writes is an approval
  that cannot be saved as "always" (denied in read-only mode, allowed in unattended). The listing counts toward the
  window floor.
  The model may not pick a skill up on its own; `/<name>` asks it to.

### Changed
- **An "always" given to a bare `localharness` command no longer covers its subcommands.** Each
  subcommand is now its own signature (`localharness <subcommand>`), so an old bare `localharness`
  "always" grant is asked again, once per subcommand; the bare command alone keeps its grant.
  `localharness skills` is read-only and never asks.

### Removed
- **`context.microagents`** — declared but never read by anything; a config that
  still sets it now fails validation naming the key path: delete it.

## [0.21.1] — 2026-10-24

The installed phone app shows a "can't reach your box" page instead of a white screen when the box is unreachable.

### Fixed
- **The installed phone app no longer white-screens when the box is unreachable.** When
  `localharness mobile` isn't running (or the box can't be reached behind its proxy), the phone's
  service worker serves a "can't reach your box" page — with a Retry button, and a quiet poll that
  reloads on its own once the server answers again — instead of iOS's blank standalone screen. The
  worker still never caches: a reachable server always serves the live page.

## [0.21.0] — 2026-10-24

`/plugins` opens Plugins inside the session, and two Ctrl-C behaviors change.

### Changed
- **A stop signal sent to localharness from outside — an IDE stop button, a supervisor,
  `kill -INT` — now quits localharness as `/quit` does instead of being ignored (on Linux or
  macOS; not when the signal was already being ignored when it started).** A turn in flight is
  cancelled. If you need such a signal to be ignored, start localharness from a script that runs
  `trap '' INT` first (`nohup` does not help — it ignores a different signal). Inside Plugins the
  same signal only cancels the current step; a second signal during the shutdown aborts the
  shutdown.
- **In a plain-terminal or piped run, where Ctrl-C is the only input, pressing it a third time
  while a turn is still stopping now quits localharness; before, it showed 'Turn cancelled.' again
  and kept running.** In the normal input-box session Ctrl-C is a key and is unchanged.
- **/plugins on a terminal now opens Plugins instead of printing the list: pick a plugin to enable
  (it installs what it needs after one consent and asks its setup questions in one go), configure,
  re-run setup, or disable.** Closing Plugins restarts the session once if a running plugin
  changed — your conversation is kept. The typed `/plugins enable NAME` now also installs a
  missing package after a consent, and `localharness plugins` still works.

## [0.20.5] — 2026-10-21

One Plugins line: loaded, unconfigured, and not-enabled plugins all share a single banner.

### Changed
- **Plugins banner consolidates all plugin states.** Loaded (sage), unconfigured (white + dim
  config-key hint), and not-enabled (white + dim `/plugins` pointer) plugins now render on one
  line. The separate "i N plugin available, not enabled" info line and the amber
  "plugin X: unconfigured" warnings are gone.
- **Tool-count warning fires once per agent.** The registry's >15-tool context-degradation
  warning no longer repeats every turn; it fires once per agent per registry instance.
- **Capability-floor warning shortened.** A plugin tool the root cannot hold now reads
  `name (plugin X) held by delegates only` instead of a full ingest-declaration sentence.

## [0.20.4] — 2026-10-21

The tool hue moves from the brand green to sage.

### Changed
- **Tool calls render in sage green, not the brand accent.** Tool calls, the startup tool count
  and the burst-counter lines now wear sage (`#9CAF88`) instead of the brand green (`#56DC85`).
  This undoes 0.20.3's deliberate merge of tool into the agent hue; tool and agent are again
  told apart by color, not just form. The mobile channel's tool rows match.

## [0.20.3] — 2026-10-21

The tool hue in the terminal moves from purple to the brand green.

### Changed
- **Tool calls render in the localharness green, not purple.** Tool calls, the startup tool
  count and the burst-counter lines now wear the brand accent (`#56DC85`, the same green as the
  wordmark banner and the logo) instead of the old purple. This deliberately makes the tool hue
  share the agent hue; tool and agent stay tellable apart by form — the `◆ tool · arg` line and
  the dimmed result — not by color. The mobile channel's tool rows match, so the phone and the
  terminal agree on the hue.

## [0.20.2] — 2026-10-20

Plugin defaults, the spec move and `/clear`.

### Added
- **`/clear` starts a fresh conversation without leaving the session.** Parked calls are denied, this
  sitting's compact.md is not reread and the terminal's context meter resets; the model, settings,
  memory, the task record and the session id stay. The phone protocol is 8 (a new additive event;
  older pages ignore it).

### Changed
- **Mobile and dispatch are off until you turn them on,** like image and the browser;
  `localharness plugins enable mobile` and `localharness plugins enable dispatch` bring them back. An
  install that relied on the old default and never set them loses `localharness mobile` and
  `start --channel discord` on upgrade until it runs that one command; the plugins' own settings are
  kept. Memory and autoresearch are the only plugins on by default.
- **The design specs left the public tree.** The README, the examples and the plugin pages point at
  the user docs and the source. The spec-bound convergence checks went with them (the plugin API
  version pin stays in the plugin API tests).

## [0.20.1] — 2026-10-20

Review fixes to the `browser` plugin and its docs.

### Fixed
- **A host name the resolver cannot encode no longer crashes the checking proxy.** It is refused as
  unresolvable, the same as any other name that does not resolve.
- **The Chromium download shows Playwright's progress.** The installer now inherits the terminal, and
  a failed install reports the installer's exit code.
- **A platform with no readable process list says so.** The not-available line and the doctor row
  name that, instead of reporting a failed reach check.
- **The profile sweep spares a live browser whose profile path contains a space.**
- **A machine with no home directory still starts,** and the setup help falls back to a plain cache
  label. Elsewhere the help names the cache folder Playwright will actually use.

### Changed
- **The browser plugin is documented as Linux and macOS only,** because the launch check reads the
  browser's command line.
- **The install line says a reinstall keeps only the extras it names,** in the README and the changelog.
- **SECURITY.md names the AppArmor route for the browser:** it grants user namespaces to one path, and
  the profile needs a reload after an upgrade moves that path.
- The README and the plugin page link to the plugin's page on localharness.dev.

## [0.20.0] — 2026-10-19

**browser** — a sixth bundled plugin, off by default. `localharness plugins enable browser`
downloads Playwright's headless Chromium (asked first, with its size and source) and gives the web
researcher and the search verifier `browser_fetch`: an https page opened in a real, sandboxed
headless browser, its JavaScript run, its text returned in `web_fetch`'s shape (paged, retained,
searchable with `web_page_query`). The browser reaches public addresses only — the same rule as
`web_fetch`, applied to every request the page makes through a checking proxy the plugin runs and
verified at every launch — and holds no cookies, profile or storage between calls. The private
allowlist stays `web_fetch`'s. Needs `localharness[browser]`.

### Added
- **The `browser` plugin (off by default; needs `localharness[browser]`).** Install with
  `uv tool install 'localharness[browser]'` (name the other extras you use too: a reinstall keeps only
  the ones it names), then `localharness plugins enable browser`, which asks
  `Download Playwright's headless Chromium now? About 100 MB from Playwright's CDN; it runs as a
  program on this machine (sandboxed by default).` and runs Playwright's own installer
  (`playwright install --only-shell chromium`). Settings: `browser.idle_close_s` (default 120) and,
  machine-level only, `browser.executable_path` and `browser.sandbox`. Its page is
  [docs/plugins/browser.md](docs/plugins/browser.md).
- **`browser_fetch`.** Held by the web researcher and the search verifier after `web_search`,
  `web_fetch` and `web_page_query`, and by an agent you define through `tools.add: [browser_fetch]`;
  never by the root. https only; a new browser context per call with no downloads and no service
  workers; images, media and fonts not loaded; the page's `load` event plus half a second, at most
  30 s; the text cut inside the page to 4,000,000 characters before it reaches the harness; each
  failure is one fixed line ending in one action.
- **A checking proxy, proven at every launch.** Every connection Chromium opens is a `CONNECT` to a
  loopback proxy with per-launch credentials, judged by `web_fetch`'s public-address rule with the
  private allowlist off and dialled to the checked address. QUIC is off, WebRTC is kept to proxied
  UDP, crash dumps are off. A launch must pass a loopback canary and a command-line check before
  any page, or `browser_fetch` stays off.
- **Four `doctor` rows.** `browser-package`, `browser-binary`, `browser-launch` (with the Linux
  libraries hint) and `browser-sandbox` (with the AppArmor and `browser.sandbox` hint).

### Changed
- **The phone's permission prompt labels a tool untrusted from what it declares**, so a plugin tool
  that ingests web content is labelled like the three built-in web tools, which were the only ones
  it labelled before.

### Known limitations
- `permissions.ask.network_hosts` asks once per page, not for each host the page loads from.
- Data out is wider than `web_fetch`'s one GET: a page can send requests by any verb to public
  hosts.
- The terminal prints `browser_fetch` as its own tool line and gives its result no "web results —
  UNTRUSTED" close note; its result takes the context store's generic large-result eviction; and
  the bench's ask-rate replay counts it as an undeclared family.
- Where Chromium's sandbox cannot start (Ubuntu 23.10 and later, without an AppArmor profile for the
  headless shell) `browser_fetch` stays off until you add one or set the machine-level
  `browser.sandbox: false`. The profile names the headless shell's path, which carries the build
  number (`chromium_headless_shell-1248` for Playwright 1.64.0): a Playwright upgrade that changes
  the build leaves the profile pointing at a binary that no longer exists, and `browser-sandbox`
  fails again until the profile is rewritten for the new path and reloaded.
- Live runs, on the reference box. The live reach test ran against Playwright 1.64.0
  (`chromium_headless_shell-1248`, Chromium 156.0.8078.4) with the sandbox on, through an AppArmor
  profile for the headless shell on Ubuntu 26.04: `7 passed in 5.74s`, with `doctor` showing
  `browser-package`, `browser-binary`, `browser-launch` and `browser-sandbox` passing. The live-model
  check ran against `qwen-27b-swift-1.5` (Qwen3.8-27B Swift 1.5 NVFP4-Q8mix, llama.cpp build
  `b11435-43fe9c642`): `1 passed in 7.13s`; the model's next call after `web_fetch` came back with
  its low-text note on a client-rendered page was `browser_fetch` on the same URL. That is one run,
  one model and one page, not a rate. A newer Playwright 1.x launches with the same launch checks
  but has not been through the live test.
- 0.19.3's known limitations stand.

## [0.19.3] — 2026-10-19

A working record left by a previous session no longer follows you into the next one.

### Changed
- **A previous session's working record is paused.** At session start the record on disk is loaded
  paused: it is out of the model's context, and a turn is not written into it, until the model
  resumes it through the task tool (`show` lists it as `paused since <date>`, `resume` brings it
  back, and starting new work replaces it). A bare "hello" gets no record and no rewritten "latest
  human request". The system prompt says to look for a paused record only when the person asks what
  work is here or to pick it up.

### Known limitations
- The pause is a session gate, not a relevance gate: nothing ages a record out, and the model
  decides when to look. 0.19.2's known limitations stand; the live rows wait for the owner's run.

## [0.19.2] — 2026-10-18

`/model` lists launches, not names: every entry is priced by the planner, says its runtime, where
its weights sit and its window, and a file that is not yet a record is set up on the way after one
question. The dense 27B no longer dies at its trained window: a compute reserve sits beside the 10%
margin, and a launch that would leave layers on the CPU says so on its line. A sliding-window model
(the gemma 4) is priced by the KV its layers hold, not by the full-attention figure that refused it.
Strata, the pinned-experts engine for Flash-Next, is the runtime table's fifth row: a person's
install beside the shards is sensed, fingerprinted and launched through the same keyed, loopback,
verified-stop path as the others, with its config copied through an allowlist. The security docs
and the specs say all of it. Spec 22 §10-§13, §16.

### Added
- **`/model` as launch plans (spec 22 §10).** One builder (`plan_entries`) makes the list the REPL,
  `localharness model` and the picker show: numbered entries are only what this box can switch to
  now, each `<runtime> · experts in RAM · <window>` as the planner prices it (`vLLM · 100,864`,
  `llama.cpp · experts in RAM · 262,144`); a file or checkpoint that is not yet a record is listed
  `(not set up)` and set up when picked (`Set it up and switch?` once, the record shown first); what
  cannot launch is a `not offered: <name> — <reason>` line, with the planner's refusal as the reason
  (the gemma 4 at its full-attention price was one; it is now offered at its sliding-window window).
  A serving endpoint's extra registry names are no longer pickable. A model under a unit of your
  own is said once, when it changes: `<name> is served by <unit> (pid N) …`.
- **Hugging Face snapshots resolved by contents.** A cached repo is listed by what its snapshot
  holds (a vLLM checkpoint, a GGUF set, or neither), walked with `lstat` under the repo's `blobs/`;
  `config.json` and `tokenizer_config.json` are read under a cap with `json.loads` only; an
  `auto_map` in either is `not offered: needs trust_remote_code` (the harness never passes
  `--trust-remote-code`); the launch passes the verified snapshot directory with `HF_HUB_OFFLINE=1`.
- **The compute reserve and the spill clause (spec 22 §7.4, §7.5).** `autosense.compute_reserve`
  (3.0 GiB, machine-level) is held back beside the 10% margin, measured on 0.19.1's live morning
  where the dense 27B's projector buffer failed at its trained window: the Swift 27B at 30.2 GiB free
  now plans 209,920 where 0.19.1 planned 262,144 and died at load. A llama.cpp launch with no
  hand `-ngl` reads the GPU after its window probe; layers the server kept on the CPU end the
  launch line ` — N GiB of layers on the CPU, decode will be slow` (the 10 GiB class and up).
  Every refusal names a remedy in the community's order: a q8_0 KV cache, MTP off, a smaller quant.
- **Sliding-window KV pricing (spec 22 §7.1).** A model whose attention alternates full and
  sliding layers (the gemma 4) is priced per layer kind; the gemma 4 31B Q4_K_M plans 152,832 on the box's card where the full-attention figure refused it
  (183,552 with `-np 1`). vLLM's sliding layers are priced the same way.
- **The vLLM first-use build line.** A vLLM launch whose kernels are not yet built for the card
  says so on its launch line and runs the build under `MAX_JOBS` set to half the CPUs unless the record sets it (0.19.1's
  live morning froze the desktop building on every core).
- **Strata (spec 22 §11).** `runtime: strata` is the table's fifth row. A record names the install
  (`engine_dir`) and one of its configs (`engine_config`); the harness senses the install beside
  your shards (`autosense.strata_dir`, machine-level, else `~/Strata` or `~/src/Strata`), lists
  `· Strata available: /model <name>-strata` on the Flash-Next entry, sets the record up with the
  same one question beside the llama.cpp preset, prices the launch (the experts pinned in RAM with
  Strata's 10 GB headroom beside the system reserve; the dense layers, projector and KV at the
  config's `--kv` on the GPU; the window from the record's `context:` or the config's
  `--max-context`, never below the floor), launches `<engine_dir>/.venv/bin/python serve/server.py
  --engine strata --config <copy> --port <port> --host 127.0.0.1` from the install with the key only
  as `STRATA_API_KEY`, waits on `/health` `loaded`, and says `window: 65,536 · Strata · experts
  pinned in RAM (40.0 GiB) · one request at a time`. A load death relaunches once (a config window
  halved, never under the floor; a record's pinned `context` at the same window) after re-checking
  the recorded files; a second death says `Strata could not load <name> twice; its low-RAM setup
  (setup.sh --low-ram) or the llama.cpp preset may.` with the engine log's tail. `/effort` maps onto
  Strata's `reasoning_effort` (`max` sent as `high`); `model --script` prints the launch as a
  here-document that writes the same copy; the autostart unit's `serve` runs it from the install;
  `doctor` has a `Strata:` row and prints the project's install command for you to run yourself
  (the harness never runs Strata's installer).
- `doctor`'s `Tuning:` row ends `serving now: mtp on/off` read from the live process; a swap's
  receipt names a retry recorded during it; `confirm_launch` stamps where a checkpoint was served.

### Changed
- The remembered launch date prints as the local calendar date. The resume clause (`your last
  /model choice`) rides the launch line and is gone from the attach. `start` senses first and
  probes capabilities only when the selected record's address answers. The library ranks models by
  the larger window, then the fewer GPU-resident bytes. The catalogue has 249 models.
- The engine-config dispatch is one predicate on the runtime row (`has_engine_config`); specs 08,
  10, 13, 16, 19, 20 and 22 are amended at spec 22 §12's places to what shipped.

### Security
- **Strata runs only what you confirmed.** `serve/server.py`, `engine/strata` and the config are
  fingerprinted (SHA-256, re-hashed when a file's size, inode, modification time or change time
  moves) under thirteen launch keys (`engine_dir`, `engine_config` added) and re-checked at every
  launch and before the one retry; the install's directories and files are owner- and mode-checked
  (`.venv/bin/python` a regular executable, or a symlink whose target is owned by the user or root
  and not group- or world-writable); the config reaches Strata only as a copy built through an
  allowlist of keys, flags and paths (under the install, its data folder or the model's folder,
  which may not be `/`, your home or world-writable; values with `$`, backticks, `%`, a NUL byte or
  a URL scheme refused; a repeated `--max-context`, `--native` or `--kv` refused; `--max-context` at
  most nine digits and at least 1) into the protected `strata/` folder (the twelfth protected
  entry); `STRATA_SKIP_SHA256`, `STRATA_PREBUILT_URL`, `STRATA_SOURCE`, `STRATA_EXECV` and
  `HF_ENDPOINT` are dropped from its environment; `engine_dir` and `strata_dir` must be absolute;
  the stop is proven from `/proc` before every signal and signals the parent first. SECURITY.md's
  Strata entry names what runs, what is checked, what is hashed, what the copy allows, what the
  environment loses, and what stays open (the rest of Strata's tree, the interpreter's link target,
  the `latest` engine release checked only against a same-origin size and SHA-256, Swift's shards
  unhashed, the copy and the model folder's links between the harness's check and Strata's open).
- The HF snapshot walk, the `auto_map` refusal and `HF_HUB_OFFLINE=1` are stated; `MAX_JOBS` is
  capped; the tensor-table cross-checks and the one halved retry bound the one optimistic window.

### Known limitations
- **No live row ran for 0.19.2.** 0.19.1's live run on the reference box (2026-10-17) is the last
  measured one; the figures above (the gemma 4's 152,832 and 183,552, Flash-Next's 40.0 GiB of experts,
  the Strata launch line) come from the unit suite's fixtures copied from that box, not from a launch.
  Spec 22 §15's rows 8-12 and 18 (Strata: the listing, the set-up question, the launch and its line,
  `start` on the record, the stop with no engine child left, a dead engine under a living parent) and
  13-17 (the dense 27B at its trained window under the compute reserve, the gemma GGUF launch, the
  NVFP4 vLLM set-up under `MAX_JOBS`, the spill clause, the foreign unit) wait for the owner's run:
  there is no Strata install on the box, and a swap would have stopped the server a person was using.
- `swap_refusal` prices a Strata target's RAM before the incumbent stops, so a pinned-RAM
  incumbent (a second Strata, a `--no-mmap` launch) can draw a RAM refusal that stopping it would
  have cleared; the refusal stops nothing and names the incumbent.
- The unit path and the reconnect loop show no engine log on a Strata death. A pinned `context:`
  record relaunches once at the same window on a load death. `/effort show` prints the level as
  set (`max` is sent to Strata as `high`). Strata's own API has had no outside audit.
- The floor counts the system prompt and tool schemas; the vLLM reference rows still download the
  whole repository, unpinned. One harness-launched server per config dir.

## [0.19.1] — 2026-10-17

A launch is priced from the model's own tensor table, a model that fits nowhere is refused in one
sentence before anything stops, one number says how small a window the harness can run in and
nothing runs below it, and a child runs in the parent's live window. 0.19.0's first morning on the
reference box (an RTX 5090, a 125B MoE and two dense 27Bs) found four defects behind "auto sense
for model configs needs way better optimization": the fit priced only all-weights-on-GPU, so the
MoE launched with no `-c` and llama-server's `--fit` shrank it to 4,096; nothing refused a window
the harness cannot run in; a child kept the window its runner was built with; and `/model` listed
names, not launches. This release fixes the first three (spec 22 §6-9); `/model` as launch plans,
the foreign-unit sentence and Strata follow in 0.19.2 (spec 22 §10-11, §16). Spec 22.

### Added
- **The fit planner (spec 22 §7).** A llama.cpp launch is priced from the GGUF tensor table: the
  dense weights, the projector and the KV of the attention layers on the GPU, a compute margin
  (`autosense.compute_margin_ratio`, 10%), and the experts of an MoE in RAM when the GPU does not
  hold them and RAM does (`autosense.unified_reserve_ratio`, 15% of RAM, kept for the system). The
  plan carries `-c` whenever it priced a window and `--cache-ram` from what RAM has left;
  `--fit-ctx <floor>` only where it cannot price. On the box Flash-Next (125B MoE, IQ3_XXS) plans
  `-c 262144` with 40.0 GiB of experts in RAM where 0.19.0 came up at 4,096. A vLLM checkpoint is
  priced from its `config.json` and safetensors sizes (`--max-model-len 100864` for the NVFP4 27B).
  KV is priced per attention layer (a hybrid model's linear-attention layers hold none, drafting's
  share included), so the dense 27B's fit is no longer a quarter of what free memory holds. The
  table is cross-checked (expert count, attention layers, bytes in file); one that fails prices as
  the whole file, as before.
- **One refusal sentence, before anything stops.** A model that fits nowhere is refused at plan
  time: `<name> cannot run here: its experts need 40.0 GiB of RAM and only 22.2 GiB is free beside
  the system's reserve — close something that holds RAM, or pick a smaller quant.`; the GPU, an
  unreadable `/proc/meminfo`, a hand `-ngl` that turns `--fit` off, and vLLM weights beyond the
  GPU each have theirs. A record that pins its window (`context:`, `-c`, `--max-model-len`) keeps
  it and still gets the refusals that do not depend on it. A swap plans the target against the
  memory it will have (free plus what the incumbent holds) before it stops anything; a refused
  swap ends `<incumbent> keeps serving.` `doctor`'s `Tuning:` row and `model --script` price the
  same way.
- **The harness window floor (spec 22 §8).** `harness_floor` is the smallest window from which
  the root's fixed part (system prompt plus tool schemas) fits at the compaction target at every
  larger window; on the box the live root floors at 13,824 and the `web-researcher` at 2,560. A
  priced window or a record `context:` below it is a refusal; `start` and an attach exit 1 before
  any turn (`… serves a 4,096-token window and the harness needs at least 13,824 — raise its -c,
  or stop the unit and let the harness launch it.`); a swap whose server came up below it is
  rolled back and the incumbent restored; `serve`, `model --script` and `doctor` plan under it.
  The floor is cached in `<config_dir>/server-floor.json` (a protected entry, read as at least
  1,024, only ever raising the live figure) for `start`'s launch before the registry exists.
- **A child runs in the parent's live window (spec 22 §9).** The subagent runner reads the root's
  window at every spawn, so after `/model` the next `agent` call sees the new window, not the one
  the runner was built with; a child whose own floor exceeds the window is not run:
  `web-researcher needs an 8,448-token window and the server serves 4,096; not delegated.`
- **The launch line names where the weights live:** `window: 262,144 · experts in RAM (40.0 GiB)
  · dense, projector and KV on the GPU (8.5 of 30.2 GiB free)`, `window: 131,072 · all on the GPU
  (22.7 of 30.2 GiB free)`, `window: 100,864 · vLLM · all on the GPU (…)`; `(after one retry at
  -c 131,072)` when the halve-once retry landed it. `doctor`'s `Tuning:` row carries the per-tensor
  figures (dense, experts, token tables read through `mmap`, prompt cache, RAM reserve) or the
  refusal.
- **One runtime table (spec 22 §6).** `provider/runtimes.py` holds every runtime's answers
  (strategy, unit servability, label, key environment, probe, price, facts, record fields); no
  `runtime ==` comparison remains outside it, and a structural test keeps it so.

### Changed
- The GGUF reader moved from `agent/gguf_header.py` to `provider/gguf_header.py` and reads the
  tensor table under caps (65,536 tensors, names of 256 bytes, offsets strictly increasing, aligned
  and inside the file; a sharded file's shards from its `-of-N` name).
- The halve-once retry halves to `max(floor, fits // 2)` and is skipped when that is below the
  floor; the ledger remembers the shape as before.
- **`model --script` carries the plan's `-c`.** 0.19.0 left it to llama-server's `--fit`, which
  aborts under a hand `-ngl` (the launch then runs at the trained window and dies) and otherwise
  shrinks the window to what the server guesses; the script now runs exactly what `start` runs.

### Security
- The computed launch numbers (`-c`, `--cache-ram`, `--max-model-len`, `--fit-ctx`) are derived
  from the header and tensor table, `config.json` and the machine's memory, bounded by the trained
  window and the floor; the knobs (`kv_cache_type`, `draft_mtp`, `draft_p_min`) still pick among
  closed values. A hostile tensor table fails the cross-checks and prices as the whole file. RAM
  pricing fails closed: an unreadable `/proc/meminfo` refuses experts in RAM. `server-floor.json`
  joins the protected config-directory entries. SECURITY.md names each.

### Known limitations
- **Live verification on the reference box ran on 2026-10-17** (spec 22 §15 rows 1, 4 and 7, and
  the vLLM peer of row 2 on a hand-written record): Flash-Next launched through the planner at
  262,144 with its experts in RAM, a turn and a delegated turn ran on it with no floor incident, the
  round trip back to the 27B and a delegated turn ran, and decode at the relaunched window read
  109.6 t/s against 116.0 before the swap. The 27B's first relaunch at the trained 262,144 died at
  load (`cudaMalloc failed: out of memory` on the 884.6 MiB projector buffer) and the retry landed
  it at 131,072, remembered for the next launch: the 10% compute margin is about 0.9 GiB short for
  a dense model at its trained window, measured at about 2.7 GiB of overhead beyond the priced
  bytes. A margin keyed to the model's shape is 0.19.2's (spec 22 §16). The vLLM peer priced the
  NVFP4 27B (`--max-model-len 101376`, `reasoning qwen3 · tools qwen3_coder`) but its server never
  came up: flashinfer's first-use kernel build for the card compiled on every core and froze the
  desktop, so that row, the gemma, foreign-unit and Strata rows wait for the phases that add them.
- `/model` still lists names (an entry that cannot launch is refused when picked, not before),
  and spec 20's live-run questions (the resume clause, the first-run ranking) are open until
  0.19.2.
- The floor counts the system prompt and tool schemas; the memory block and workspace
  instructions sit beside it, so a window just above the floor compacts early.
- The vLLM reference rows still download the whole repository, unpinned, and a cached directory
  is accepted by name. A record's `env:` values print as written in `--script`. One
  harness-launched server per config dir.

## [0.19.0] — 2026-10-16

A model `init` discovers now launches tuned, and a fresh box is one command. The KV cache type,
MTP drafting and the vLLM parsers are derived when the server launches, the model's own sampling
is no longer overwritten on every request, and `localharness start` serves whatever is serving,
honours `--preset`, and brings back your last choice when nothing is. Autostart is
`localharness model --autostart on`, the launch is readable as a script
(`localharness model --script`), and `localharness start` on a box with no config finds a model
or offers one to fetch, sets up every model it found on one Enter, and finds a model that arrives
later. The job, in one sentence: fresh computer, download localharness, run `localharness start`, and it
runs you through it. A 0.18 config loads unchanged and a hand-run
server keeps working. Spec 20.

### Added
- **KV cache type and MTP drafting are derived at launch (spec 20 §6).** A llama.cpp preset with
  no cache type set gets `autosense.kv_cache_type` (default `q8_0`) for K and V, and a GGUF with
  `nextn_predict_layers` of 1 or more gets `--spec-type draft-mtp --spec-draft-p-min
  <autosense.draft_p_min>` (default 0.6) unless `autosense.draft_mtp` is false. A record field
  (`speculative: off | draft-mtp`, `cache_type_k`/`cache_type_v`) or a flag in `extra_args`,
  `env:` or `config_ini`, in any spelling, wins over the derivation; the fit prices both, drafting
  context included. `kv_cache_type: f16` with `draft_mtp: false` restores 0.18's launch.
- **vLLM parsers.** A vLLM preset with no parser set gets `--reasoning-parser`, `--tool-call-parser`
  and `--enable-auto-tool-choice` from the checkpoint's `config.json` `model_type` (one table:
  `qwen3`, `gemma4`, `glm4_moe`, `deepseek_v3`, `gpt_oss`, `llama`, `mistral`, `kimi_k2` and their
  variants). No match derives nothing. `reasoning_parser` and `tool_call_parser` on the record
  pin a value, and `off` pins one side off.
- **The launch line names what was derived**, in its existing parenthesis:
  `Managed llama.cpp is not running — starting it (kv q8_0 · mtp (1 layer); model load can take
  several minutes)...`, and `reasoning qwen3 · tools qwen3_coder` on vLLM.
- **One remembered retry.** A launch that dies before it is ready with a derived keyword is
  relaunched once without MTP and with the window halved
  (`mtp off, -c 57344 (retried: the full shape died) · server.speculative: off keeps the full
  window`). The ledger remembers the shape, so the next launch starts there and says
  `mtp off (remembered <date>)` until the fit grows or the binary or a knob changes. A KV-only
  launch is not retried and a value you set is never dropped.
- **The model's own sampling applies.** `LLMConfig.temperature` is no longer a constant 0.6:
  no temperature is sent unless the root agent's file, the division or `org.default_temperature`
  sets one, and the bench sends none. `start` prints one line when a set temperature differs from
  the server's own (`sampling: temperature 0.6 from org.default_temperature (the model's own is
  1.0 — unset org.default_temperature to use it)`).
- **`start` serves what serves (spec 20 §8).** One ladder on every surface: `--preset` >
  `pending_preset` (written by `localharness model <name>`) > an in-flight autostart target >
  `active_endpoint` (the last `/model` choice) > `server:`. If the selected preset answers,
  `start` attaches; if another answers and nothing explicit was chosen, it attaches to that one
  and says so (`serving flash-next; your last choice was … — /model … swaps`); an explicit
  `--preset` swaps exactly as `/model` does; if nothing answers it launches the selection.
  `--preset <name>` takes a name or served name, exact first, then case-folded, then a unique
  prefix. `--scripts` is a hidden alias.
- **The pidfile records its port and the process is proven before it is signalled.** It holds
  `<pid> <start> <port>`, so a peer's launch is no longer taken for the primary's (after
  `/model flash-next` and a quit, the next `start` used to wait up to 30 minutes on the wrong port).
  A stop checks the uid, executable, argument tokens, the record's port and session leader first,
  and otherwise names the pid and leaves it alone.
- **`localharness model <name>` from the CLI** runs the same trust decision as `start`. When the
  harness's own unit is active it swaps at once and prints
  `Serving flash-next — autostart restarted`; otherwise it records the choice and prints
  `Selected flash-next — the next start serves it` (`… the next start or boot …` when the unit is
  enabled).
- **`localharness model --autostart on | off | status` (spec 20 §9).** `on` writes one systemd
  user unit, `~/.config/systemd/user/localharness-llm.service`, whose body is the hidden
  `localharness serve`: it plans the same launch `start` would, keeps a server the harness already
  runs, and retries once after a death at boot. `on` and `off` need a person at a terminal;
  `status` runs anywhere and prints the unit, its target, linger, the captured `PATH` and why it
  last stopped. While the unit exists, `/model` and `start` restart it instead of spawning beside
  it. llama.cpp and a vLLM binary only; a docker preset is refused with the line that says so.
  The first `start` that attaches after a boot retry says so once.
- **`localharness model --script [NAME]`, and `--all` (spec 20 §10).** Prints the launch a preset
  gets as POSIX `sh` with comments saying what was derived, generated from the record and never
  read back. A key prints as a placeholder, never its value.
- **`init` and `start` name each preset's `mtp`, and list vLLM peers with their binary.** A cached
  Hugging Face checkpoint is offered as a vLLM peer only when a `vllm` binary is found, and its
  line says where (`on PATH` or `harness venv`).
- **A fresh box is one command (spec 20 §11).** `localharness start` with no config on a terminal
  lists every model it found, best first, and asks one question: `Set up these N models?`, whose
  Enter sets up all of them and serves the best first. `Choose which, and which first` and
  `Skip for now` are the other two. The receipt ends with `Later: just run localharness start —
  it brings back your last choice.` One shared question widget (arrows, a typed number, Space on
  a multi-select, Esc to cancel) asks every one of these and refuses to read a pipe.
- **A box with no model gets a download offer.** One question over the reference rows for your
  platform, its default sensed from the GPU, the runtimes on `PATH` and free memory
  (`Download <file> (<size> of weights, <N> GB of free memory)?`). Enter fetches one pinned GGUF, checks its
  size, SHA-256 and header, and records exactly that file. New: an 8 GB consumer-GPU row
  (llama.cpp, `Q4_K_M`). With no runtime installed the question still comes, with the install line
  above it.
- **`localharness model --download <repo> --file <file>`** now records the file as a preset when
  it is one `.gguf` that the hub vouches for at a commit it resolved itself, and a person is
  present; otherwise it writes nothing and says `start finds it`.
- **A model that arrives later is found.** A terminal `start` asks once, before the session loads,
  about a GGUF copied in since the last run (`New model <name> — set it up?`; `Not now` stops it
  asking). `localharness model --setup` lists every file not set up, declined ones included, and
  clears a decline when you select it. Without a person nothing is walked or written.
- **`doctor` rows.** `Tuning: <name> — <derived clause> · <window>` per launchable record,
  `Sampling:` (the root's temperature rung against the server's own), `Autostart:` (what
  `--autostart status` says) and `Models: N set up · M found, not set up · K declined —
  localharness model --setup lists them`.

### Changed
- **`org.default_temperature` is null by default and was never sent.** The loader resolved a
  temperature that no request carried, so a critic's `temperature: 0.2` had no effect. The root's
  rung (agent file > division > `org.default_temperature`) is now applied; a child's file
  `temperature` stays unused. `init_nulls` revision 2 nulls exactly `org.default_temperature: 0.6`
  in `config.yaml` and `overrides.yaml`, with a backup and a receipt clause naming how to restore
  it. Set it to 0.6 to keep the old value.
- **A llama.cpp preset launches with q8_0 KV and, when the model has MTP layers, drafting.**
  Its fitted `-c` can differ from 0.18's, because the fit now prices those types. Both undo with
  `autosense.kv_cache_type: f16` and `draft_mtp: false`.
- **Peers `init` and the library write live in `overrides.yaml`**, appended under a new lock
  (`overrides.yaml.lock`), so a write by one process no longer races another's read-modify-write.
  `init --force` now clears the peer list too. `init`'s `Keep it?` is not asked after peers were
  appended (`Added N; kept config.yaml.`).
- **The first run asks one question where it asked none**, on a terminal only. Off a terminal, with
  `--no-input` or under `LOCALHARNESS_COMMIT`, it asks nothing, as before. "A person is here" is
  one test everywhere: a terminal on stdin and on stdout.
- **The README and the no-config message teach `localharness start` first** and say a model
  server is not required.
- **Provider errors that quote the server log quote it scrubbed** (bearer tokens, llama-server's
  key line, URL credentials) and point at the log file.
- **A llama.cpp wrapper-script binary verifies under the autostart unit.** The launch identity
  always includes `llama-server`, so a record whose `binary` is a script that execs it no longer
  fails the switch with "the live launch is not this record's"; a script that execs a differently
  named server still does.
- **The unit's tolerated restart is remembered.** The boot marker is confirmed against the live
  argv's `-c`, not the served window llama.cpp rounds up (37001 → 37120), so the retry shape reaches
  the ledger after a restart under the unit instead of the marker being dropped unrecorded.

### Security
- **Every launching surface runs the same trust decision**: `start`, `serve` (never asks, exits 78
  when the machine record or a target is withheld), `localharness model` (asks only on a terminal)
  and `--autostart on`. The CLI's immediate swap runs without a question only when a machine
  record exists, `LOCALHARNESS_COMMIT` is absent and the target is not withheld: a choice among
  records you have already confirmed, as at boot.
- **The unit is pinned.** `ExecStart` runs the harness's interpreter with `-I` and `--config-dir`;
  `UnsetEnvironment=` clears the loader variables (`LD_PRELOAD`, `PYTHONPATH` and the others);
  `serve` execs the server over an allowlisted environment of eleven named variables and `PATH`,
  `HF_HOME` and `LD_LIBRARY_PATH` from the unit's own `# env` lines. Those captured lines are a
  fingerprinted machine-record entry (`autostart.env`), so an edited line is withheld. A unit is
  restarted or stopped only when it is provably the harness's own; a foreign unit's process is
  named, never stopped.
- **Four login-time directories are protected paths** (`~/.config/systemd`,
  `~/.local/share/systemd/user`, `~/.config/environment.d`, `~/.config/autostart`), and the
  agent's deny list gains `systemctl --user set-environment | import-environment |
  unset-environment | link | edit | set-property | add-wants | add-requires`, `enable` with a path,
  `busctl`/`gdbus`/`dbus-send` aimed at systemd, and `localharness model --autostart`.
- **A pidfile is a claim, not proof.** No signal is sent without the strategy's identity check,
  and a structural test pins that `stop_server(` is never called without it. The harness's small
  files are written through one atomic writer under a no-follow directory descriptor.
- **Secrets stay out of every channel.** `--script` prints placeholders; a failed launch's log tail
  is redacted at the console and the REPL with the config's secrets, the key file's key and the two
  forms llama-server logs.
- **The interview and every library write are for a person only**, checked again inside the
  question widget. `model-library.json` and `overrides.yaml.lock` are protected config entries;
  the library is deny-only, bounded and validated on read, and nothing is adopted through it. A
  file is shown with its path, size, first-seen date and header facts, and the record comes from a
  fresh header read, never the stored one.
- **The download is hub-verified.** The llama.cpp row fetches one file at a pinned commit and
  checks bytes and SHA-256 on the returned file through one descriptor before any record; the HF
  cache is a place the agent can write. `--download` verifies against a commit the hub resolved.
- **Named residuals** (SECURITY.md): a `setsid` server of your own on a record's port with the
  record's binary, named by a planted pidfile, passes the check and would be stopped by an explicit
  swap; the D-Bus route to the user manager is not closed; the harness's install tree and the
  captured `PATH` run at boot as they do from your shell; a file swapped after its record was
  adopted is not re-shown; a flood of planted models can crowd real ones past the discovery cap;
  the later-run question's default is `Set it up`, so a file you did not bring is accepted by Enter
  on a default you can see; the hash does not cover the row's author or a compromised repository at
  that commit.

### Known limitations
- **Live verification on the reference box ran on 2026-10-16** (52 of the runbook's 58 rows: the
  tuned launch, the swap, the model's own sampling, the resume, the script, vLLM 0.31.0, the unit
  end to end and a fresh config dir); the reboot, linger and interview-look rows are the owner's.
  Two findings from it are fixed below; the first-run ranking (newest fitting file first, so not
  always the reference preset) and the resume clause after `/model` are spec questions for 0.19.1.
- The vLLM reference rows still download the whole repository, unpinned, and a cached directory is
  accepted by name. Only the llama.cpp row is hash-checked.
- A record's `env:` values print as written in `--script`; keep keys in `api_key_file`.
- One harness-launched server per config dir: the pidfile and the unit name one launch, so two
  presets cannot be served at once.

## [0.18.1] — 2026-10-15

A line break in the input box on every terminal, and a nudge chord of your own. Both were proposed
by @eode in #167 and #168, with thanks. #167 came with a working evdev sample; the harness reads
the terminal's own encoding instead, because reading the keyboard device needs the `input` group
(every keystroke on the machine becomes readable), races the Enter that has already arrived, and
sees nothing over ssh, in tmux or on the phone (spec 21 §12). Spec 21.

### Added
- **A line break in the terminal box.** `\` then Enter breaks the line anywhere, in the box and in
  the classic prompt. Shift+Enter breaks it too on a terminal set up to send it: the README has the
  one-line setup per terminal, and `/help` shows the one for your terminal. One message is one
  history entry, and the box grows to eight rows before it scrolls. (#167)
- **`terminal.keys`, the chords for the nudge and the line break.** `nudge` defaults to
  `alt-enter` and `newline` to `shift-enter`; each takes any of the four names (`alt-enter`,
  `shift-enter`, `ctrl-o`, `ctrl-g`) as a list or a comma string. A list you set wins over one left
  at its default, so `localharness components set terminal.keys.newline ctrl-o` works as one
  command; two lists you set away from their defaults that share a chord are refused with the
  fix. A change applies at the next `localharness start`, and the receipt says so. Machine-level
  only: a workspace's `terminal.keys` is dropped. (#168)

### Changed
- **Enter after a line ending in a single `\` now breaks the line instead of submitting.** A double
  backslash submits as typed, and a space after the backslash sends a message that ends in one.
- **`/help` names the two keys, and the box's legend names the configured nudge chord and the `!`
  prefix.** The Keys block appears only while the terminal box is live; other channels read the
  same `/help` as before.
- **`init` writes only the chord lists you set**, so a fresh install carries none and the one-key
  change above is never refused against restated defaults.

## [0.18.0] — 2026-10-12

A llama.cpp or vLLM model is now a named preset that `init` writes and `/model` switches, and the
harness senses the served, trained and fitted windows instead of leaving you to read `-c` off a
unit file. `/effort off|low|high|max` bounds how much a model may think per request. The loop
also survives a model-server restart (one bounded wait, never the turn), the interactive root
runs until you stop it, and a project `CLAUDE.md`/`AGENTS.md` is used and named. Nothing needs
configuring: existing hand-run servers keep working, and the first `start` migrates your config
(see Migration). Specs 16 and 17.

### Added
- **Model presets (spec 16).** A `server:` block or an `extra_endpoints[]` peer with a `lifecycle`
  now fully describes a launchable model: `runtime`, `model` (the GGUF path), `mmproj`,
  `served_name`, `context`, `cache_type_k`/`cache_type_v`, `cache_ram`, `api_key_file`, `env`,
  `config_ini` and `effort`. The llama.cpp fields are refused on `runtime: vllm`, and `binary` is
  optional on llama.cpp (a declared-only record keeps its presets and refuses to launch with
  `no llama-server — set server.binary`). `localharness model <name>` takes the served name of a
  peer or the primary, as `/model` does; a llama.cpp `served_name` never reaches `-m`.
- **One launch decision for every launch path.** Cold `/model`, the swap-back, `start`'s
  down-server branch, `_restore_incumbent` and the loop's relaunch all ask `launch_decision`
  first, so an incumbent is never stopped for a launch that cannot happen. llama.cpp and the vLLM
  binary bind `127.0.0.1` last in argv unless the record says `bind_all: true`; docker publishes
  `127.0.0.1:`. A key reaches the child's environment only, never argv or `serve.log`.
- **Window autosense.** `start`, `doctor` and `init` know three numbers (served, trained, fits)
  and print `window: served 65,536 · trained 262,144 · fits 114,688 (…)` with the undo line when
  they disagree by more than `autosense.notify_ratio`. `start` prints it, and the fitted-budget
  line, once per `(runtime, served_name)` and again only when a number moves. A keyed server is
  probed with its bearer; a probe that returns nothing reads "not verified", never a failed start.
- **The harness sizes `-c` and `--cache-ram` when it launches llama.cpp.** With `context` unset
  the launch gets the fit from the GGUF header (a bounded reader that refuses a FIFO, a device
  symlink and an oversized header), capped at the trained window; an explicit `context` or a `-c`
  in `extra_args` wins. A fit that cannot be computed launches with no `-c` and the line
  `window: served by llama-server's --fit`. A launch that dies at the fit is retried once with `-c`
  halved. `--cache-ram` follows `cache_ram_ratio` of free memory. Every margin lives in the new
  machine-only `autosense:` section (`compute_margin_ratio`, `template_margin_ratio`,
  `unified_reserve_ratio`, `cache_ram_ratio`, `cache_ram_ceiling_ratio`, `notify_ratio`,
  `model_roots`). `doctor` always prints a Window row.
- **`/effort off | low | high | max`.** An arrow-key picker on the terminal and the phone;
  `/effort <level>` everywhere (Discord takes only that form); `/effort show` prints the level,
  the rung it came from and every agent file that sets its own. Resolution is session > agent
  file > division > the serving endpoint's persisted effort > `org.default_effort` > `high`;
  children inherit the parent's level per request. `/effort` persists to `server.effort`,
  `active_endpoint.effort` or `org.default_effort` through the audited overlay. `/reasoning` is
  unchanged.
- **Reasoning is bounded per request.** On llama.cpp `low` and `high` send
  `reasoning_budget_tokens` (the `effort_budget.low_ratio`/`high_ratio` share of the output
  headroom, capped at a configured `max_tokens`), `max` sends none and `off` turns thinking off.
  Without a per-request budget (vLLM today) a stream past the budget is cut
  (`finish_reason="reasoning_cut"`) and re-sent once with thinking off, as is a `length` reply
  with no cap sent. A server that rejects the budget key is announced once.
- **`init` imports what is on the box and asks nothing.** It writes `server:` plus peers from the
  GGUFs under `autosense.model_roots` (projectors and shard 2 are never presets; ranking: unit
  journal, ledger, a fit above zero, newest), prints one line per preset, and launches nothing.
  Against a running llama-server (a keyed one included) it reads `/proc` under caps and imports
  the flags and `LLAMA_ARG_*` environment; against a stopped user unit it imports from the journal
  or the unit file. No key is ever shown or written (an inline key goes to `provider.api_key`,
  a key file is recorded as `server.api_key_file` and never opened by `init`). `context` stays
  unset with a one-line undo. The "Keep the usual settings?" toggle and the `Checked: … refused`
  list are gone.
- **`/model` names what holds the GPU.** While a foreign systemd user unit holds the primary's
  port, `/model <peer>` answers one sentence naming the unit and its `systemctl --user stop …`.
- **Reconnect and retry (spec 17 G1).** A dropped connection, a mid-stream drop or a 5xx from a
  restarting server waits up to `provider.reconnect_wait_seconds` (default 1800; 0 keeps one
  short retry) and re-sends the identical request; no tool call runs twice. A dead launched
  server is relaunched once, shared by every child under it, under one advisory lock per config
  dir. `ProviderLost` reaches every channel ("model server unreachable — waiting up to Ns; Esc
  stops" on the terminal) and is silent for a blip shorter than the queue-visibility window.
- **Stuck detection counts progress (G2).** A repeated call whose trusted result keeps changing
  (a `gh run list` poll) is progress until a call-only ceiling
  (`stuck_detector.call_only_multiplier`, default 3) that escalates regardless of the result.
  The "[Agent stuck" text no longer leaks into the reply; the person sees one escalation notice.
- **Derived budgets (G3).** The attended interactive root has no action limit; a remote or
  headless surface is capped by `channels.unattended_max_actions` (100) in every mode. A child
  gets `min(share × parent's remaining, own ceiling)` under a finite parent, from the new
  `org.children_budget` block (`explore`, `web-researcher`, `search-verifier`, `cruncher`,
  `chunk-summarizer`, `default`, each `actions`/`minutes`, plus `lookup_share`/`review_share`).
  The `agent` tool takes `shape: lookup | review`, which chooses only the share.
- **Read-only `git_read` tool (spec 17 §7.3).** `diff`, `show` and `log` from structured
  parameters only, with a fixed argv prefix and a from-scratch environment: it runs no
  repository-configured command (textconv, hooks, signature programs, filter drivers), never
  fetches, and never leaves the workspace (realpath and ownership pins checked on every call);
  output is capped at 200,000 bytes with a marker. It registers only when the workspace is a git
  repository the pins accept, `doctor` says why when it is absent, and config children (the
  critics included) hold it by default.
- **Project instructions (spec 17 §8.2).** `CLAUDE.md`, then `AGENTS.md`, then
  `.localharness/INSTRUCTIONS.md` is used, named in one dim line, fenced as project text after
  Guardrails, and recorded per root in `project_records.yaml`, with no prompt of its own (the
  trust question for a fresh clone carries the clause). A change is sensed, not asked; a change
  made by the harness's own call is dropped and `/instructions on` brings it back.
  `/instructions off | on | show` (a core command, on the phone menu too). `instructions.max_ratio`
  (default 0.25, at most 0.5 of the live window; a larger file yields a notice, never a silent cut)
  and `instructions.children` (default true) are machine-only.
- **Events carry session, model and latency (G6).** `Action` rows and `history.jsonl` (still
  0600) carry model, token counts and `latency_ms`; `CompactionTriggered` carries its session id.

### Changed
- **Tool-output caps follow the window (G4).** `context.tool_output_ratio` (1/16),
  `evict_ratio` (1/64) and `result_cap_ratio` (3/32) apply to the live window, so they track an
  overflow shrink and a `/model` refit. The registry's result cut ends with a marker counted
  inside the cap. Explicit integers in `max_tool_output_chars` and
  `tool_result_evict_threshold_chars` are still honoured.
- **`max_actions` defaults to null** (no limit for an attended local operator; see G3 above).
- **Lean error texts (G7).** The `bash_exec` timeout text suggests `timeout_s` up to 300 only
  when the call was below 300; the `agent` not-wired text is two lines led by the closest roster
  names (at most 8), with a third text for an agent file that fails to load; the ingest-via-exec
  refusal is one line ending "do not work around it; report the failure".
- **Superseded failures leave the model's view, not the record.** A failed call followed by the
  same call succeeding is dropped at request build; denials, staged calls and `host: dangerous`
  failures never are.
- **The shell classifier treats `git diff|log|show --output`, `--no-index`, `find -fprint*`, `sort
  -o`,
  `uniq` with an output operand, `sed w` and `tree -o` as writes; `rg --pre`, `sed e`,
  `sort --compress-program` and `git grep -O` as inline-dangerous; and `PATH=./d ls`,
  `GIT_EXTERNAL_DIFF=x git diff` and similar assignments (`permissions.ask.exec_redirect_env_vars`,
  tighten-only) as no longer read-only. Text the classifier cannot parse, including an
  unterminated heredoc or nesting past 64 levels, asks in every mode and cannot be granted.
  Ordinary reads keep their 0.17 verdicts (checked against a 29,000-string differential).
 

- **Protected config entries ask before deletion.** A plain `rm`, `unlink`, `rmdir` or `mv`-away of
  a protected entry in the config folder (or of the folder itself, `find -exec rm`, `xargs rm`,
  `rsync --delete`) now asks, including in `auto`. Ordinary workspace globs do not.
- **`project_records.yaml`** (plus `.lock`) in the config dir, 0600, holds the per-root instruction
  records; a damaged store leaves a `.corrupt` copy; a rejected secret is stored as a digest.

### Migration
- **Run `localharness start` once.** The `init_nulls` migration nulls exactly `init`'s old
  defaults, `max_actions: 100`, `max_tool_output_chars: 32000` and
  `tool_result_evict_threshold_chars: 8000`, in `config.yaml`, `overrides.yaml` and agent files
  (a pre-v0.14 one included), under its own stamp (`org.permissions.init_nulls_revision`).
  A hand-set `150` or a hand-set `max_actions: 100` is left alone; one backup per file and a
  receipt line name each file. `init` now writes these as null. A read-only file is retried at the
  next start.
- **Machine trust.** Launch keys join the machine record: `launch_model`, `runtime`, `launch`,
  `bind_all`, `require_api_key`, `local_models`, `binary`, `docker_image`, `extra_args`,
  `api_key_file`, `config_ini`. An existing record adopts them with at most one question; a
  changed `binary` or `model` asks.
- **llama.cpp `bind_all: true` now binds loopback until you say yes.** It was never applied to
  llama.cpp before. The first terminal start about to launch it asks once; a No writes
  `bind_all: false`. A 0.17 `--host 0.0.0.0` in `extra_args` converts to `bind_all: true`
  without a question.
- **An API key file is read at `start`** only after the machine-trust Yes, and only when
  `provider.base_url` is literally loopback.
- **Machine-only fields.** A project `.localharness/` can no longer set (a value is dropped with
  one warning naming the file). New to the machine-only set in 0.18.0: `autosense`,
  `effort_budget`, `org.default_effort`, `channels.unattended_max_actions` (plus
  `instructions.max_ratio` and `instructions.children`); already machine-only since 0.17:
  `provider.base_url`, `provider.api_key`, `extra_endpoints`, `active_endpoint`, `server`, `org.audit_log_path`,
  `org.hooks`, `org.enforce_capability_floor`, `org.web_fetch_allow_private`,
  `channels.remote_unattended`, `proposer.base_url`, `proposer.api_key`. A project agent file cannot
  set the `stuck_detector` section at
  all. A project can only lower: `max_actions`, `max_duration_minutes`, `org.children_budget.*`,
  the shares and `context.*` ratios (a null, a larger value or an omission keeps the global one).
  A global budget or ratio that is present but invalid now fails the load.
- **Mobile protocol.** `PROTOCOL_VERSION` moves 6 to 7 with `InstructionsChanged` and
  `NarrowingNotice`; the page reads what it knows; a phone page built for protocol 6 must reload
  once.
  Every config narrowing (a project value dropped or lowered) is now a notice delivered once
  per surface instead of a log line.

### Security
- Secret material (credential-named flags, env names, ini keys) never reaches an imported record,
  the shown block or the audit log; a keyed import goes attach-only without printing the value.
- A model-launched `localharness start` (no tty, `--no-input` or `LOCALHARNESS_COMMIT`) counts
  as headless and is capped by `unattended_max_actions`.

### Known
- **Live verification on the reference box has not been run.** The two logged failures (a
  90%-full reply that ends empty, a relaunch serving a quarter of the window) are covered by tests and fakes, not
  yet shown absent on the reference box; the owner's runbook covers it.
- Rulings taken on the owner's behalf await confirmation: the action knob and a child's budget
  fallback apply to any gate with no local operator in every mode (WR-70, spec 17 §6/§13), and
  the `agent` not-wired roster and 8-name bound (D-22, spec 17 §9).
- A bad proxy URL waits out the reconnect bound before failing.

## [0.17.2] — 2026-10-09

Phone fix: a chat whose last turn ended without an answer no longer follows you through every
reopen and server restart (#173). Nothing new to configure.

### Fixed
- **A sleeping phone thread wakes at its last answered request.** When a turn ended without an
  answer — the model replied empty twice, a tool call never got its result, a harness nudge was
  the last word — the loop committed that exchange to the conversation, the sleep file stored it,
  and every wake (the next message, a reopened app, a restarted server) resumed it verbatim; each
  next message then read a history that ends in blanks and came back blank too. `take_asleep` now
  cuts the slept conversation back to the last assistant reply with text and no pending tool
  call and logs how many messages it dropped. The drawer's chat log still shows the failed turn.
  Live since 0.16.2, when sleep/wake shipped.
- **The failure row on the phone names the escape**: `stuck? + starts a fresh chat`.

### Known
- A live session that has not slept still carries a failed turn: the agent loop commits it, and
  that is the loop's fix, not this one. Until it lands, ＋ (New Chat) is the escape mid-session.

## [0.17.1] — 2026-10-08

Hygiene release: 0.17.0 becomes what it said it was. Nothing new to configure.

### Fixed
- **The version the harness reports.** `src/localharness/__init__.py` stayed at 0.16.7 through
  0.16.8, 0.16.9 and 0.17.0, so the banner, `--version` and `localharness update` all said 0.16.7,
  and `update` offered 0.17.0 to an installation that already had it, every time. A test now holds
  `pyproject.toml`, `__version__`, `uv.lock`, the README and this file to one number.
- **`doctor` says what `start` does with the context budget.** The factory default above the
  served window is information ("`start` fits it to <window> for the session"), not a counted
  failure, and the number it names is the window `start` fits to. An explicit budget above the
  window is still a failure, and the line now says that `start` refuses to run.
- **`doctor` no longer warns about a bundled plugin waiting on its install extra** (`mobile` and
  `dispatch` on an install without them): that row is information, as it is at start, because
  nobody opted in. A plugin you installed yourself still warns.

### Removed
- **The Discord env fallback**, as 0.16.0 announced for 0.17.0: `LOCALHARNESS_DISCORD_TOKEN`,
  `DISCORD_BOT_TOKEN`, `LOCALHARNESS_DISCORD_ALLOW`, `LOCALHARNESS_DISCORD_CHANNELS` and
  `LOCALHARNESS_DISCORD_ACK` are no longer read. Set each value with
  `localharness components set dispatch.discord.<key> …`. (The 0.17.0 wheel still read them, with
  its "stops working in 0.17.0" warning, because the test that enforced the removal keyed on the
  stale version constant above.)
- **A `web:` config section is no longer read as `mobile:`**, as 0.16.1 announced for 0.17.0. A
  file that still says `web:` is refused as a section nothing owns, naming the file and line;
  rename the key to `mobile:`.

## [0.17.0] — 2026-10-07

### Added
- **`/mcp` slash command: in-session MCP server management.** List, add, edit, test, and
  remove MCP servers for the session's agent without leaving the terminal. Config writes go
  to the agent file (`agents/<name>.yaml` → `tools.mcp_servers`) at the layer matching the
  session context (workspace agent file in a project, global agent file otherwise).
- **Trust gate hardening:** `/mcp test` and `/mcp edit` refuse to connect in an untrusted
  workspace (not just warn). Per-server confirm on new/changed servers shows the actual
  command/URL target (secrets masked), not just the name.
- **Value-hashing in trust snapshots:** `executables_snapshot` and `machine_snapshot` now
  hash env/header *values* (SHA-256), not just names, so a secret swap re-prompts on the
  next `start`. One-time bounded re-confirmation for existing trusted workspaces.

## [0.16.9] — 2026-10-07

### Changed
- The "Task evidence" line is no longer appended to the user-facing reply. The evidence stays on
  the event bus and in the agent packet.

## [0.16.8] — 2026-10-07

### Changed
- **Co-author consent: shorter question, asked on first commit (not workspace open).** The
  consent prompt is now a single sentence: "Credit localharness as a co-author on commits in
  this project? Adds a Co-Authored-By line — attribution only, no ownership ever. Asked
  once." The question is no longer asked at session start; it is asked after the first
  harness commit in a project with no recorded consent. The git hook writes a pending
  marker (`~/.localharness/coauthor_pending`) on the first commit; the REPL picks it up
  after the turn and asks via the gate.

## [0.16.7] — 2026-10-06

### Added
- **Co-author consent: localharness is credited on the commits it helps make.** A per-project
  yes/no asks, once per project, whether localharness is credited as a co-author on commits the
  harness helps make. It is attribution only — MIT license, no loss of ownership, just a
  shoutout. The answer is remembered in the global config dir
  (`~/.localharness/coauthor_consent.yaml`) and never asked again for that project.
- Integration is a `prepare-commit-msg` git hook, installed at session start, that scopes itself
  to harness commits via the `LOCALHARNESS_COMMIT=1` marker (injected by `bash_exec`). A
  hand-run `git commit` never carries the marker, so the hook is a no-op for it. A granted
  consent appends `Co-Authored-By: localharness <localharness.agent@gmail.com>` on its own
  line, never duplicated.
- Fail closed: a project with no recorded answer and no way to ask gets no trailer and no
  record, so a later interactive session still gets its one question.

### Known limitations
- The consent is per-project (the git repo root); there is no machine-wide default.
- The hook only fires for commits the harness stages (marked `LOCALHARNESS_COMMIT=1`); commits
  made by hand are untouched.
- The trailer is on the commit message only — not on pushes, PRs, or release notes.

## [0.16.6] — 2026-10-06

### Added
- **Image input: a screenshot reaches a vision model from every surface.** Terminal:
  `/image <path>`, a file dropped onto the terminal (its pasted path is recognised), or Ctrl+V
  when a clipboard is reachable (`wl-paste`, `xclip`, `pngpaste`; over SSH the message says the
  clipboard is on your own machine and names the alternatives). Zed: paste or drop into the agent
  panel (the ACP agent now advertises `promptCapabilities.image`). Phone page: paste, drop, or the
  📎 button, up to four per message. Discord: an attached image, read only after the allowlist
  gate. A picture rides as an OpenAI content part in the user turn; text-only turns are unchanged.
- Pictures are charged to the context budget by the model's own resize rule (one token per
  32×32 patch of the preprocessed size — 1080p ≈ 2,042 tokens, verified against vLLM's
  `usage.prompt_tokens`), counted exactly through vLLM `/tokenize`, and named in the text when
  compaction or the emergency floor leaves one out — never dropped silently. New setting
  `agent.context.max_image_tokens` (default 4096): a larger picture is downscaled when Pillow is
  installed (new optional extra `localharness[vision]`) and otherwise refused with the number.
- `/image clear` drops staged pictures; a line typed mid-turn with a picture staged is queued
  for a new turn, never delivered as a nudge. HTTP-400 logs redact image bytes.

### Known limitations
- Verified live on vLLM (Qwen3.8-27B) through the terminal only. The phone page's paste, drop and
  📎 flows and a real Discord attachment were tested against stand-ins, not a browser or Discord.
  llama.cpp needs `--mmproj` and was not exercised; its picture counts are the formula, not the
  server's.
- No tool can return an image (a rendered chart, a `read` of a .png): only a human can attach one.
- Staged terminal pictures are session state (a `/plugins` restart drops them), and a resumed
  session's `asleep.json` carries the bytes of every picture still in history.

Post-release validation on a developer machine: the candidate's deterministic suite is green apart
from a documented test-environment coupling in `test_start_cmd.py`. See
[validation details](docs/release-validation-0.16.6.md).

## [0.16.5] — 2026-10-05

### Added
- **A working record for substantive work, reachable from `localharness start`.** The model keeps
  it with a new `task` tool: objective, assignment, decisions, artifacts, checks, and the stop
  boundary. There is no setup, and ordinary questions get no record. Decisions, checks, waivers,
  and checkpoints cite a stored human turn by number; the runtime copies that turn's text beside
  the model's wording. See [task context](docs/task-context.md).
- File-backed references (at most four, 200 KiB each) are re-read before every request of an
  active record, so their current text stays in view after compaction, edits, and restarts. The
  kept text is the read tool's numbered view, so a file already read in full is not added twice.
  References that cannot fit with the reply reserve are marked unprotected in the packet and the
  request still goes out; `reference` with `drop: true` removes one.
- Editorial judgments, recorded as opinion and never as evidence, and artifact revision facts
  (`draft: rev 3`, `ran at draft rev 2`) next to each check.
- Delegation handoff: a structured brief, a runtime-observed status for every delegation,
  `integrate` to record how a result was used, and `interrupted` for a
  delegation cancelled mid-run.
- A record retires only when closed as complete with every declared check passed or waived and
  every delegation integrated; `close` never refuses.
- The record persists in `task.json` (private, atomic, at most 64 KiB) and resumes on the next
  start in the same folder. `/task` shows it and `/task clear` deletes it. An unreadable file is
  moved to `task.json.corrupt`.
- An example workflow in the repository (not in the PyPI package; since removed).

### Changed
- Checks bind to a call whose arguments include every declared argument with the same value;
  extra arguments such as a timeout are allowed. 0.16.4 required an exact match.
- The `agent` tool takes optional structured fields (`purpose`, `inputs`, `constraints`,
  `expected_output`, `checks`, `stop_condition`). A plain call is unchanged.
- The role prompt gains one sentence asking the model to keep the working record with the `task`
  tool for substantive multi-step work.
- `task start` and `task update` accept `artifacts` and `references` in one call; a refused item
  refuses the whole call.
- The 0.16.4 receipt summary no longer replaces the reply; it is appended as one evidence line.
- Delegation status comes only from how the child's turn ended.

### Fixed
- `tool_result_get` refusing more than four references now reaches the model as the narrowing
  notice instead of a crash message (#172).

### Validation and limitations
- Feature tests cover citations, the appended evidence line, the retire rule, restart diffs,
  reference snapshots with one copy per request, the overflow fallback, delegation statuses,
  cancellation, and the ordinary-query path. Full suite: 7454 passed, 22 skipped, 4 xfailed.
- Thirteen preregistered synthetic cases ran against the published 0.16.4 on the same local model
  with memory disabled and identical real toolsets. The candidate kept goals through asides and
  corrections, raised one clarification instead of guessing, resumed from disk in 2 calls, and
  replaced 20 delegations with 4; it used about 2.5 times the input tokens, and three of its turns
  (two for the baseline) ended with the model exhausting its output budget. Review was unblinded,
  one sample per case. See [validation details](docs/release-validation-0.16.5.md).
- The runtime records facts and citations and enforces no policy on the model; the model must
  choose to use the `task` tool. Pre-existing loop mechanisms such as the act-guard are unchanged.

## [0.16.4] — 2026-10-05

Contributors: [ahwurm](https://github.com/ahwurm) and Codex (AI coding assistant).

### Changed
- Harness nudges now carry internal provenance and a short provider-visible origin marker.
  Human corrections and quoted markers remain human content; provider payloads omit private
  metadata. Compaction preserves origin lineage and frames the summarizer input.
- Compact completion guidance follows the latest human scope, requested checkpoints, and
  observed tool outcomes. Ordinary queries gain no preflight model call.

### Added
- Bounded active references through the existing `tool_result_get` tool: opt into up to four
  snapshots for one step. The final packed request restores missing content as tool data or
  reports that the step must be narrowed when content is unavailable or cannot fit with reply
  reserve. Protection expires at the next human turn.
- Optional internal caller task contracts bind machine-checkable requirements to actual tool
  receipts and relevant artifact revisions. Failed, missing, or stale evidence cannot project
  a declared task as complete; human waivers stay distinct from passed checks. Existing public
  completion events retain their meaning. See [task context](docs/task-context.md).

### Validation and limitations
- Focused regressions cover origin versus quoted text, provider wire conversion, compaction,
  reference overflow and tool pairing, stale artifacts, failed/missing receipts, checkpoints,
  and the ordinary one-call path. Prompt snapshots were updated for the intentional guidance.
- Eight preregistered synthetic tasks ran against baseline and candidate on the same local
  model with persistent memory disabled. Each variant used 14 model calls; both quick queries
  used one call. Reviewed task outcomes showed no material regression. Candidate aggregate
  latency was 73.78 seconds versus 63.90 seconds; this single unblinded sample does not establish
  a speed or quality improvement. See [validation details](docs/release-validation-0.16.4.md).
- Reference handles are snapshots, not file watchers; callers must redeclare changed sources.
  Evidence checks cover declared obligations only, and callers must revise contracts after
  scope changes. These changes cannot guarantee attribution, prose quality, user acceptance,
  or recovery from a child that never returns. No configuration migration is required.

### Fixed
- **Memory no longer logs a CPU-thread-cap warning when torch is not installed at all.** There is
  nothing to cap in that case (a model that needed torch could not have loaded); the warning still
  fires when torch is present but refuses the cap. Reachable only in test setups without the
  `embeddings` extra, which is what kept the project's CI red from 0.16.1 to 0.16.3.

## [0.16.3] — 2026-10-05

### Changed
- **A smaller install: `bubus` is no longer a dependency.** It was declared from the first
  release but never imported — the harness has always run its own small event bus
  (`core/bus.py`), written when bubus's event base class turned out to conflict with
  LocalHarness's immutable events. Nothing you can do changed; a fresh install just has fewer
  packages in it. The two architecture specs that still described bubus as the bus now describe
  the bus the code has, and a test fails if a declared dependency ever goes unused again.
- **Three packages the code imports are declared instead of borrowed.** `click` (behind
  `/plugins enable`, `/plugins disable` and `localharness memory edit`) was present only because
  typer pulls it in; `cryptography` (the phone's push keys) only through py-vapid; `torch` (the
  embedding model's CPU thread cap) only through sentence-transformers. Nothing new is
  downloaded — the install is now correct by declaration rather than by luck.

## [0.16.2] — 2026-10-04

### Added
- **The phone's session sleeps when nobody is using it, and your next message wakes it with
  the conversation continued.** After thirty minutes with no phone attached, no turn running
  and nothing waiting (`localharness mobile --sleep-after MINUTES`; `0` never sleeps), the
  live session writes its exact model-side conversation, its prior context and its
  permission mode to `sessions/asleep.json` beside its session log, owner-only, and tears
  itself down through its normal shutdown: memory closes the sitting, and the model client,
  the memory store, the embedding model and the consolidation timer go with the session. The
  server stays up holding the channel and the token (measured on the reference box: 83 MB
  before any session, 1.8 GB with a session and the embedding model loaded, 0.9 GB asleep —
  the model's memory is released, the libraries it needed stay imported). The next message
  brings a session up
  from that file through the same path a `/plugins` restart in the terminal uses, so the
  model has every earlier turn and memory sees a new sitting. The ribbon says *asleep —
  wakes on your next message*; `/api/health` reports `model_state: "asleep"` and the
  bring-up stage frame carries the stage `asleep` (no frame changed shape). Opening the app
  does not wake it; a message does.
- **Stopping the server keeps the conversation too.** A live session is put to sleep rather
  than killed on Ctrl-C or a service stop (a running turn is cancelled first; a second
  signal stops waiting for the teardown), so restarting `localharness mobile` continues the
  same conversation. The `+` button is how you leave a sleeping conversation behind, and so
  is deleting the sleeping chat from the drawer: both discard the file.
- **The file carries the conversation, never authority.** Its permission mode is applied on
  wake only when it is no looser than the configured one — the folder it sits in is one a
  cloned repo can ship and the agent's own write tool can reach — and typed-ahead lines are
  never in it. The thread belongs to the folder it slept in: a server started from another
  folder leaves it alone and starts fresh.

### Fixed
- **Ctrl-C after a turn killed `localharness mobile` instead of stopping it.** The REPL's
  mid-turn Ctrl-C handler left Python's default SIGINT handler behind when the turn ended,
  in place of uvicorn's graceful shutdown; the next Ctrl-C raised KeyboardInterrupt out of
  the event loop. The handler that was in place before the turn is now put back (the terminal
  gets the same fix), and the server owns its stop signals, so a stop is graceful and the
  live session is kept.
- **After a new chat, the phone's stop, nudge and approve taps reached the previous chat's
  REPL.** The REPL installs those three handles on the channel and the channel kept them
  across sessions; it now clears them when a session ends, so the next REPL installs its own.
  The same kept handles also kept the previous session's loop, registry and embedding model
  alive for the life of the process.

### Changed
- `localharness mobile` says in its start banner when it will sleep.
- A wake that fails before a session exists — the model server down, say — puts the file
  back, and the next message tries again (a failed or abandoned bring-up used to leave the
  phone unable to start one until the `+` button); a file that cannot be read as a
  conversation is moved to `asleep.json.corrupt` and the session starts fresh, with a line
  in the log.
- While the chat sleeps, the memory screen says so instead of "memory is off".
- The default sleep leaves memory's dreaming pass (ten minutes into the quiet) room to run
  first; set `--sleep-after` below about thirteen and the pass waits for the next wake.

### Known limitations (named, not hidden)
- A tool result the sleeping session had evicted from its context comes back as its stub
  after a wake; `tool_result_get` reports it gone and the model has to redo the call that
  produced it. The eviction store is not in the file.
- Only a clean stop keeps an awake chat: a crash, a power cut or a closed terminal (SIGHUP is
  not handled) loses the conversation of a session that was awake; a sleeping one is already
  on disk.
- A mode you loosened during the chat (`/mode unattended` from `auto`) is not restored after a
  sleep; set it again.
- What the phone shows is the page's own transcript: after a server restart, the earlier
  turns of a woken conversation are in the history drawer, and new turns append below
  whatever the page shows. The model has all of them.
- A parked permission call or an open question keeps the session awake: both live only in
  that session's gate, and sleeping would drop them.
- Only the phone channel sleeps and resumes; `localharness start` on the terminal does not.

## [0.16.1] — 2026-10-04

### Added
- **A page for each bundled plugin**, under `docs/plugins/` (`image`, `mobile`,
  `memory`, `dispatch`, `autoresearch`), linked from a shorter README next to
  its localharness.dev page.
- **A logo**: the phone app's capped-agent icon, at `docs/assets/logo.svg`,
  now heads the README.
- **`/plugins` in a running session.** `/plugins enable <name>` runs the
  plugin's setup step (its questions, a check, what to do next, and a prompt to
  paste into your coding agent when the check does not pass), then restarts the
  session with the plugin on and your conversation kept. `/plugins disable
  <name>` turns one off the same way, and a bare `/plugins` lists them. The
  questions are asked only the first time, or while the plugin is not set up
  yet; a plugin that is already on and set up gets one line and no restart.
  Terminal sessions only: the phone, Discord and Zed answer with one line.
- **Every bundled plugin has a setup step**, run by `localharness plugins
  enable <name>` on a terminal and by `/plugins enable <name>` in a session.
  image asks the ComfyUI address and checks it. Mobile (`mobile`) asks the address
  your phone opens and saves it as `mobile.public_url` (machine-level only), which
  `localharness mobile` then puts in the pairing QR. memory downloads the
  embedding model when it is missing, after asking. dispatch asks the bot token
  (not echoed) and who may talk to the bot. autoresearch asks the proposer's
  address, model and API key (not echoed; empty for a local server), saves them
  together, then asks the proposer for its model list once. `localharness
  plugins info <name>` prints the coding-agent prompt for your machine.
- **`init --no-input`** asks nothing. `init` now ends with every bundled
  plugin and the command that sets it up.
- **A first `localharness start` with no config sets up the core and goes on
  into the session**, on a terminal. Without a terminal, or with `--no-input`,
  it prints how to set up and exits 0, as before.
- **Plugin API additions** (all optional; `PLUGIN_API_VERSION` stays "1"):
  `PluginManifest.next_steps`, `agent_prompt` and `setup_action`, and the
  `Plugin.setup_action(ctx)` method. See spec 09.
- **`server.require_api_key`**: make the model server LocalHarness launches
  require your `provider.api_key`; off by default. Machine-level only.
- **`server.bind_all`**: keep a vLLM server LocalHarness launches listening on
  every network interface, as before this release; new installs write `false`.
  Machine-level only.
- **`channels.remote_unattended`** (default `true`): `false` keeps
  `unattended` and "always" answers to this machine's terminal and Zed.
  Machine-level only.
- **`org.web_fetch_allow_private`**: the private addresses, networks or host
  names `web_fetch` may reach on purpose. Machine-level only.
- **`localharness start --trust-project`, and `LOCALHARNESS_TRUST_PROJECT=1`**
  for any command that opens a session (`mobile` and `acp` too): trust the project
  you are in for one run, start its MCP servers and record nothing. For CI and
  scripts.
- **`localharness mobile --show-token`** prints the app token and the pairing QR
  on a terminal and exits, so a running server can be paired from another
  terminal.
- **`localharness components set <secret setting> -`** reads the value with
  input hidden on a terminal, or one line from standard input.
- **New `doctor` rows**: a launched model server that other machines can
  reach, one that does not require the key you set, a phone or Discord plugin
  on while `channels.remote_unattended` is `true`, and a config folder (or
  files in it) other accounts can read.

### Changed
- **The phone channel is `mobile`.** `localharness mobile` serves the phone
  app; the plugin is `mobile` (`localharness plugins enable mobile`,
  `mobile.public_url`, the `mobile` and `mobile-token` doctor rows), the
  install extra is `localharness[mobile]` (`[web]` installs nothing now), the
  page is `docs/mobile.md`, and the module is `localharness.channels.mobile`
  (`cli/mobile_cmd.py`, `cli/mobile_plugin.py`). 0.16.0 briefly shipped the
  same channel under the name `web`; that name is gone, and a `web:` config
  section or a `<config>/web/` token folder from it is picked up under the new
  name until 0.17.0. The `web` tool group (`web_fetch`, `web_search`,
  `web_page_query`) is about the web and keeps its name.
- Re-running `init` keeps your config. On a terminal it asks "Config exists:
  <model> at <url>. Keep it?" first; a change goes to `overrides.yaml` and
  never rewrites `config.yaml`. `--force` still starts over.
- On its quick path `init` asks one question on a terminal, whether to keep
  the usual settings, and asks the two posture questions only after a "no".
  Without a terminal it asks nothing: with several models served it uses the
  first and prints the command that picks another.
- `init` with no model server on a terminal offers to skip for now (it saves
  the address and model you will use, unchecked) instead of exiting 1. Without
  a terminal it still exits 1.
- `plugins enable` offers your saved values as defaults, never shows a saved
  secret, and no longer writes an empty answer. On a plugin missing its install
  extra it prints the install command and asks nothing.
- The autoresearch proposer may now be your main model, served at the
  proposer's own address (a second local instance, or the same local server):
  a `proposer.model` equal to `provider.default_model` was refused before. So
  the proposer is either your local model again or a cloud API, and the setup
  step asks a cloud proposer's API key.
- `localharness propose` with no proposer says how to set one up, without an
  internal id.
- A vLLM server LocalHarness launches for a new install listens on 127.0.0.1.
  A config from an earlier release that launches one keeps listening on every
  interface: the first start writes `server.bind_all: true` into it, with a
  backup and one line, and `doctor` says how to keep it on this machine.
- The DGX Spark recipe publishes the server on 127.0.0.1 and says when to
  publish it wider.
- New installs no longer ship the `write(*/agents/*.yaml)` deny pattern: the
  agent may write agent files, and what they start or loosen waits for you at
  the next start. An existing config keeps the pattern; deleting it from
  `org.permissions.deny_patterns` lets the agent's `write` tool create
  specialists.
- The question for a key that is already stored reads `[stored key kept — type
  none to clear, or paste a new one]`, and names the old host when you have
  just changed the address. `none` now clears a stored Discord token; before,
  it stored the word.
- `start` names a key sent over plain http to another machine with one warning
  in its summary, and the autoresearch setup check does the same for the
  proposer's key. The key is still sent.
- `localharness mobile` with standard output not a terminal prints one line
  naming `--show-token` instead of the token, and draws the pairing QR on the
  terminal when it runs in one. A new home-screen install of the phone app asks
  for the token once.
- Discord's missing-token refusal names `localharness plugins enable dispatch`;
  a masked link is sent as its text followed by the plain address.
- `init` writes `config.yaml` with its keys in the order the settings are
  defined (`version`, then `provider`) instead of sorted; the values are the
  same.
- The packaged `tools/design-screenshot.js` is installed owner-only and
  executable (0700).

### Removed
- **The Discord token is no longer read from `~/.claude/channels/discord/.env`**,
  another program's file. Set `dispatch.discord.token` with `localharness
  plugins enable dispatch`; the deprecated environment variables still work
  until 0.17.0 (see 0.16.0's Deprecated).

### Fixed
- **Idle memory consolidation could hold every CPU core for hours.** While a
  session sits idle, memory re-reads the new turns of the session log and
  scores them against the stored facts with the embedding model, on CPU. It
  read each turn whole — tens of thousands of tokens of tool output — with
  torch on every core, and did so even when there were no stored facts to
  score against, so the work could change nothing. A phone session keeps its
  session alive, so this started as soon as the owner walked away and ran
  until the process was killed; on the maintainer's machine it held all 20
  cores for hours, and each new chat started the same work over, because a
  pass cut short recorded no progress. Now: with no stored facts at all, the
  new turns are marked read without touching the model; with facts that have
  no vectors yet (the model missing, or just changed), nothing is marked and
  the turns wait for the next pass; each turn is read by its first 4,000
  characters and the model's input is cut at 1,024 tokens for every encode;
  the model gets 4 CPU threads (fewer on a smaller machine), not the box; the
  scoring step starts no new turn after 60 s (its first turn always runs; the
  rest waits for the next idle pass); and a pass cut short by a session ending
  keeps the progress it made. Named gaps: an encode already running when a
  pass is cancelled finishes that one turn (about 7 s on 4 threads) and holds
  the model's lock, so a recall at that moment waits for it; the step that
  gives facts their vectors has no time bound of its own.
- `localharness plugins enable autoresearch` checks the proposer by sending
  it `proposer.api_key`; that check now reads the proposer's address and key
  from your machine-level config only, as `propose` does, and both
  `proposer.base_url` and `proposer.api_key` are now machine-level-only
  settings (a project's value is ignored with a startup warning), so a
  project's config file can no longer choose where your proposer key is sent.
  The check prints the host before it sends anything. This never shipped: the
  check is new since 0.16.0.
- The example plugin in `examples/plugin-template/` now requires LocalHarness
  0.16 or later; it said 0.15, which cannot load a v1 plugin.
- A config that fails to load or validate no longer prints a stored secret
  (the proposer's API key, or a plugin's token) in its error text or in
  `--json`, in any command. In 0.16.0 the key, or its last characters, could
  appear when a write was refused (`components set`, `plugins enable NAME
  --set`, `localharness model` and `/model`, `autoresearch adopt`) and in the
  error of every command that loads a config that does not validate or does not
  parse (`doctor`, `validate`, `start`, `components list` and `get`,
  `localharness model`, `config show`, `config migrate`). Error text now names
  where the problem is and what is wrong, with every stored secret masked (see
  Security); a YAML syntax error names the line and column, never the line's
  text.
- **`config show --json` and `components get extra_endpoints --json` work with
  peer endpoints.** They stopped with a TypeError in 0.16.0.
- `localharness init --force` now also clears the model and server choices
  saved in your global `overrides.yaml` (by `/model`, `localharness model`, a
  switch to another endpoint, or a re-run of `init`), which used to keep
  winning over the fresh `config.yaml`. It names the keys it cleared; plugin
  settings and every other key stay.

### Security
- **A project you clone can no longer choose where your requests and keys go,
  or what the harness launches or loads.** A project's `.localharness/` may set only what changes the
  agent's behaviour inside that project. The provider and proposer addresses
  and keys, peer endpoints, the `server:` launch section, the audit log path,
  hook plugins, the fetch allowlist, the remote lock, and an agent file's
  embedding model and kill file are machine-level only; a project's value is
  ignored with one startup warning naming the key and the file. SECURITY.md
  lists every one. A project's agent or division file that is a symlink
  leading outside its `.localharness/` (or sits in a symlinked folder that
  does) is ignored with one warning, and `localharness validate` skips it the
  same way: a symlink there used to slip past every project rule. A symlink
  among your machine's own agent files still loads as the file it points to.
- **"No" means no, and trust is for what you saw.** A project's agent files
  start their MCP servers only in a project you trusted, and only the set you
  approved: the trust question lists them, a Yes records exactly that list, a
  changed set is shown at the next `localharness start` on a terminal, and No,
  or no terminal, starts none, with one line saying how to allow them. A
  project's permissions only tighten, and session files inside a repository no
  longer count as having worked there.
- **What your own agent files start, load or loosen waits for one Yes.** The
  agent may still write specialists into `~/.localharness/agents/`. An MCP
  server, an embedding model or a looser permission added there or in the
  `agent:` section of your `overrides.yaml` (every agent's default layer), a
  looser permission in a division file, `org.yaml` or the `org:` section of
  your `config.yaml` or `overrides.yaml`, or a model-server launch command
  there (`server.binary`, `docker_image`, `extra_args`), applies after you
  confirm it at the next `localharness start` on a terminal, and stays off,
  with one line, until then (a launch command left off leaves the whole
  `server:` section off, so that start launches no server).
- **A tool script the agent writes is an unconfirmed shell command until you
  confirm it.** A script added to or changed in `~/.localharness/tools/` — a
  symlink there included, judged by its own name and what it points to — gets
  what any shell command gets in your mode (`guarded` asks, keyed on its path
  and content; `auto`, `trusted` and `unattended` run it) and is listed once at
  the next start on a terminal.
- **The agent's tools are refused the harness's settings files, for the shapes the gate reads.** Its `write`
  and `edit` tools, and the shell writes the gate reads, with `~`, `$HOME` and
  `${HOME}` expanded — onto the file (a `-t DIR` destination, `curl
  --output-dir` and `wget -P` included), a copy, move or link into the config
  folder of a file of that name, and an unpack, a copy of a folder's contents
  or a download whose name the server chooses into the folder, since what
  lands there is not known in advance — are refused for `config.yaml` and
  `overrides.yaml` in the session's config folder (`--config-dir` included),
  the default one and any project's `.localharness/`, whatever the mode; the
  model is told to ask you to run `localharness components set`, or to unpack
  or fetch elsewhere and copy the files it means. A file of any other name
  copied into the folder is an ordinary write. The rule covers those shapes
  only — SECURITY.md lists them and what it does not cover — so it is no
  backstop in `unattended`.
- **A `--config-dir` session protects its own config folder.** The six
  entries protected in a harness config folder (`config.yaml`,
  `overrides.yaml`, `trusted_workspaces.yaml`, `grants.yaml`,
  `declined_workspace_offers.yaml`, `plugins/**`) were matched only in the
  default `~/.localharness`, so in a session started with `--config-dir` the
  agent could write that folder's `plugins/` in `auto` without a question.
  The folder the session was started with and the default one are both
  protected now.
- **The `agent` tool names the boundary.** It still invites the model to build
  specialists from the tools the harness has, tells it never to write its own
  tool for something the harness already provides (web search, fetch, files,
  delegation), and says what waits for your confirmation.
- **`web_fetch` refuses non-public addresses.** Every address a URL resolves
  to, at every redirect (at most 5, followed by the tool itself), must be
  public: loopback, private, link-local, cloud-metadata, CGNAT and tailnet, and
  multicast addresses are refused however they are spelled, and the request goes
  to an address that was checked. Behind an environment proxy the name is
  checked here and the URL then goes to the proxy. `org.web_fetch_allow_private`
  admits a private service on purpose.
- **A page-query pattern cannot freeze the session.** `web_page_query` refuses a
  pattern over 128 characters and runs one with regex syntax in a separate
  process stopped after 1 second.
- **Every stored credential is masked where a command shows it.** `provider.api_key`,
  `active_endpoint.api_key`, each `extra_endpoints` entry's `api_key` and
  `extra_headers`, and an MCP server's `env` and `headers` are now secrets like
  `proposer.api_key` and the Discord token: `**********` in `components
  get/list/set`, `config show` and its `--json`, `validate`, `doctor`, error
  text, the `components set` audit record and the phone's failed-start message.
  `validate` no longer prints an MCP server's `env` and header values. The files
  hold the real value. The phone's failed-start message masks the provider,
  endpoint and proposer keys only.
- **The phone token stays out of logs.** `localharness mobile` prints the token's
  text only to a terminal, and only when it is created, rotated or asked for with
  `--show-token`. The event-stream cookie is now a value derived from the token
  that only GET routes accept; `--rotate-token` also clears push subscriptions; a
  freshly scanned QR's token wins over a stored one; and a malformed credential
  gets a 401, not a server error.
- **A model server LocalHarness launches listens on this machine.** A vLLM
  launch binds 127.0.0.1 (docker `-p 127.0.0.1:<port>:8000`, a binary
  `--host 127.0.0.1`) unless `server.bind_all: true`; a config that already
  launches one gets that setting written at the first start, so nothing breaks.
  With `server.require_api_key: true` the server is launched requiring your
  `provider.api_key`, passed in its environment, never on its command line.
- **The remote lock.** `channels.remote_unattended: false` refuses `unattended`
  and "always" from the phone and Discord with one line naming the setting; the
  terminal and Zed are unaffected, and the default keeps today's behaviour.
  SECURITY.md now says plainly that a paired phone or an allowlisted Discord
  account is as powerful as a shell.
- **Discord is harder to misuse.** ♾️ takes a second tap on a confirm message,
  as on the phone; the bot ignores its own reactions, pings nobody but the
  person it replies to, and shows every masked link's address; and it no longer
  reads another program's token file.
- **The terminal channel strips control sequences from model and tool text.** It
  removes escape, OSC, CSI and C1 control sequences from model text, tool
  output and plugin output before it prints them. `localharness memory
  list|show` and `localharness agent list` print stored text as it is, so a
  fact or an agent file the model wrote can still carry a sequence there (see
  Known limitations).
- **Files are owner-only from creation.** `init` makes the config folder 0700,
  a start makes an older one 0700, and the files the harness creates are 0600
  from their first byte. `init --force` saves the old `config.yaml` first and
  says where.
- **Turning on a plugin you installed asks once in a session.** `/plugins
  enable <name>` for a plugin you installed asks one yes/no question first;
  bundled plugins and the shell command ask nothing new.
- **No program is taken from the current folder by accident.** The programs
  the harness looks up by name — `bash` for `bash_exec`, `vllm`, `uv`,
  `docker`, `lms` and `nvidia-smi` — are found on your `PATH`, never in the
  folder you stand in: on POSIX every relative `PATH` entry is skipped, on
  Windows (which would search the current folder first) the empty and `.`
  entries are.
- **A start reaches only the servers you configured.** It no longer builds tiktoken's
  vocabulary (downloaded when not cached) or, with no MCP server configured,
  imports the MCP client library; a missing embedding model is one line in the
  start summary, downloaded the first time memory needs it, and a cached one
  loads from the cache with no network call (memory used to check
  huggingface.co each time it loaded the model). SECURITY.md lists every host
  a start may contact.
- **Memory loads its embedding model only from a checked folder, by its full
  path.** A model id is read from your Hugging Face cache (downloaded into it
  on a real miss), never from a same-named folder in the current folder, where
  a cloned project could ship one (0.16.0 loaded such a folder in the model's
  place), and a relative folder in `memory.embedding_model` is read from your
  config folder. A model whose files name code of its own (a module outside
  sentence-transformers, or `auto_map` or `trust_remote_code` in a config) is
  refused with one line; memory search and `remember` report it for the
  session, and nothing else stops.

### Known limitations (named, not hidden)
- `localharness memory list|show` and `localharness agent list` print stored
  text as it is: a fact or an agent file the model wrote can carry a terminal
  control sequence there. The terminal channel strips them; these two commands
  do not yet.
- A memory encode already running when idle consolidation is cancelled
  finishes its turn (about 7 s on 4 threads) and holds the embedding model's
  lock for that long, so a recall at that moment waits.
- During a `/plugins` restart the conversation is held only in memory: if the
  model server goes away between the two halves, the rebuild fails and the
  conversation is lost.
- The restart does not carry a `/model` switch to another endpoint (the
  rebuilt session uses the configured one), MCP servers' own state (they
  restart), `/reasoning` and `/verbose` (back to their configured values), or
  an agent being created with the creation wizard.
- To decide whether a plugin is already on, `/plugins enable` runs its check
  inside the session: for image with ComfyUI unreachable, the input can wait
  up to about 3 seconds.
- Once `localharness mobile` has run once, or a phone address is saved,
  `/plugins enable mobile` answers "mobile is already on.", so the address is changed
  from a shell with `localharness plugins enable mobile`.
- Pressing Enter at mobile's phone-address question in a session leaves the
  address unset, and the session then says "mobile: on, but not set up yet — not
  enrolled yet" until `localharness mobile` has run once, the normal state of a
  new install.
- memory asks its download question even when the `embeddings` package is
  missing, then downloads nothing and names the install line. The download
  itself was tested with the downloader faked; it is the one init's guided vLLM
  setup uses.
- `init --force` also clears a hand-set `org.context.max_context_tokens` from
  `overrides.yaml`: init's own change writes the same key, and the two cannot
  be told apart.
- An exported `LOCALHARNESS_ENDPOINT` or `LOCALHARNESS_MODEL` counts as
  `--endpoint` or `--model`: re-running `init` with either set skips "Keep it?"
  and goes straight to a change.
- A config written by init's guided vLLM setup keeps its managed `server:`
  block after a re-run changes to another server, so if the new server is down
  at start, `start` launches the old managed one.
- A first start on a terminal can ask init's one question and then the
  session's own "Trust this workspace?" question.
- A plugin you installed is asked its setup questions only from its second
  `plugins enable`: the first one turns it on before its manifest is read.
- During a `/plugins` restart, the closed input box's last frame stays in the
  scrollback above the setup questions.
- Enter at autoresearch's API key question keeps a key stored before, also
  after the address changed: the question then names the old host, and the key
  is sent to the new address until `none` is typed there (or `localharness
  components set proposer.api_key none` is run).
- What a trust Yes records is the MCP servers' commands, arguments, URLs and
  the names of their environment variables and headers. The scripts an
  approved command runs from inside the repository, and the values of those
  variables and headers, are not recorded, so changing them asks nothing.
- The first start after upgrading adopts, without asking, the MCP servers of a
  project you had already trusted and your own agent files, division files,
  `org.yaml` and tool scripts as they are; only later changes are asked about.
- The trust store is an ordinary file in your config folder. The questions
  guard what the agent writes with its file tools and the shell; code the agent
  is already running (an interpreter tool, which `auto` runs without asking)
  can rewrite any file you own, that record included, and a start believes the
  record it finds.
- Of your machine's `config.yaml` and `overrides.yaml`, the record a start
  confirms holds the `agent:` section, the looser `org:` permissions and three
  `server:` keys (`binary`, `docker_image`, `extra_args`) only. Code the agent
  runs can change any other setting in those files, other launch settings
  included, and the change takes effect at the next start without a question.
- In Zed, the mode shown before the first prompt can be one your own agent file
  sets that the start then withheld.
- A GET to a public host can still carry data out in its URL: that is
  `web_fetch`'s purpose. `bash_exec` and `python_exec` reach any address.
- The fetch guard resolves names on this machine, so a setup where only a proxy
  can resolve names cannot fetch a named host. Behind an environment proxy the
  proxy resolves a checked name again, so a DNS answer that changes in between,
  or a name the proxy resolves differently, reaches what the proxy can reach.
- A first address that silently drops packets costs the 20-second connect
  timeout before `web_fetch` tries the next checked address: pinning the
  request to checked addresses ended the old race between them.
- A model server LocalHarness launches requires no key unless you set
  `server.require_api_key: true`. The token counter calls the server's
  `/tokenize` without a key, and `init` sends none when it looks for a server,
  so a re-run of `init` does not find a server that requires its key.
- A launched server's `server:` section that lives only in your global
  `overrides.yaml` is not migrated: that server listens on 127.0.0.1 after the
  upgrade until you set `server.bind_all: true`.
- The settings-file rule does not cover `python_exec` and `cruncher_exec`,
  code run inline through a non-shell interpreter (`python3 -c`), a shell
  command that reaches the file by a route the rule does not read (another
  name or a link for it, a path through a variable, `sudo`, a copy or an
  unpack that lands there from above), or the harness's own CLI run by the
  agent.
- Outside `guarded` an unconfirmed tool script runs without asking, as any
  shell command does there. Files below a dependency or cache folder in the
  tools folder (`node_modules`, a virtual environment, `.git`) are not tracked;
  a script named through a variable or a
  glob, relative to an earlier `cd`, or written by the same command that runs
  it, is not recognised as one; one reached through a symlinked folder is
  judged as the file it points to; and `npm install` there lists
  `package.json` and `package-lock.json` once at the next start.
- A session started with `--config-dir` writes its machine trust record to the
  default trust store, under a key of its own. A start makes the folder
  `--config-dir` or `LOCALHARNESS_DIR` names owner-only (0700), even one you
  share on purpose.
- On Windows, a program the harness starts by bare name without looking it up
  first may still be found in the current folder, and the lookup rule above is
  untested there.
- No per-device phone tokens: `--rotate-token` re-pairs every device, and a
  `localharness mobile` already running keeps the old token until it restarts. The
  QR drawn on a terminal carries the token into its scrollback, and a token an
  older release printed into a log (a `localharness mobile | tee` log, journald)
  is still there until `--rotate-token` makes it useless.
- A home-screen phone app installed and paired before the upgrade cannot pair
  again after a rotation without being reinstalled, as before the upgrade.
- On Discord, ✅ on a confirm message whose question has already expired does
  nothing; the question above it says it was denied.
- Two `org.web_fetch_allow_private` edges fail closed: an allowlisted IPv4
  network does not admit the same address written as IPv4-mapped IPv6, and an
  allowlisted link-local IPv6 address is fetched without its zone, so it does
  not connect.
- The phone's failed-start message masks the provider's, the endpoints' and the
  proposer's keys only: the Discord token or an MCP server's `env` value quoted
  in that error is shown as it is.
- The remote lock refuses `unattended` and "always" only: a paired phone or an
  allowlisted Discord account can still switch to `auto` or `trusted` and
  answer the workspace trust question.
- Pictures the image plugin generates are written at your umask, outside the
  owner-only rule for files the harness creates.
- An MCP server that exits as soon as it starts can end `localharness start`
  with a traceback when another server is configured after it, and prints one
  at shutdown when it is alone. 0.16.0 does the same.

## [0.16.0] — 2026-10-02

This release adds a plugin system: one API, one loader and one trust model, for
plugins you install and for plugins that ship with LocalHarness. The first
features to ship as plugins are image generation, new in this release and
off until you turn it on, and the phone app (`localharness web`), on by
default. Memory, Discord and autoresearch now ship as plugins too, all on by
default. The plugin API that 0.15.0 documented is removed, so a plugin written
for 0.15 no longer loads: see Removed and Migration.

### Added
- **`localharness plugins`.** `list` shows every plugin with its state and the
  command that turns on one that is off, and names a removed plugin's settings
  still in a `config.yaml` or `overrides.yaml`; `info NAME` shows one plugin and
  the settings it owns.
  `enable NAME [--set KEY=VALUE ...]` and `disable NAME` write an
  `overrides.yaml`, never your `config.yaml`, and take effect at the next
  `localharness start`. `--workspace` writes a project's `overrides.yaml`
  instead; it is only for plugins that ship with LocalHarness (today: image, web,
  memory, dispatch and autoresearch).
- **Image generation, as a plugin (off by default).** The `image` plugin adds
  a `generate_image` tool, a `localharness generate-image` command and a
  `doctor` check for a ComfyUI server you run on your own machine. Turn it on
  with `localharness plugins enable image`: on a terminal it asks for the
  ComfyUI address and checks it; in a script add
  `--set comfyui_url=http://127.0.0.1:8188`. Settings: `image.comfyui_url` and
  `image.workflow` (machine-level only: a project cannot set them) and
  `image.timeout_s` (default 570). Pictures are saved under
  `<state dir>/artifacts/image/` and the phone app shows them inline. See
  `docs/reference-architectures/image-generation.md`.
- **Web protocol 3: `tool_names`.** `TurnCompleted` and `TurnFailed` carry the
  exact list of tools the model was offered that turn, so which tools it saw
  is answered by the session log. Additive; an older client ignores it.
- **Web protocol 4: `artifact`.** A tool result (`Observation`) can carry a
  typed `artifact` — plugin, kind, id, mime — that a plugin tool returned; the
  phone page shows an image artifact from `GET /api/artifacts/{plugin}/{id}`.
  Version 2 was never released. The page and the server ship together; a page
  written for another version says so in red.
- **The phone app (`localharness web`) is now the bundled `web` plugin, on by
  default.** `localharness plugins disable web` removes the command;
  `plugins list` shows `on (install \`localharness[web]\` to use it)` when the
  extra is missing, and a start without the extra no longer warns about it.
- **Web protocol 5: `screens`.** `/api/protocol` says which screens this
  session has — `memory` (the memory slot is occupied) and `pictures` (a
  picture folder is bound and incognito is off). The phone page shows the
  Memory and Pictures buttons only when they are on. No event or frame changed.
- **A picture gallery on the phone** (drawer → Pictures): newest first, 60 at
  a time, from this session's plugins only. `GET /api/artifacts` lists ids,
  type and size — no file paths, no prompts. Tapping a picture opens it full
  screen with only its time (UTC) under it.
- **`localharness web --incognito`**: starts in incognito. Today that covers
  pictures on the phone only — they are not kept there and the gallery is
  hidden. Memory, sessions and files on the box persist. Pictures the phone
  cached before stay until the browser evicts them or its site data is cleared.
- **An Incognito switch in the phone drawer** ("Incognito: on / off", with a
  one-line note of its scope): flips incognito for this server process, and
  turning it on also purges the phone's cache; `--incognito` sets the starting
  value.
- **Setup questions for plugins.** A plugin's manifest can list `setup` fields
  (`SetupField(key, prompt, default)`) and a short `setup_help` text.
  `plugins enable NAME` asks them on a terminal when no `--set` is given,
  writes the answers the way `--set` does, and runs the plugin's `doctor`
  check once. `--no-input` skips the questions; without a terminal they are
  never asked. `plugins info NAME` shows the `--set` spelling.
- **New project workspaces keep their state out of git.** `init --workspace`,
  and `start` when it creates a workspace, write `.localharness/.gitignore`:
  sessions, memory databases, logs and generated pictures are ignored;
  `config.yaml`, `overrides.yaml`, `agents/*.yaml` and `plugins/README.md`
  stay yours to commit. `doctor` points out an existing workspace without one
  and writes nothing.
- **Plugins you install.** LocalHarness finds a plugin in two places, both on
  your machine and never in a project: an installed package that declares a
  `localharness.plugins` entry point, in the same Python environment as
  LocalHarness, and a folder `~/.localharness/plugins/<name>/` whose
  `__init__.py` binds `plugin = <the class>`. Finding one reads package
  metadata and folder names only, and nothing of it is imported until you
  enable it. Enabling a plugin you installed is a machine-level setting and
  your trust grant, which a project cannot make for you (SECURITY.md,
  "Plugins").
- `localharness doctor` has a Plugins section: an enabled plugin's own checks,
  every other plugin's state, and the command that turns an available one on.
- **Plugin settings** live under `<name>:` and, for an agent, `agent.<name>`,
  and the plugin's own models check them. `components list` shows an enabled
  plugin's settings marked `(plugin: <name>)`, and `components get` and
  `components set` work on them. A plugin can mark a setting machine-level
  only (an endpoint, a credential, an access list); a project's value for it
  is then dropped with a warning.
- **Plugin commands.** An enabled plugin's commands are listed in
  `localharness --help`, and a command's module is imported only when it runs.
  They work on typer 0.25 and on 0.26 and later, which bundle their own copy of
  Click. A plugin's slash commands join core's in the one slash table: the REPL
  runs them, and `/help`, the input completer and the web channel's
  `/api/protocol` list them while the session that runs the plugin is live.
- **Artifacts.** A plugin can save PNG, JPEG or WebP images into a folder
  LocalHarness assigns it, under an id LocalHarness mints. The web channel
  serves them to a signed-in client at `GET /api/artifacts/{plugin}/{id}`, for
  a plugin that is on in the running session, cached as immutable.
- **The memory slot.** One plugin of kind `memory` can add a section to every
  turn's prompt, right after the guardrails. With memory on, the bundled
  memory plugin fills it; with memory off it is empty unless you install and
  enable another memory plugin.
- `localharness init` writes a `plugins/README.md` into your config directory
  that says how to install, enable and write a plugin; `init --workspace`
  writes one into the project saying plugins are never loaded from there.
- **An example plugin to copy**, `examples/plugin-template/`: one tool, one
  command, one slash command, one `doctor` check and two settings. Its README
  says how to install it with `uv tool` or into a virtual environment, and how
  to remove it.
- **A notice for plugins written for 0.15.** `plugins list`, `doctor` and the
  start banner name each one: it "was built for the 0.15 plugin API and is no
  longer loaded", with a link to how to port it. Nothing of it is imported.
- **`localharness init` asks two questions** when run at a terminal: may the
  agent change this machine (write and edit files, run shell commands), and
  should memory be on. "No" writes `org.permissions.mode: read-only` or
  `memory: {enabled: false}` (earlier development builds wrote
  `org.memory_enabled: false`, now deprecated in favour of `memory.enabled`;
  see Deprecated). With memory off, no memory store is opened
  and no memory tool is registered; memory files already on disk stay. A
  project's own `.localharness/config.yaml` can set either key for that
  project. A scripted `init` asks nothing and keeps the defaults.
- **Memory is the bundled `memory` plugin, on by default.** `memory.enabled`
  turns it off (`localharness plugins disable memory`, per project with
  `--workspace`). Its tools, settings (`agent.memory.*`, listed by
  `components list` as `(plugin: memory)`) and prompt section are unchanged.
  `doctor` checks each memory database (read-only) and that the embedding
  model is in the local cache, without loading it or using the network.

- **Discord is the bundled `dispatch` plugin, on by default** (needs the
  `dispatch` extra, `uv sync --extra dispatch`). `localharness start --channel
  discord` behaves as before for the same messages: same reactions, same
  2000-character replies, same permission prompts. It is built so another chat
  platform can be added inside the plugin without changing the rest of
  LocalHarness.
- **Discord settings:** `dispatch.discord.token`, `dispatch.discord.allow` (the
  user ids that may talk to the bot), `dispatch.discord.channels` (empty = any
  channel the bot can see) and `dispatch.discord.ack` (the reaction added to a
  message when the agent takes it, default ✅). Set them with
  `localharness plugins enable dispatch --set discord.token=… --set
  discord.allow=<your user id>` or `localharness components set
  dispatch.discord.<key> …`. The token, the allow list and the channels are
  machine-level only: a project's value is dropped with a warning. The ack may
  be set per project. `components list` shows them as `(plugin: dispatch)`, and
  `doctor` says whether Discord is configured.
- **Pictures go to Discord.** When a tool produces an image (the `image`
  plugin), the bot posts it as a file in the conversation it is answering.
- **Plugin API additions** (all optional; `PLUGIN_API_VERSION` stays "1"):
  `PluginManifest.channels` (the `--channel` names a channel plugin provides),
  `SetupField.secret` (the setup answer is not echoed), a `"warn"` doctor
  status (shown, never counted as a failure), the channel attributes
  `bare_mode_command` and `start_banner`, and an optional `make_channel(name,
  bus)` plugin method. See spec 09.
- **Autoresearch is the bundled `autoresearch` plugin, on by default.**
  `localharness plugins disable autoresearch` sets it aside: `autoresearch`,
  `experiment` and `propose` leave `localharness --help`, the `proposer.*` and
  `sentinel.*` rows leave `components list`, and nothing on disk is deleted
  (the experiment archive and your settings stay). `plugins enable
  autoresearch` brings them back. Its settings keep their names, `proposer:`
  and `sentinel:`. The bench and its holdout rule are unchanged and do not
  depend on the plugin. `doctor` shows which proposer model and address are
  configured, without the key and without contacting it.
- `plugins info NAME` names the core settings a bundled plugin keeps under
  their old names (for autoresearch: `proposer:` and `sentinel:`), and its
  `--json` has a `sections` key (`[]` for every other plugin).
- **Plugin API addition:** `PluginManifest.sections`, for plugins that ship
  with LocalHarness only; a plugin you install that declares it is refused at
  load. `PLUGIN_API_VERSION` stays "1".

### Changed
- `init` writes `memory: {enabled: false}` when you decline memory. `/memory`
  is hidden while memory is off. While memory is on, `doctor` reports a
  missing embedding model, or a missing embeddings extra, as a failure.
- `/memory` is listed after `/quit` and `/exit` in `/help`, the input
  completer and the web channel's command list (`commands[]` in
  `/api/protocol`), and `memory` moved among the plugin commands in
  `localharness --help`: plugin commands follow core ones. Output
  of every `/memory` and `localharness memory` subcommand is unchanged.
- The train benchmark was run on a live 27B model before and after the bench
  moved onto the memory plugin, one run after the other, and no scenario's
  success rate dropped significantly; with at most 20 runs per scenario only a
  large drop would show, and the two runs' prompts were not identical (the
  earlier one ran from a longer directory path, which the system prompt names,
  so each of its prompts was 54 tokens longer).
- If the memory database cannot open, memory is off for that session: the
  startup summary names the error, and no memory section, memory tool or
  phone memory screen exists. Before, start carried on without a store and
  said "in-memory mode".
- With memory off, the phone's memory routes answer 404 (they answered 409
  before a session bound). With memory on, they read memory only through the
  memory slot.
- `doctor`'s web lines now come from the web plugin's check. A web token file
  that is not mode 600 is now a counted failure (`doctor` exits 1); before, it
  was only a red line. Without the `web` extra, `doctor` shows only the
  plugin's needs-extra row.
- `start --channel` names come from the core channels and the bundled channel
  plugins (`acp`, `discord`, `terminal`, `web`); an installed plugin cannot add
  one. `--channel web` and `--channel acp` point you at `localharness web` /
  `localharness acp`.
- **`GUARDRAILS.md` reaches the model with memory on or off.** Core reads
  `orgs/default/GUARDRAILS.md` from your global config directory on every turn
  of the agent you talk to. Before, only memory read it, so a session without
  memory never showed it to the model. The agents it delegates to are still
  not given the file.
- **Every tool declares four safety facts**, `ingest`, `host`, `result_origin`
  and `gate_family`, and each default assumes the worst. The capability floor
  and the store that holds tool results read a tool's declarations instead of
  its name, and the permission gate reads `gate_family` for every tool it does
  not recognise by name. For built-in and MCP tools, the gate and the floor
  decide as before. A plugin tool whose declarations let it bring in outside
  content, including one that declares nothing, is kept from the root agent,
  and the start banner names it.
- A tool from a plugin you installed cannot declare its way past a question: a
  `gate_family` that would be asked about less often than a tool with no family
  (`allow`, `network`, `shell` or `write`) counts as no family, and the start
  banner says so.
- A large tool result that is moved out of the prompt is stored as outside
  content unless its tool declares that it wrote the text itself. MCP tool
  results and `web_page_query` results are now stored that way, like web
  pages: the agent can read them back, but the cruncher does not take them as
  input.
- The newest large tool results are no longer protected from eviction by count
  alone. Together they may hold a quarter of the context window; past that,
  the oldest of them are evicted too. The newest one always stays.
- An unknown top-level config key (a typo, or the settings of a plugin you have
  since removed) is still refused, and the error now says why and what to do:
  ``not a LocalHarness setting, and no installed plugin is named `<key>` — if a
  plugin you removed used it, reinstall that plugin or delete this section``,
  under the file and line that hold it. `validate` names `overrides.yaml` and
  the line for an unknown key under its `agent:` section, where it used to
  blame the agent's own file.

- `start --channel discord` refuses, before the session starts, when the
  dispatch plugin is off (``run `localharness plugins enable dispatch` ``) or
  its extra is missing (naming `localharness[dispatch]`); before, a missing
  extra failed only once the channel started. `plugins disable dispatch` is how
  you turn Discord off. It never falls back to the terminal.
- Discord's refusal texts name the settings keys first: `Discord bot token
  missing — set dispatch.discord.token …` and `Discord allowlist empty — set
  dispatch.discord.allow …`.
- A Discord user id or channel id must be digits. A non-digit id in
  `LOCALHARNESS_DISCORD_ALLOW` or `LOCALHARNESS_DISCORD_CHANNELS` is now refused
  by name; before, it was accepted and never matched anyone.
- Secret settings are never printed. `plugins enable --set`, `components set`
  (its receipt, `--json` and audit event), `components list`/`get`, `plugins
  info`, `doctor`, error messages and the setup prompt show `**********`.
- `plugins enable NAME --set …` now says when the plugin's install extra is
  missing, instead of only "takes effect on the next start".
- `autoresearch`, `experiment` and `propose` are listed among the plugin
  commands in `localharness --help`, so the order of that list changed. Each
  command's own `--help` is unchanged.
- Running a command of a bundled plugin that is off (for example `experiment`
  with autoresearch off, or `web` with web off) now prints ``command
  'experiment' is provided by the autoresearch plugin, which is off — run
  `localharness plugins enable autoresearch` `` and exits 4. Before, it said
  `No such command` and exited 2, which a script reading `experiment run`'s
  exit code would take for the reject-holdout verdict.
- `proposer.api_key` is shown as `**********` wherever it is displayed
  (`components list`/`get`/`set`, `plugins info`, `doctor`).
- `localharness` no longer imports the experiment loop at startup; its code
  loads only when one of its commands runs.

### Deprecated
- `org.memory_enabled` — use `memory.enabled`. Still honoured at every config
  layer until 1.0 (a layer's own `memory.enabled` wins), with one startup
  warning naming the files that set it.
- The Discord environment variables `LOCALHARNESS_DISCORD_TOKEN`,
  `LOCALHARNESS_DISCORD_ALLOW`, `LOCALHARNESS_DISCORD_CHANNELS` and
  `LOCALHARNESS_DISCORD_ACK`, plus `DISCORD_BOT_TOKEN` and the file
  `~/.claude/channels/discord/.env` — use the `dispatch.discord.*` settings.
  Each still fills a setting you have not set, one setting at a time, so you
  can move one key at a time. Each one used prints a warning at start and in
  `doctor` (not a failure). They stop working in 0.17.0.

### Removed
- **0.15.0's plugin API.** LocalHarness no longer loads `localharness.tools`
  or `localharness.hooks` entry points, or `plugins/<dir>/manifest.yaml`
  folders; 0.15.0's `start` loaded all of them in every session, with nothing
  to turn them on. The `on_agent_start`, `on_agent_end` and `on_event` hooks
  are gone (nothing in 0.15.0 called them), and so are `HookSystem`'s
  `register_impl`, `call_agent_start`, `call_agent_end` and `call_on_event`
  methods and its `loaded_plugin_names` property. The `pre_tool` and
  `post_tool` hooks remain.
- `components list` no longer has a `hooks.<name>.config` row for each loaded
  hook plugin. The `org.hooks` setting is still accepted.
- The Python import paths `localharness.channels.DiscordChannel` and
  `localharness.channels.discord_config_from_env` (and the module
  `localharness.channels.discord`) are gone, with no alias. The channel now
  lives in the dispatch plugin; settings and behaviour are unchanged.

### Fixed
- `localharness acp` (Zed and other Agent Client Protocol editors) brings up a session again. In 0.15.0 the new `--channel` check inside session start did not list `acp`, so every editor session failed at bring-up with "unknown channel 'acp'". ([#165](https://github.com/ahwurm/localharness/issues/165))
- `localharness web` without the `web` extra prints its install hint again (it
  crashed with a starlette import error before).
- Autoresearch could not adopt a harness-level (`org.*`) change once it had
  adopted any agent-level (`agent.*`) one: every later `org.*` adoption was
  refused and its proposal marked `adoption_rejected`.
- The web history drawer listed every subagent's own session log, as rows
  titled with raw ids. They are hidden now, from search too; the logs stay on
  disk.
- Right after a machine booted, the terminal could count you as present before
  your first keystroke, so the pending-decision bell rang when it should have
  stayed quiet (contributed by @mjdufresne, #164).
- Waiting for web push notifications still being sent could spin at 100% CPU
  forever if one finished just as the wait began. Only a wait with no time
  limit could, and only the test suite waited that way: `localharness web`
  waits with a limit when it shuts down and was not affected.
- `start` ran the root agent on a bare default config when its agent file
  would not load, without a word: the file's permission mode, deny patterns,
  `workspace_root`, budget, MCP servers, memory and context settings were all
  dropped, so a `read-only` agent ran in `auto`. It now refuses with the
  loader's error, naming the file and line, and exits 1; `doctor` reports the
  same error instead of "Config valid". The commonest cause is a removed
  plugin's `agent.<name>` entry left in `overrides.yaml`. An agent file that
  still carries a key an earlier release removed (such as
  `memory.predictive_gate`) now gets that named error where it used to get a
  silent session.
- `org.permissions.mode` never reached a session: sessions ran in the agent
  file's mode, or `auto`, whatever the org said, so `init`'s "No" printed
  "Read-only sessions" and sessions still ran in `auto`. A session now runs in
  the agent's own `permissions.mode` when the agent file (or `agent:` in
  `overrides.yaml`) sets one, else in `org.permissions.mode`, else in `auto`.
  The workspace trust question, `/mode` and Zed's mode picker all show that
  mode. When an agent sets a looser mode than the org, it keeps its own and
  `start` prints one line naming both.
- A misspelled core key, such as `provder:` for `provider:`, was reported as a
  removed plugin's leftover section. It now gets "did you mean `provider`?".
- A project's own config could switch the capability floor off: a
  `.localharness/config.yaml` (or `overrides.yaml`) in a repository setting
  `org.enforce_capability_floor: false` turned off, for every session started
  inside it, the rule that keeps a web-reading tool and a host-changing tool
  out of one agent. Only your global config can set it now; a project's value
  is ignored and `start` prints a warning naming the file.
- `start --channel discord` waited forever when the Discord login failed (a
  token Discord rejects, the Message Content intent turned off, no gateway). It
  now exits with `Discord login failed — <reason>`, without the token. Tested
  against a stand-in for the Discord library, not a live login.

### Migration
- A plugin written for 0.15 no longer loads, and nothing migrates it for you.
  LocalHarness names it in `localharness plugins list`, `localharness doctor`
  and the start banner. Port it to a `localharness.plugins` entry point:
  spec 09, "Plugins written for 0.15"
  says how.
- When you uninstall a plugin, delete its `<name>:` section and its
  `agent.<name>` entry from `overrides.yaml` and `config.yaml`. A leftover
  `<name>:` section is refused like a misspelled key, and
  `localharness plugins list` and `localharness validate` say where each
  leftover is.
- If you set `org.permissions.mode`, it now applies to every session whose
  agent file sets no mode. If it is `unattended`, sessions will stop asking:
  check it before upgrading. A workspace's org mode may only tighten the
  global one.
- If you start Discord from the `LOCALHARNESS_DISCORD_*` variables, move them
  to settings before 0.17.0: `localharness components set
  dispatch.discord.token <token>`, then the same for `allow`, `channels` and
  `ack` if you set them, then unset the variables. `localharness doctor` lists
  each variable still in use.

### Known limitations (named, not hidden)
- Image generation, the phone app, memory, Discord and autoresearch ship as
  plugins. `/memory` and `localharness memory`
  are the memory plugin's own commands now; with memory off neither exists.
  The bench builds memory through the plugin.
- A subagent's cruncher run asks the memory plugin for a write handle, and
  the plugin gives none: cruncher gists are not stored (as in 0.15).
- The phone's memory screen lists, searches, shows a fact's history, edits
  and forgets; it has no promote button.
- Incognito does not yet make the box forget: memory, sessions and pictures
  are still written to disk. Today it only keeps pictures off the phone.
- Reopening Pictures while an older page is still loading can put that page
  into the fresh grid.
- LocalHarness does not start ComfyUI or download its model files;
  `plugins enable image` and the reference doc say what to run.
- `pre_tool` and `post_tool` do not fire for a subagent's tool calls, and a
  hook written as `async def` never runs.
- `plugins enable` and `plugins disable` write no audit event;
  `components set` does.
- `localharness --help` imports each enabled plugin's package and plugin class
  to read the commands it declares.
- The terminal does not display artifacts; the phone page shows image
  artifacts only. The example plugin's tool names the file it saved, so the agent can tell you
  where it is.
- `localharness validate` does not check an enabled plugin's own settings: a
  misspelled key in its section passes `validate`, while `plugins list` and
  `doctor` report the plugin as failed.
- `localharness doctor` does not show which plugin tools the capability floor
  keeps from the root agent; the start banner names them.

- The Discord plugin is tested offline against a stand-in for the Discord
  library. It has not yet been run against a live Discord server: logging in,
  the reactions and a real file upload are unverified.
- Files that people upload to the Discord bot are not passed to the model; the
  turn sees the message text only.
- The dispatch plugin has one settings section, `dispatch.discord.*`. A second
  chat platform added to it today would share Discord's token, allow list and
  channels.
- `localharness start --help` still lists `discord` when the dispatch plugin is
  off; `start --channel discord` then refuses and says how to turn it on.
- The Discord token is stored as plain text in the global `overrides.yaml`
  (mode 600 when LocalHarness writes it).
- `components set proposer.api_key …` writes the key as plain text to the
  global `overrides.yaml`; no command prints it back.
- Two cases still give a script an exit code that `experiment run` also uses
  for a verdict: when the config cannot be read, an off plugin's command gets
  `No such command` and exit 2 (reject-holdout); and when an on plugin's
  command fails to import, it exits 1 (reject-train).
- With autoresearch off, `components list` still shows its
  `autoresearch.enabled` row, like every other plugin that is off.
- Only plugins that ship with LocalHarness may own core settings under their
  old names (`PluginManifest.sections`); a plugin you install cannot.
- What the `remember` tool returns is treated as trusted text, while what
  `memory_search` and `memory_get` return is treated as untrusted: a fact
  recalled by search is fenced as untrusted, the confirmation of a write is not.
- The phone's memory screen now reads memory through the memory plugin. This is
  tested on the server only; it has not yet been checked on a phone.
- Five memory event types (`MemoryGateFired`, `ExpectationAttached`,
  `OutcomeObserved`, `SurpriseScored` and `TurnEndMicroPassCompleted`) are still
  defined, but nothing sends them: a listener waiting for one never hears it.
- The `agent.memory.inject_into_context` setting is accepted but does nothing;
  no code reads it.
- While memory is on, `doctor` counts a missing embeddings extra or a missing
  embedding model as a failure, so an install without them now fails `doctor`.
- Until 0.17.0 the Discord token can also come from `DISCORD_BOT_TOKEN` or from
  the file `~/.claude/channels/discord/.env`, not only from
  `LOCALHARNESS_DISCORD_TOKEN`: either is used when `dispatch.discord.token` is
  not set.
- The bench turns memory on only for the scenarios that seed it (the same on
  both sides of a comparison), with background consolidation off; the seeds are
  written through the memory plugin's own store.
- The before-and-after benchmark under Changed is weak evidence: `bench
  compare` itself reports that run as unstable, the comparison has limited
  statistical power, and one memory scenario's success rate dropped, though
  not by enough to be significant. Read it as "no large regression found",
  not as proof that nothing changed.
- This release's startup time was measured with four of the five bundled
  plugins loaded (the `dispatch` extra was not installed), not with all five.
- Apart from the capability floor and the permission settings that SECURITY.md
  names, a project's `org` settings (such as `org.audit_log_path`) still merge
  over your global ones. They have not yet been checked one by one for whether
  a project value can loosen a protection.

## [0.15.0] — 2026-09-19

The memory system was rebuilt from the ground up: the model itself is now the
similarity engine behind every recall, and the rule-based machinery it replaces
(write gates, tag graphs, keyword heuristics, time-decay scoring) is deleted.
This release also carries everything staged since 0.14.1, folded in below.

### Added
- **Resonance memory** — every similarity judgment (search ranking, idle replay,
  duplicate detection) is made in a local embedding model's representation space
  (`Qwen/Qwen3-Embedding-0.6B`, CPU, configurable via `agent.memory.embedding_model`).
  There is deliberately **no fallback**: without the `embeddings` extra installed,
  memory search and `remember` return a plain error naming the fix instead of
  silently degrading to keyword matching.
- **Dreaming** — the idle consolidation pass now replays the session's own
  event-stream ledgers: each turn's attention is distributed over stored memories
  by resonance (that accumulated *standing* is what ranks the injected memory
  index), co-firing memories are bound into groups the model names, and writer
  bets are settled. The amount digested is the pass's only clock — an idle store
  does not decay.
- **Writers ledger** — every memory write is a bet: a new memory's belief starts
  at its writer's measured track record (log-odds), a re-sighting from another
  session adds evidence on the existing row (the model judges "same claim"),
  a contradiction subtracts and scores against the writer, and dreaming settles
  paid/lost outcomes from the store's own tables.
- **Forgetting, gated** — with `agent.memory.archival.enabled` on, dreaming
  archives memories that score below the store's own proven-useful line (the
  minimum salience over memories that were actually recalled or owner-touched —
  computed from the data, never configured). Archived rows leave every recall
  path and restore byte-identical via `localharness memory restore`.
- Named groups render in the injected memory index; the loading budget
  (`agent.memory.max_notes_chars`) is now the whole admission gate — no
  confidence floors, no strength gates, no count caps.

### Changed
- Salience is one currency everywhere: `ln(1+standing) + truth log-odds +
  declared stakes`. Importance is purely declared (the one human input) —
  nothing mints it from tags or sources anymore.
- `memory_search` ranks by meaning, not FTS; a zero-hit search still records the
  retrieval moment (what was asked is a measurement too).
- Owner-facing keyword lookup (the web memory page's search box, `localharness
  memory list/search`, the REPL `/memory search`) keeps FTS text matching as its
  FILTER — text matching at query time is search — but now orders results by the
  same salience currency as everything else. The last ACT-R/recency scorer is
  gone with the rest.
- The REPL `/memory` overview shows named groups + recent memories (the tag tree
  is gone with the tag system).

### Removed
- **The rule-based memory machinery, ~24k lines**: the prediction-error write
  gate, the predictive/surprise gates and their trigger-word lexicons, transcript
  mining, the tag graph (classify/discovery/clustering), the chapter writer, the
  gist hierarchy, reconciliation, the ACT-R clock scorer, importance priors, the
  corroboration ladder, and ~45 `agent.memory.*` config knobs. A config still
  carrying a deleted knob fails loudly and names the dead key — nothing is
  silently ignored.

### Migration
- Memory schema migrates additively to v10 on first open. Existing stores keep
  every row; facts get vectors on the first idle pass. `pip install
  "localharness[embeddings]"` (or `uv sync --extra embeddings`) is required for
  memory retrieval and writes.

---

The staged 0.14.2 work, released here:

### Changed
- **A compaction summary now stays in the session. Long sessions stop re-summarizing
  and stop hitting the emergency floor every iteration.** Until now a summary was
  built for one request and thrown away: the session's own history never shrank,
  so past 80 % every later request re-summarized a bigger middle with a fresh model
  call, three times a turn, and then the floor cut history mechanically on every
  iteration after that (the open half of #145). The summary is now written back
  into the history in place, at the same safe cut the stage used, so a later
  request starts from the shorter history and usually needs no model call at all.
  A previous summary is rolled into the next one, so the prompt carries one
  summary and the head stays the session's first messages. A summary bigger than
  what it replaces is never written back.
- **A context-window overflow from the server no longer ends the turn.** The
  harness plans against the window in your config; the server serves whatever it
  serves, and when the two disagreed (a model swap, a server restarted smaller,
  llama.cpp's default 4096) the 400 came back as `turn failed — llm_error` with
  no hint that size was the problem. The refusal is now recognized by its wording
  on vLLM, llama.cpp and LM Studio; the harness adopts the window the server
  named (or the refused request's own size when it named none) for the rest of
  the session, rebuilds against it, and sends once more. A second refusal in the
  same turn ends it with a message that names the window and the fix.
- **The summarizer's own request is bounded by the window it is clearing.** A
  middle span that accumulated for many turns could overflow the window inside
  the summarizer itself, and that failure was swallowed as a warning before the
  turn overflowed downstream. Its input is now capped at a quarter of the window,
  a previous summary carried whole, every other message cut down to fit.
- **An eviction stub now says what it replaced, and the prompt's last message lists
  everything that is out of view.** A stub used to read `[tool result evicted — ~N
  tokens — call tool_result_get('id')]`: a token count and a handle, no tool, no
  path. A model re-reading its history could not tell which stub was the notes it
  had read three turns ago, and one composed a draft from grounding it no longer
  held. The stub now carries the tool and its first argument (`read_file
  /notes/y120.md`), and when any stub is in the prompt the last message ends with
  one `[out of view: …]` line naming them all, newest last, capped at 1 % of the
  window. Nothing is written to session history and the prefix cache is untouched:
  the note rides on the one message that changes every turn anyway.
- **Calling a tool that does not exist now says so, and names the nearest one.**
  `Tool 'delegate' not found or not permitted for agent 'x'` folded two cases into
  one sentence, and a model retried it three times while a human reading the same
  line concluded the tool "needs to be trusted". A name nothing answers to is now
  `Unknown tool 'delegate'. Did you mean: agent?` — nearest by spelling, or by
  group, which is how `delegate` finds `agent`. A tool that exists but is not this
  agent's is a separate `permission_denied` error that says so.
- **In `auto`, a call on the blacklist no longer stops the agent. It is parked
  for a human, and the turn carries on.** Until now the gate asked, and a
  terminal or Zed question waits with no deadline, so a turn stopped dead the
  moment nobody was at the keyboard. `auto` is the mode you get without picking
  one, and a prompt that can hold the loop open for an hour is the wrong shape
  for it. The gate now records the call as a pending decision, hands the model
  "needs a human (pending #N); continue without this step, work around it if
  you can, and mention pending #N in your final answer", and lets the turn run
  on. The same call staged a second time is told "already pending as #N; do not
  retry it". Nothing waits for you. The queue does.
- **You answer whenever you get back: `/pending` lists, `/approve [N]` runs
  one, `/deny [N]` drops one.** With no number they take the oldest. An
  approval is a one-shot pass for that one call, not a remembered answer:
  nothing is written to `grants.yaml`, and the model is told "human approved
  #N, run it now if it is still useful", so the agent loop stays the only thing
  that ever dispatches a tool. The queue is keyed by the whole call, the tool
  plus its exact arguments, and not by the command class, so approving
  `rm -rf ~/notes` never covers `rm -rf ~/photos`. All three commands work in
  the terminal, as plain text from Discord, and typed into Zed's prompt box.
- **The terminal shows what is waiting under the input box.** One line,
  `⏸ 1 decision pending  #3  bash: rm -rf ~/old-notes   ctrl+y run · ctrl+n skip
  · /pending`. `ctrl+y` approves the oldest right away and `ctrl+n` skips it;
  mid-turn the model picks up an approval on its next step. The bell is tied to
  whether you are there: if you typed within the last five minutes, which is
  the idle window your desktop uses, it rings once when something is parked; if
  you were away it stays quiet, and your first keystroke back prints "while you
  were away: N decisions pending".
- **Discord carries the two answers on the notice itself.** The message gets a
  ✅ (run it) and a ❌ (skip it) reaction plus the `/approve N` spelling in the
  text. Reacting resolves the decision and blocks nothing, and there is no
  timeout on it, because nothing is being held open to time out.
- **Zed's native permission dialog is no longer used in `auto`.** The notice
  arrives as one line of agent text, and `/approve N` typed in the prompt box
  answers it. `guarded` and `trusted` still raise the dialog, because being
  asked is what those modes are for.
- **A hard refusal now tells the model that nobody can approve it.** The
  ungrantable deny list, `sudo`, the shipped `rm -rf` deny defaults, the
  destructive docker commands, was refused with the word "denied" and nothing
  else, so the model could not tell it apart from a question still waiting and
  stopped to write prose asking the human to run the command by hand. The
  refusal now says it is on the never-run list, that no one can lift it, and to
  continue without the step.
- **Unchanged.** `guarded` and `trusted` still ask with a blocking prompt,
  because someone who chose them wants the dialogs. `unattended` is untouched.
  The one trust question per never-seen workspace at startup is untouched, and
  it still blocks, because there is no session to carry on with until it is
  answered. `permissions.ask.timeout_s` now only has an effect in `guarded` and
  `trusted`.

### Known limitations (named, not hidden)
- The pending queue lives in the running session and is not persisted. Restart
  and whatever was parked is gone.
- A `/approve` typed into the terminal box while a turn is running is queued by
  the input router and lands after the turn ends. The hotkeys are the path that
  reaches a running turn.
- The model may already have worked around the step by the time you approve it,
  which is why the approval reads "if it is still useful" rather than "run it".
- The shipped deny default still refuses `rm -rf` inside your own project
  before the queue is ever reached, and no `/approve` lifts a deny. Whether
  that default should change is a separate ruling, still open.
- Answering from Discord by reaction needs the REPL wiring that ships in this
  same release. It is not something an older session picks up.
- An answer the model is already writing when you press ctrl+n may still mention the item, because the denial reaches it as words on its next step, not mid-sentence.

## [0.14.1] — 2026-09-11

### Changed
- **The default permission mode is now `auto`, and it asks about the
  workspace instead of about your work.** v0.14.0 defaulted to `guarded`,
  which asked once about each new thing and remembered the answer; used for
  real, it stopped people repeatedly during ordinary work, and a gate that
  interrupts ordinary work is one you learn to click through. The thinnest
  interaction that is still honest is the product: the first time a session
  opens a workspace, LocalHarness asks **once** whether you trust it — the
  same `~/.localharness/trusted_workspaces.yaml` record that already decided
  whether a project's own `.localharness/` config is loaded — and after that
  everything runs except a named blacklist. Three ways past that question, in
  order: a decision recorded here or above here (nested folders inherit), then
  evidence that you have already worked here (any session file in the
  workspace's own `.localharness/`, or the global store for a home-rooted
  session), then the question itself. A "yes" is recorded forever; a "no" is
  recorded too and runs the session in `guarded`; a channel that cannot ask
  and has no record runs `guarded` and records **nothing**, so the next
  interactive session still gets its one question. An explicitly configured
  `permissions.mode` skips the question entirely. In Zed it arrives as a
  permission dialog with two buttons, *Trust this workspace* and *Not now*.
- **What still asks in `auto`, every time, with no answer remembered —
  `AUTO_BLACKLIST`, and nothing else.** One structure in `agent/gate_types.py`
  with four fields: `target_scoped_verbs` (`rm`, `rmdir`, `chmod`, `chown`,
  `chgrp`, `truncate`, `find`, and the Windows `Remove-Item`/`del`/`rd`
  spellings) when the target is outside the project, protected, or
  unresolvable; `irreversible_signatures` wherever they point (`sudo`, `su`,
  `doas`, `dd`, `mkfs`, `shred`, `format`, `diskpart`, `git push --force`,
  `git push --delete`, `git reset --hard`, `git clean -f`);
  `protected_paths_workspace`, which in `auto` is `.git/**` plus the
  behaviour-changing files of `.localharness/` (`config.yaml`,
  `overrides.yaml`, `plugins/**`), with the home and system sets applying in
  full; and `pipe_to_shell`, a download whose sink takes its program from
  stdin. A call the gate cannot read at all — a non-string command or path —
  asks too. **Everything else runs without asking.** Deliberately not on the
  list: `docker` in any form (the shipped deny patterns already refuse
  `docker stop`/`kill`/`rm`/`compose down` outright), every other git
  subcommand including `branch`, `stash`, `checkout` and `restore`, `.env` and
  key files inside the project (a deny pattern covers `.env`), a command name
  computed at runtime (`eval "$(direnv hook bash)"`, `$VAR …`), interpreters,
  `python_exec`, subagents, MCP and plugin tools, network reads, and writes
  anywhere else — including elsewhere in your home directory. Recorded
  refusals still deny in `auto`, and your deny patterns still deny before the
  gate speaks at all. `AUTO_BLACKLIST` is deliberately not reachable from
  `permissions.ask.*`; `localharness ask-rate --traces DIR --mode auto`
  reports which entries actually fired over your own traces.
- **The harness's own directories are protected by file, not wholesale.**
  Under `~/.localharness` only `config.yaml`, `overrides.yaml`,
  `trusted_workspaces.yaml`, `grants.yaml`, `declined_workspace_offers.yaml`
  and `plugins/**` are protected — the files that change what the harness does
  next. Agents, tools, session state, memory and history under it are
  bookkeeping and are not. The same shape applies in-project:
  `.localharness/config.yaml`, `overrides.yaml` and `plugins/**`.
- **New protected paths: the system directories.** `/etc`, `/usr`, `/bin`,
  `/sbin`, `/lib`, `/lib64`, `/boot`, `/var`, `/opt`, `/root`,
  `/srv`, macOS `/System`, `/Library`, `/Applications`, and Windows
  `C:\Windows`, `C:\Program Files`, `C:\Program Files (x86)`,
  `C:\ProgramData`; `/tmp` and `/var/tmp` are exempt. A mode that allows
  ordinary writes needs the places a mistaken write is unrecoverable named
  explicitly; they are `permissions.ask.protected_paths_system`.
- **One startup question, not two.** The separate `No workspace here —
  create ./.localharness for this project?` offer is gone. In a project with
  no workspace, the trust question is the only thing asked, and a "yes"
  records the trust **and** creates `./.localharness`, so that project's
  sessions, memory and state live with the project from then on. A "no"
  creates nothing, is remembered, and runs the session in `guarded`. Where
  `./.localharness` already exists only the trust half applies.
- **`permissions.workspace_root` is no longer filled in for you.** A
  workspace layer used to set it to the project folder silently, which put
  "where files are written" in two places at once. The gate owns the boundary
  now; the loader fills nothing. A `workspace_root` you write yourself is
  unchanged and still a hard confinement — write, edit and `bash_exec` outside
  it return `permission_denied`, with no prompt and no grant that lifts it.
- **A folder you have already worked in is never asked about.** The trust
  question is for a folder this machine has never run a session in; a
  workspace with earlier LocalHarness sessions behind it is recognized, the
  trust is recorded, and one line says so instead of a dialog. Recognition
  reads **earlier** sessions only — the session doing the asking never counts
  itself. Prior use is
  taken as consent — SECURITY.md names that as a gap rather than hiding it.
- **`unattended` is settable from a channel.** `/mode unattended` in the
  terminal, `mode unattended` in Discord, and the Zed picker now reach it,
  alongside `/mode auto`. It used to be config-only; a session that turns its
  own gate off is a decision a person can make out loud, and a scheduled job
  still writes `permissions.mode: unattended` in its config.
- **A session in `$HOME` no longer asks about every write.** With no project
  boundary there is nothing to cross, so `auto` treats the directory you
  started in as the target boundary for the destructive-file rule and lets
  ordinary writes through; protected paths and irreversible operations still
  ask there.
- **`guarded` is the old behaviour and is now opt-in** —
  `permissions.mode: guarded` in config, or `/mode guarded` for one session.
  It is unchanged: ask once per new thing, remember the answer in
  `~/.localharness/grants.yaml`. `trusted` is `auto` plus a prompt for
  destructive operations aimed **inside** the project; `read-only` and
  `unattended` are unchanged, and `unattended` is still what a scheduled job
  writes in its config. Strictness now orders `unattended` < `auto` <
  `trusted` < `guarded` < `read-only`, and a project layer may still only
  raise it.
- **`mode: auto` in an older config is now simply the real mode.** It used to
  load as `guarded` with a deprecation warning; the name it always wanted
  exists, so it loads as itself and the warning is gone. `manual` still maps
  to `guarded`.

## [0.14.0] — 2026-09-11

The permission spine: one deterministic gate in front of every tool call, so the
harness interrupts you when something crosses your project boundary or looks
destructive, and stays quiet otherwise. Read SECURITY.md, "Human approval gate",
for what it stops and the named gaps it does not.

### Breaking
- **`permissions.allow_patterns` is gone, with an automatic repair.** Every
  `localharness init` before v0.14 wrote `allow_patterns: []`; the first
  `localharness start` after upgrading strips the key for you (timestamped backup,
  announced), or run `localharness config migrate` yourself. If yours held entries,
  they are listed as they are removed — no release ever honored them. Remembered
  answers live in `~/.localharness/grants.yaml`, written only when a human answers
  a prompt.

### Added
- **A human approval gate on every tool call, subagents included.** One pure
  verdict — deny, then the classes that ask every time (destructive shell,
  protected paths, no boundary at all), then your remembered answers, then the
  ask-once classes, then allow. The boundary is derived from where you stand
  (nearest in-project `.localharness/`, else the git top level, else the current
  directory), never configured; config may only narrow it. `$HOME` or above means
  there is no boundary, said out loud rather than pretended away. Network reads
  and reviewable in-workspace edits never ask; a channel with nobody to ask
  refuses and warns once.
- **Remembered answers in `~/.localharness/grants.yaml`.** An "always" is keyed by
  the workspace's resolved path with mandatory provenance; a "never" is a refusal
  record under the same key, so it denies exactly what the prompt named and nothing
  else (never a text pattern that would also catch `scp` when you said no to `cp`).
  Nested folders inherit. A `grants.yaml` inside a
  project tree is never read — a cloned repo cannot pre-approve itself. No CLI
  verb: the prompt is the interface, the file is the escape hatch.
- **Four session modes and `/mode`.** `guarded` (default), `trusted`, `read-only`
  switchable per session from the terminal (`/mode <name>`) or Discord
  (`mode <name>`); `unattended` — every ask becomes an allow, which is exactly how
  v0.13 behaved — is config-only and never a default. Bench pins it, so scores are
  unmoved by the gate.
- **`localharness ask-rate --traces DIR`** (hidden): prompts per session over a
  trace corpus, counted from the new `PermissionAsked` / `PermissionResolved` bus
  events, or replayed through the real verdict for traces that predate them. It
  prints the SLO next to the measured rate and its own caveats.
- **`ToolSchema.group`** — every builtin now names its family (`fs.read`,
  `fs.write`, `shell`, `code`, `delegate`, `web`, `memory`, `mcp/<server>`). The
  gate reads it, and it is the seed of the v0.14 exposure taxonomy.
- **`localharness acp` — LocalHarness in Zed's agent panel.** An Agent Client
  Protocol server over stdin/stdout: text streams as it generates, tool calls tick
  with the right icon, edits go through Zed so they land in the review pane (and
  therefore never ask), and the permission gate renders as Zed's own dialog with
  *allow once / always here / no / never here* — two buttons only for the classes
  that ask every time. The mode picker offers guarded, trusted and read-only; stop
  cancels the turn. Setup and an honest "not yet" list are in
  [docs/zed.md](docs/zed.md).
- **Permission prompts in Discord are answered with a reaction.** The bot posts the
  question and the three reactions it accepts: ✅ allow once, ♾️ always in this
  workspace, ❌ no. A call in a class that cannot be remembered shows only ✅ and ❌,
  with the legend saying so.

### Changed
- **`permissions.mode: auto` and `manual` are deprecated.** Both load as `guarded`
  with a warning. A project layer may only raise strictness — an agent file asking
  for a looser mode or a wider `workspace_root` is ignored with a warning, the same
  narrow-only union `deny_patterns` already used.

### Removed
- **`permissions.allow_patterns`.** It never did anything, and as a config key it
  was a loosening surface that travels with a repository. An empty one (what old
  `init` wrote) is dropped with a warning and stripped by `config migrate`; a
  populated one fails validation with that explanation. Grants live in the global
  store — see Breaking above.

### Fixed
- **`chmod 777` was only blocked at the start of a command** (#159). The shipped
  deny list anchored `chmod 777 *`, so `find . -exec chmod 777 {} \;` and
  `cd build && chmod 777 out` walked past it — `sudo` and `rm -rf` already shipped
  both the bare and embedded forms, `chmod` did not. The embedded pattern is added
  and the defaults revision bumped, so an existing `config.yaml` picks it up on the
  next start.

The rest of this section is the gate's own pre-release hardening. None of it was ever
in a release — the gate itself ships here for the first time — and it is listed so the
shipped behavior is on the record rather than discovered.

**What the shell classifier now sees:**
- `docker` is judged by its subcommand instead of its name: the operations that run
  code on the host or destroy state ask every time, `ps`/`logs`/`images`/`inspect` are
  reads, and `build`/`pull`/`push`/`tag`/`login` are ordinary commands you can grant
  once. A bare `docker` entry made all of them ungrantable.
- Wrapper flags no longer hide the command behind them — `command -p ls` and
  `exec -a name cmd` are peeled like the wrappers they are, so the signature is the
  real command's.
- `git`'s destructive subcommands are named individually (`branch -D`, `remote remove`,
  `stash drop`/`clear`, `checkout`, `restore`), and the destination of `git clone`,
  `git init` and `git worktree add` is checked as a write target like any other path.
- `powershell`, `pwsh`, `cmd` and `wsl` are classified as interpreters, with their
  destructive verbs on a named list — the Windows side of the same boundary. The list
  is enumerated, not parsed; SECURITY.md, "Named gaps", says what that misses.
- More paths are protected: `.git-credentials`, `.netrc`, `.npmrc`, `.pypirc`, the
  cloud CLI credential directories, and the Windows credential stores.

**Fail closed, not open:**
- A tool parameter that is not a string is refused rather than stringified into a
  verdict about something the gate never inspected.
- An error inside the gate denies the call and tells the model why, instead of raising
  and ending the turn.
- `grants.yaml` is written under a lock, so two sessions answering prompts at the same
  time cannot lose one another's answers.
- `org.permissions.ask` set at the org level is honored outside a workspace too; it
  was read only when a workspace layer applied.
- Config files are written `0600` — a grants file and a config file both carry
  security decisions and neither should be world-readable.
- `config migrate` keeps the five newest backups and prunes the rest, instead of
  leaving one timestamped copy per upgrade forever.
- A config deprecation notice is a log record, not a `DeprecationWarning`: under
  `-W error` or `PYTHONWARNINGS=error` the warning became an exception inside
  validation, which broke `config migrate` — the documented repair for exactly those
  configs.

**Prompts and what they report:**
- A cancelled prompt publishes its resolved event, so `ask-rate` counts the session
  correctly instead of leaving a question open forever.
- A prompt raised by a subagent names that subagent, so it is clear who is asking.
- A denied call no longer counts against the turn's action budget; refusing work
  should not consume the budget for doing it.
- Zed (ACP): MCP servers passed in by the editor are announced as unsupported rather
  than silently ignored; an `@`-mention in the prompt is announced rather than dropped;
  `SIGTERM` tears the session down cleanly; and the permission dialog is paired to its
  call by id, so two prompts in flight cannot answer each other.
- The terminal draws its permission prompt under the output lock, so a streaming reply
  cannot overwrite the question.
- A Discord prompt that times out says so in the channel instead of going quiet.

## [0.13.3] — 2026-09-09

The orchestrator's out-of-the-box path, dogfooded on a real multi-file
project with a slow thinking model. Every item here is something that made a
turn look hung, end early, or do more work than it needed: a status row that
said "working" for twelve minutes, a generation that fell into a loop nothing
could see, a 30-minute clock that killed productive work, and an `edit` tool
the model never reached for.

### Added
- **The status row says what the model is doing, not just "working".** With the
  reasoning stream off, every phase of a reply looked the same: a spinner and the
  word working, for twelve minutes at a time. The row now shows three things: the
  phase of the last delta, colored, with its icon and live token tally — `⋯
  thinking 2.3k`, `✎ writing 410`, `◆ tool call 120`, or `… waiting` before the
  first delta (queue wait or prefill); the elapsed time, which turns into a red
  `silent 14s` when no delta has arrived for ten seconds mid-stream; and the
  tok/s figure that was already there. The tally is an estimate from the same
  chunk-to-token ratio the rate uses (chars/4 before a ratio has been measured).
  `LLMClient.stream_snapshot()` exposes the live picture, poll-cheap.
- **A generation that locks into repetition is stopped mid-stream, not at the cap.**
  Observed live (qwen3.8-27b, 2026-09-08): the model's hidden reasoning fell into
  `413, 313, 213, ` and stayed there for the rest of a 16,384-token reply while the
  status row said "working". Nothing could catch it — the repetition guard only
  inspects the final text once the stream ends, a typed nudge lands on the next
  request, and an output cap merely postpones the cut, after which the cap grows.
  The stream consumer now watches the tail of everything it receives, reasoning
  and content alike, and aborts the request the moment a short unit has repeated
  back-to-back across a 1,200-character window; closing the stream ends generation
  server-side. The loop records the abort in the ledger as an `llm_response` with
  `finish_reason="degenerate"`, re-prompts once with `presence_penalty=1.5` for the
  rest of the turn (Qwen's own guidance for thinking-mode repetition, applied only
  after a loop was seen, never as an ambient default), and a second abort ends the
  turn as a failure that says why. `LLMClient.complete` / `stream_complete` take a
  per-call `presence_penalty`, sent only when set.

### Changed
- **No turn time limit by default.** `permissions.budget.max_duration_minutes` now
  defaults to `null`, which means no limit; write a number to pin one, exactly as
  with the output cap. The old 30 minutes could not tell a runaway from slow
  hardware: live (2026-09-09, qwen3.8-27b at ~20 tok/s), a productive
  13-iteration turn resuming interrupted work — 56,000 output tokens, every step
  landing — was ended by the clock between iterations at 39 minutes, and its
  continuation faced the same wall. What actually stops a turn that has gone
  wrong is `max_actions`, the stuck detector, the mid-stream repetition guard,
  the per-chunk silence timeout, the kill file, and Ctrl-C; those are unchanged.
  Built-in subagents keep their own bounded budgets. A `config.yaml` written by an
  older `init` still carries `max_duration_minutes: 30.0` and still pins it —
  delete the line or set it to `null`.
- **`edit` comes with `write`, and both tools show their work.** A fresh install's
  root agent has always held `edit` alongside `write` and `bash_exec`, but the
  model never reached for it: a yaml-defined subagent that listed `write` got no
  `edit` at all, and neither tool said what actually changed. Now a child whose
  `tools.add` names `write` gets `edit` too (same capability class — the
  capability floor and the grant gate treat both as host-dangerous — and an
  explicit deny of `edit` still wins). `edit` returns a unified diff of the
  change, cut at 40 lines, so the model can verify an edit without re-reading the
  file. `write` over an existing file reports the line delta, and when the change
  touched a small slice of a long file it says so and points at `edit` — the
  write still lands, because refusing it would cost a full round-trip, which is
  minutes on a local model. The `ToolConfig` docstring finally lists `edit` among
  the global built-ins.

## [0.13.2] — 2026-09-08

### Changed
- **There is no output cap by default any more. The model decides when it is
  done.** When nothing in your config sets `max_tokens` or `default_max_tokens`,
  the harness now leaves the `max_tokens` parameter out of the request
  altogether — not a large number, not a number derived from your window, no
  number at all. The model generates until it has finished, and the context
  window your server serves is the only thing that ends a reply. That is what a
  long-running task needs: a task that takes twelve thousand tokens to finish
  correctly should take twelve thousand tokens, and nothing in the harness should
  be deciding otherwise on a guess. Write a number in config and it is honored
  exactly, on every request, as it always has been.
- **This replaces the derived cap that 0.13.1 shipped one release ago.** 0.13.1
  computed an unset cap as a quarter of the served window with a 4,096 floor —
  32,768 tokens on a 131,072-token window. The arithmetic was defensible and the
  number was still arbitrary: a quarter is a guess about how long your reply
  ought to be, made by us, in a file you never opened. The derivation is deleted
  rather than retuned. The 128,000 bound still exists, but only as the largest
  value the config fields will accept from you — nothing derives a cap for it to
  bound.
- **What keeps a runaway generation in check is not a token count.** The
  protections that actually catch a model that will not stop are the
  degenerate-repetition guard (a reply that is one line repeated is stopped and
  called out, not published as an answer), the per-chunk stream timeout (a model
  that has genuinely stopped producing tokens ends the request, and a model that
  is still streaming is left alone), and the kill file (`localharness kill`, which
  ends the turn whatever it is doing). Those are the safety nets. An arbitrary
  cap was never one of them — it truncated good work as readily as bad, which is
  the failure that started this.
- **Two things to know on upgrade.** A `config.yaml` written by an older `init`
  carries `default_max_tokens: 4096`, and that line still pins your cap at 4,096
  — delete it, or set it to `null`, which is what `init` writes now, to get the
  uncapped default. And with no cap in the request, a reply that comes back
  marked as cut off can only mean your context window filled up, so the harness
  no longer offers to raise a cap in that case: it says the window is full, and
  compaction is what makes room. Where you have configured a number, the
  fit-to-window and grow-on-cutoff behavior from 0.13.1 is unchanged.
- **Open companion item: the request timeout is still a constant.** The read
  timeout is a fixed 600 seconds, per chunk rather than per reply, so a streaming
  model resets it on every token and the constant bounds silence rather than
  length. With no cap left in the request there is no token count to derive a
  timeout from either, which leaves the measured decode rate as the only honest
  input. `docs/reference-architectures/gaps.md` §1 carries the arithmetic and
  states plainly what has and has not been measured.

## [0.13.1] — 2026-09-04

A fix train from running 0.13.0 on real work, on Linux and on Windows. A long
task that promised a next step and then stopped, a startup that quietly deleted
its own warnings, a picker that crashed on an agent's name, a Windows upgrade
that reported failure after succeeding, and a drafting session whose every
composing step spent the whole output cap on hidden reasoning, came back empty,
and closed as a success — plus the workspace layer offering itself to projects
that do not have one yet.

### Added
- **`start` offers to make a workspace when your project has none.** The layer
  has always been there — almost nobody finds `init --workspace` before reading
  the docs, and the moment you want one is the moment you start the harness
  inside a project. So a `start` that finds no `.localharness/` anywhere above it
  now asks once: create `./.localharness` for this project? Default no. Yes
  scaffolds it and the session continues with that layer already active, so there
  is no "now run it again". This is the only prompt in the harness that writes to
  disk, so it stays silent and creates nothing when there is no terminal, when
  `--no-input` is passed (`start` takes the flag now), when `--config-dir`,
  `LOCALHARNESS_DIR` or `LOCALHARNESS_HOME` named a directory, when a workspace
  was already found up-tree, and in `$HOME` or the global config directory —
  none of which are a project. A closed stdin answers no.
- **A declined offer is remembered, once per directory, ever.** The answer goes
  in `declined_workspace_offers.yaml` next to your global config — never in the
  project — and only an answered prompt records anything, so a session that could
  not ask has not spent your decision. Nothing else reads that file: `init
  --workspace`, or simply making the directory yourself, still gives you a
  workspace whatever you once answered. If the file is unreadable you get the
  question again rather than a silently skipped one.
- **A repeated stuck-nudge now says something new.** Where you have raised
  `agent.baton_gate.max_nudges` above its default of 1, the second and later
  nudges quote the model's own announcing words back to it and name the two ways
  out — do it with a tool call, or say plainly that you are done or blocked —
  instead of repeating the first nudge verbatim. At the default bound nothing
  changes: the single nudge is the same message as before.
- **Terminal colors from the architecture diagrams.** The entity hues on
  localharness.dev's architecture plates — memory cyan, tool purple, provider
  amber — are now the terminal's, at startup and inside every turn, so a tool
  call in the scrollback is the same color as the tool box in the diagram. Names
  take the color; message bodies stay neutral, and success/error keep green and
  red, because a verdict is not a type. One knock-on you will see: the agent has
  taken the accent green, so your own input is now the site's ink rather than
  green.
- **Live reasoning stream: `start --show-reasoning`, `terminal.show_reasoning`,
  `/reasoning`.** Thinking models were dead air: the client already assembled
  `reasoning_content` from the stream but nothing surfaced it, so a 3-minute
  think looked identical to a hang (`--verbose` is per-component startup detail,
  not this). Reasoning deltas now flow from the stream consumer to the terminal
  channel, which prints them as dim `⋯` lines — line-buffered, with a long
  unbroken paragraph streamed in pieces and the tail flushed when the reply
  lands. Off by default; the sink is always wired so `/reasoning on|off` toggles
  it mid-session. Needs the server's reasoning parser (vLLM `--reasoning-parser`,
  llama.cpp `--reasoning-format`, Ollama think); without one the thinking is
  inline `<think>` text the harness strips.
- **A Platform support section in the README** (Linux / Windows), and
  Git for Windows named as the Windows requirement `bash_exec` has always had.

### Changed
- **The per-reply output cap is the configured value, fitted to the window, and
  grows when a reply is cut off.** `start` sent `DEFAULT_MAX_TOKENS` (4,096)
  whatever `default_max_tokens` or the agent's `max_tokens` said, and the reply
  reserve it was clamped into was the same flat number — so raising the value in
  `config.yaml` changed nothing (the live session carried `default_max_tokens:
  8192` and still asked for 4,096; five empty replies of ~170 s each, no draft,
  and the cruncher's extracts cut mid-sentence for the same reason). Now the
  agent's resolved `max_tokens` (agent yaml → division → org `default_max_tokens`)
  is what the session and the `/model` swap refit send; the shared reply
  reserve grows to hold it (bounded at half the window; the small-window curve is
  unchanged); every request is fitted to the window's real headroom
  (`window − prompt − window/64`, prompt taken from the server's own
  `prompt_tokens` when it reports usage) so a larger cap can never push
  `prompt + max_tokens` past the served window; and a reply that ends with
  `finish_reason="length"` doubles the cap for the retry within that headroom —
  for an empty reply, for a truncated tool call, and for a truncated final
  answer, which used to ship with its tail missing and is now re-prompted once.
  The raised cap is kept for the agent's life. `LLMClient.complete` /
  `stream_complete` take a per-call `max_tokens`, and the `llm_response` Action
  carries `output_cap`, so the ledger says what each request asked for.
- **…and when you have not set one, that cap auto-derives from the served context
  window** instead of being a bigger number picked by us. An unset
  `max_tokens`/`default_max_tokens` now means "a quarter of the window this
  session runs in, and never below 4,096 tokens" — the served window, or the
  smaller `max_context_tokens` you pinned: 32,768 on the 131,072
  the reference setup serves, 8,192 on a 32K one, and unchanged on anything
  small, where the 4,096 floor still meets the same reserve curve as before
  (an 8,192-token window still asks for 1,024). A quarter is not a taste number —
  the reply reserve grows to hold the cap but is bounded at half the window, so a
  quarter is the largest fraction that always fits inside that bound with history
  keeping the other three quarters. It is computed where the served window is
  first known (`start`'s window probe, and again on a `/model` swap, so moving to
  a roomier model widens the reply instead of carrying the old window's number),
  and it only sets the STARTING cap — the per-request fit and the grow-on-cutoff
  above still apply. It is bounded above by the same 128,000 the `max_tokens`
  fields validate against, so a derived default can never land somewhere you
  could not have typed by hand. A number you write in config is used exactly as
  written, including 4,096. One consequence worth knowing on slow hardware: the
  default worst-case reply is now 8x longer than the arithmetic in
  `docs/reference-architectures/gaps.md` §1 assumed, against a request timeout
  that is still a constant — that section says what is and is not known about it.
- **An org-level `default_max_tokens` in `config.yaml` reaches your agents at
  all.** The chain read `org.yaml` — a legacy standalone file nothing in the
  harness has ever written, since `init` writes `org:` *inside* `config.yaml` —
  so the org rung of "agent → division → org" was dead on every real install and
  the value in the file you have was inert. It is now read from `config.yaml`
  (both layers, workspace over global), and a division that sets no `max_tokens`
  of its own no longer shadows it with a schema default. Two consequences worth
  knowing on upgrade: an org cap you had set and assumed was working starts
  working, and a `config.yaml` written by an older `init` carries
  `default_max_tokens: 4096`, which now pins the cap at 4,096 — delete that line
  (or set it to `null`, which is what `init` writes now) to get the derived one.
  `default_temperature` and `default_model` have the same dead rung and are
  deliberately left alone here; switching on a temperature that has been inert in
  someone's config is a change that needs its own decision.
- **A linked git worktree counts as inside the project it was cut from.** `git
  worktree add` leaves a `.git` *file*, not a directory, and the repository walk
  stopped there — so the main checkout's `.localharness/` one level up read as
  config from outside your tree, and the harness asked the one-time trust
  question about your own repository. The file names its parent repository, and a
  workspace at or below that parent is now inside. A submodule's `.git` file has
  the same shape and reads the same way. SECURITY.md documents the rule.

### Fixed
- **A long task that ends on "Let me check the config…" gets nudged instead of
  accepted.** The gate that catches a reply announcing work it never did was
  missing the plainest form of it. "Now let me confirm…" was caught; a bare "Let
  me confirm…" — the same announcement in different grammar — was not, so the
  promise was delivered as the answer and the turn ended. Both forms now share
  one list of action verbs. Separately, and worse, the detector split the reply
  into sentences on every `.`, so a closing sentence containing a filename was cut
  at the dot: for "…check the settings.json format expectations" it judged the
  fragment "json format expectations" and found nothing to catch. Any filename,
  version or decimal in a final sentence did that. A sentence now ends at
  punctuation followed by a space or the end of the text. Closing courtesies like
  "let me know if…" are still accepted, and a subagent that ends this way is
  reported to its parent as having produced no result rather than passed off as a
  finding.
- **`start`'s startup summary no longer deletes its own warnings** (#157). The
  warnings were appended inside square brackets and printed through Rich, which
  read the whole group as one formatting tag and removed it. Every degraded
  startup — memory fallen back to in-memory, a hook that failed to load — printed
  a clean-looking summary and told you nothing.
- **An agent named `[old] proj` no longer breaks the agent picker** (#158). Agent
  names were rendered as markup in the roster table, so a bracketed name lost the
  bracketed part, and a name that looked like a closing tag crashed the picker
  outright. Names are now literal text.
- **`localharness update` on Windows stops reporting a failed upgrade that
  worked** (#156). `uv` installs the new package and then copies the launcher over
  `localharness.exe` — which on Windows is the running program, and is locked, so
  the copy failed and `update` printed "upgrade command failed" to someone whose
  package had just been upgraded. The upgrade is now handed to a detached process
  that finishes after `update` exits. macOS and Linux are untouched, and a genuine
  failure still fails.
- **`autoresearch report` prints an undo that works.** The adopted-mutation inbox
  offered a `git revert` line for a commit that has not existed since adoption
  moved to the config overlay in 0.13.0. It now prints the `localharness
  components set <path> <old value>` that actually reverses the change, taken from
  the value the archive already stores.
- **The `kill_file` setting no longer claims the harness deletes the file.** It
  never has: the kill switch is checked by existence and left in place, so it has
  to be removed by hand or the next session stops at its first step too.
- **An empty completion no longer ends the turn as a success.** Observed live
  (qwen3.8-27b): two replies ~3 minutes apart with no text and no tool call — the
  whole output budget spent on hidden reasoning — and the turn completed
  `success=True` with a STALE narration line ("Now let me pull the reference
  examples…") as its summary, because the #91 fallback resolves the last in-turn
  assistant text. The loop now re-prompts once with a message that names the cause
  (not the "only a confirmation" nudge), and a second empty reply ends the turn as
  a failure whose summary says so. The `llm_response` Action now carries
  `finish_reason` and `reasoning_chars`, and history.jsonl records the real
  finish_reason instead of a hard-coded `"stop"`, so the ledger can say why a
  reply was empty.
- **Windows `bash_exec` had no coreutils from a PowerShell-started harness.**
  Discovery preferred `Git\usr\bin\bash.exe` over the `Git\bin\bash.exe` wrapper.
  The inner binary inherits the harness's PATH as-is — no `/usr/bin` — so `mkdir`,
  `ls`, `cp` and friends were all `command not found` (observed live: three
  `mkdir -p` calls in one session, every one reported ✓; the only files that
  landed were the ones the `write` tool created parents for itself). The suite
  never caught it because pytest under git-bash already has `/usr/bin` on PATH.
  The wrapper, which sets PATH before exec'ing the inner bash, is now searched
  first, and the Store `WindowsApps\bash.exe` WSL alias is rejected alongside the
  System32 stub. A regression test strips Git entries from PATH before running
  `command -v mkdir`.
- **A `bash_exec` command that could not RUN is a tool failure, and its exit code
  is visible either way.** Every non-zero exit used to be `success=True` with the
  code tucked in metadata — and metadata never reaches the model, which reads
  `output` alone on success — so the terminal showed ✓ and a `mkdir` that had
  said `command not found` read as done. Exit 127 (not found), 126 (not
  executable) and abnormal termination now fail — usually there is nothing to
  rephrase, the thing asked for is missing, unrunnable or dead — and because the
  loop forwards `.error` (not `.output`) on failure the command's own output
  travels inside the error message (`exit code 127: …mkdir: command not found`).
  Abnormal termination means both of its spellings: a signal on POSIX (a negative
  code) and an NTSTATUS crash on Windows, which arrives as a large *positive*
  number because `GetExitCodeProcess` returns a DWORD — a rule written for
  signals alone would have called the same segfault a failure on Linux and a
  success on Windows. 126 and 127 are the shell's convention, not a reserved
  range: a program is free to exit 127 meaning something of its own, and it will
  be reported as a failure it did not have. That is the deliberate side to err
  on, since 127 from the shell is the git-bash bug this exists for. Every other
  non-zero exit stays an ordinary result — `grep` with no match, `test -f` on a
  missing file and `diff` on differing files are answers in the language commands
  are written in, and calling them tool failures fought the idiom — but the
  result now opens with an `exit code N` line, so the code the model could not
  see before is in the text it actually reads. No `|| true` needed.
- **`bash_exec` no longer inherits the harness's stdin, and a timeout kills the
  whole process tree.** Observed live (Windows): `cmd /c "…"` under git-bash —
  MSYS path-converts the `/c` flag, cmd starts interactive on the inherited
  terminal stdin and sits there; the inner 60s timeout's `proc.kill()` reached
  bash alone, the orphaned cmd.exe kept the stdout pipe open, `communicate()`
  blocked, and the base-class outer timeout fired at 65s instead. stdin is now
  `DEVNULL`; on timeout the tree is killed (a Windows job object — `taskkill /T`
  does not reach git-bash's forked children, verified; the command's own process
  group on POSIX) and the post-kill wait is bounded.
- **`memory_search` hides operational memory unless asked for it.** A
  `gate/resolved_error` row whose value quoted a file path was the top hit for
  four unrelated queries in one 50-call session, ahead of the handful of real
  facts. `gate/`, `predgate/` and `learned/` keys are filtered out unless the
  query names them (e.g. "gate", "lesson"); the clustering pass already excluded
  the same namespaces.

## [0.13.0] — 2026-09-04

Workspace layering. A `.localharness/` folder in a project now carries its own
agents, config, and memory, layered over the machine-wide `~/.localharness/` —
so the many projects on one machine stop pouring their lessons into each
other's context (#150).

### Added
- **Workspace layers: a `.localharness/` folder in your project, over the global
  one.** At session start the harness walks up from the current directory and
  the first `.localharness/` it finds becomes the workspace layer; the nearest
  one wins. The walk stops at `$HOME` and never treats the global
  `~/.localharness/` as a workspace, so a session in your home directory is
  unchanged. With no workspace up-tree — or an explicit
  `--config-dir`/`LOCALHARNESS_DIR`, which still skips discovery entirely —
  behavior is identical to 0.12.
- **A trust prompt for config reaching in from outside your project.** A
  workspace at or under the directory you are working in loads silently; you are
  inside that project. One found anywhere else asks once, and the answer is
  stored globally, so it is one prompt per directory, ever. With no terminal
  attached the layer is skipped with a notice on stderr instead of prompting or
  loading — an unattended run cannot be talked into adopting a stranger's config.
- **Config deep-merges, with two rules that do not bend.** The workspace value
  wins per key. `org.permissions.deny_patterns` is the exception: the two layers
  *union*, so a workspace can add a deny there and can never remove one the
  global config set. Provider settings stay where the hardware is — nothing ever writes
  a provider block into a workspace, and `localharness model` always edits the
  global file.
- **Agents union by name; a collision goes to the workspace, wholesale.** The
  delegation registry sees both layers. A name defined in both resolves to the
  workspace's file, and that file replaces the global one entirely rather than
  being merged into it field by field — so a project-local agent is exactly the
  file you can read, not a blend of two.
- **Per-project memory and state.** Where a workspace applies, `memory.db`,
  `MEMORY.md`, history, sessions, bus events, and the audit log all live under
  the project's `.localharness/`, subagents included. This is the sharpest half
  of the feature: memory was the most context-polluting thing to share.
- **`agent.memory.recall_scope`** — `workspace` (the default), `global`, or
  `both`; under `both` every injected line carries an origin token, so you can
  see which store a fact came from. It moves *reads* only: `remember`, the write
  gate and the consolidation pass always write to the session's own store. There
  is no value of this knob that makes a project's session write into your global
  memory.
- **`/memory promote <id>`** — the one deliberate bridge across that line, one
  fact at a time. Bare, it previews and writes nothing (it does not even open the
  global store); `/memory promote <id> confirm` copies the fact across with its
  provenance recorded, and `revert` retires that copy.
- **`init --workspace`** scaffolds `./.localharness/` for the project you are
  standing in instead of configuring the machine.
- **`doctor` reports the layering**: both layer paths, the winning layer for
  every key the workspace overrides, and which revision of the shipped security
  defaults your config is on — with the date it last migrated and where the
  backup was written.
- **`localharness config show`** prints the effective merged config together with
  the file that set each key.
- **`components` reads the workspace layer too**, and `set` prints the file it
  wrote to.
- **Filesystem confinement defaults to the project root** in a workspace session
  — the leash comes free with the layer. Read honestly: a default that narrows
  what the tools reach by accident, not a sandbox. See Known limitations.

### Changed
- **`agent list --json` emits plain, valid JSON.** It was printed through the
  Rich console, which wraps at the terminal width: at width 80 a newline landed
  mid-string and the output would not parse, and wider it parsed but Rich had
  eaten the markup-looking substrings out of the data itself. It now goes through
  a plain writer, so piping it into `jq` works at any width.
- **Registry layer names say which layer they mean.** `global-config`,
  `global-overrides`, `workspace-config` and `workspace-overrides` replace the
  old `project` and `user` — where `project` in fact meant the *global*
  `config.yaml`, and the word "global" appeared in neither. The rename covers the
  registry and CLI vocabulary; the persisted `ComponentMutated.layer` audit field
  keeps its historical value so old event logs stay readable.
- **`org:` deny patterns written in `config.yaml` now reach enforcement.**
  Tool-call enforcement read only a standalone `org.yaml` — a file `init` has
  never written, because it writes the `org:` section inside `config.yaml`. The
  org policy people actually have was therefore never enforced. Both layers'
  `org:` sections are now read and enforced.
- **A config error names the file that set the offending key.** A bad value in a
  workspace `config.yaml` is reported against that file's path and that file's
  own line number, not against the global file — in `validate` and `doctor` both.
- **An adopted autoresearch mutation is written to your global overlay, not
  committed to git.** Adoption used to `git add` a project file, which died
  outright when that file was git-ignored — the loop stopped at its first
  success, half applied. It now writes `overrides.yaml` through the same
  primitives `localharness components set` uses, which is also the file the
  loop's own readers read, so an adoption is visible to the next proposal. Two
  things follow: the change is machine-wide, and undoing one is `localharness
  components set <path> <old value>` (the archive keeps the previous value) or an
  edit of `overrides.yaml` — not `git revert`.
- **`doctor`, `validate` and `agent create` take `--no-input`.** They skip an
  untrusted workspace layer, say on stderr that they skipped it, and record
  nothing. The trust answer is permanent, and a hook or CI job that happens to
  inherit a terminal could otherwise spend it on your behalf. `agent create
  --no-input` also refuses to guess a target layer — pass `--global` or
  `--project`.

### Fixed
- A malformed `overrides.yaml` reports a clean config error instead of a
  traceback, in either layer.
- A model swap made inside a workspace session writes only global files (the
  audited user overlay), so changing models in one project cannot fork the
  machine's provider config. The audit *record* of that swap lands in the
  workspace — the log follows the work.
- The trust gate resolves symlinks before deciding a workspace is inside your
  project — a symlinked `.localharness/` pointing outside the repository now gets
  the same prompt (or non-interactive skip) as any other outside-project config.
- **`recall_scope: global` no longer writes to the store it only reads.** The
  recall router sent a session's reads to the other store, and two enrichment
  writes — the staged read-counter and the activation trace — followed them
  there, so a `memory_search` in one project touched another project's database.
  The guarantee above ("no value of this knob makes a project's session write
  into your global memory") is now enforced rather than asserted: a store that is
  not this session's own is a read-only view, and the second handle is opened as
  a non-owner, with no legacy adoption, no tag seeding and no identity re-key.
  The honest residue, stated in the router's own docstring: such an open still
  creates the database file and applies schema migrations if it is missing or
  behind, and a `global` session leaves the global store's access counts and
  traces un-updated.
- **A project with a workspace layer and no machine config is no longer
  invisible.** `doctor`, `config show` and `agent list` each stopped at a missing
  global `config.yaml` and exited before reaching their own workspace-aware
  loader — so a project set up with `init --workspace` alone showed nothing.
  They now say the machine is unconfigured in one line and show the workspace
  layer anyway. `agent list --json` on an empty roster emits `[]` instead of
  prose.
- **`validate` checks every file, at its own path.** It iterated both layers but
  re-resolved each file by name, which returns the *winning* layer's file — so a
  shadowed file was never opened and its verdict was really the other file's,
  filed under the wrong name (proven in both directions: a broken global file
  reported valid, a valid one reported with a workspace file's error). Each file
  is now validated where it lives. Inside a workspace, rows print the full path
  instead of a bare basename, and an error's row is keyed to the file that owns
  it. With no workspace the output is unchanged.
- **`components set agent.temperature|max_tokens|model` now reaches the agent
  that runs.** The value was stored, `components get` confirmed it, and the
  session ignored it: resolution wrote its own answer into the merged config
  before the overlay was layered underneath, so an overlay scalar could never
  win. Precedence is now what it always claimed to be — agent yaml > division >
  org > overlay > schema default. Pre-existing since 0.12.5 and surfaced by
  `recall_scope`, whose documentation sends people through this command.
- **Deny patterns in an `overrides.yaml` are enforced, not just stored**, and
  they union across layers like every other org-level deny list.
- **An empty deny list on screen is no longer an empty deny list at runtime.**
  A config declaring `deny_patterns: []` displayed as `[]` while enforcement
  unioned the shipped defaults into every agent. `config show`, `components get`
  and `components list` now append `(+24 shipped defaults always enforced)`, with
  the count read off the model so it cannot drift from what ships.
- **The kill switch resolves from the global config layer only.** Its *directory*
  was already pinned there — one file has to stop every session on the machine —
  but its *value* came off the resolved agent config, so a workspace agent or
  division file carrying an absolute `kill_file` could silently detach a session
  from the operator's KILL, with nothing about the session looking unusual. A
  workspace value is now ignored and logged.
- **The REPL's `/model` refit reads the shared budget resolution** instead of
  hand-reading `context.model_context_overrides`, so it can no longer disagree
  with the resolver that the rest of the harness uses.
- **A hostile filesystem gets a message, not a traceback.** Paths, values and
  error strings are printed as data rather than as Rich markup, so a folder named
  `[old] proj` prints as itself; the workspace walk survives unreadable
  directories, dangling and looped symlinks, and a deleted working directory; a
  rejected value's repr is bounded, so a YAML alias bomb no longer prints
  gigabytes from the command you run when something is already wrong; and
  `config show`, `validate`, `init --workspace` and `agent create` all handle the
  filesystem errors `doctor` already handled.
- **`agent create --project` refuses an explicit config directory** instead of
  writing an agent that nothing can see. An explicit `--config-dir` /
  `LOCALHARNESS_DIR` / `LOCALHARNESS_HOME` switches workspace discovery off, so
  `--project` had no project to resolve and fell back to `./.localharness/` — a
  file the same invocation's readers skip, reported under a success checkmark.
  The refusal names the setting you actually used.
- **`init --workspace` in your home directory says which directory that is**, and
  claims the directory rather than asking about it.
- `numpy`, `anyio` and `packaging` are declared dependencies rather than
  inherited ones, and the optional JSON-repair fallback has one spelling —
  `json-repair`. One import spelled a package that does not exist on PyPI, so
  that repair step could never run.
- Memory: a corrupt global store degrades the turn with a visible warning instead
  of silently stripping the org safety context from a healthy workspace session;
  the merged shelf deduplicates by key, workspace-wins, matching the tools; a
  promotion records whose copy it is and what it replaces, so a revert cannot
  retire another project's copy; and an origin token wider than the id field
  misses rather than overflowing.
- Provenance display no longer fabricates single-layer credit for a value two
  layers produced, and `doctor` loads the config once instead of three times.
- `bench` says "no compact.md" explicitly rather than meaning two things by
  `None`, so a bench run can no longer inherit the operator's home session state.

### Known limitations (named, not hidden)
- **The trust prompt does not cover a repository you cloned and then worked
  inside.** That repository's `.localharness/agents/` loads with no prompt,
  because you are inside that project. The gate is for config reaching in from
  outside the directory you are working in.
- **Workspace confinement is a default, not a sandbox.** A command run through
  `bash_exec` can still leave that folder; the deny patterns remain the mechanism
  that stops specific actions.
- A workspace *may* override `provider:` if you write one there by hand. Nothing
  in the harness ever puts one there, and no command edits one.
- **Plugins and the org guardrails file are global-only.** They load from your
  global config directory and never from a workspace. That is deliberate for
  guardrails — a project must not be able to silence the org's safety context by
  shipping its own copy, or blank it by having none — but it does mean a project
  cannot ship its own plugin, and everything `components set` writes (autoresearch
  adoptions included) is machine-wide.
- A linked git worktree reads as *outside* its parent project, so you get the
  trust prompt about your own repository; and a folder that is not in a git
  repository counts as in-project only at the exact directory holding
  `.localharness/`. A recorded "no" is not consulted from inside the project
  itself — the in-project test runs first.

## [0.12.10] — 2026-09-02

### Fixed
- **`doctor` no longer reports a token-accounting failure that isn't happening.** Its
  token-counting check branched on the *configured* `provider_type` and ran its own per-runtime
  probe. `TokenCounter` treats that field as a **hint**, probes both exact shapes, and self-heals
  when the config has drifted from the running server — doctor did not. On a box whose config
  said `llamacpp` while the server spoke vLLM, doctor sent a llama.cpp-shaped body, got a
  rejection, and reported "token accounting falls back to tiktoken cl100k" while counts were in
  fact exact. The tool people run for reassurance was the one that was wrong. doctor now
  constructs the same counter the runtime uses and reports its **resolved** mode (new public
  `TokenCounter.mode`), so the two can no longer disagree; a stale `provider_type` is surfaced as
  an INFO naming the drift instead of a phantom failure. Message-level checks (vLLM
  `/tokenize` messages-mode, llama.cpp `/apply-template`) are kept and now gated on the resolved
  mode. Whether *approximate* counting is a fault or expected is likewise decided by asking the
  endpoint resolver, not the stored config — so Ollama/LM Studio still report INFO, and a vLLM or
  llama.cpp server that should serve `/tokenize` but doesn't still fails.
- **`doctor` no longer cascades one root cause into two reported issues.** Its tokenizer probe
  reuses `default_model`, so a stale model name failed that probe *for the same reason* and
  produced a second, phantom failure. Dependent checks are now skipped and labelled.
- **The approximate-counting warning now quantifies its error.** Measured against a real Qwen
  tokenizer, the inflated cl100k estimator is ~0% off on English and JSON, ~4% on code, and
  **>100% on CJK** — content-shaped, not uniform. "approximate" alone was not actionable.

## [0.12.9] — 2026-09-02

### Fixed
- **The live tok/s readout no longer reads ~1/3 of the real rate under speculative
  decoding.** The status line counted streamed deltas and treated each as one token — an
  assumption its own docstring stated ("chunks≈tokens on local runtimes") that holds
  without speculative decoding and fails with it, because vLLM MTP emits every accepted
  draft token in a single delta. Measured on qwen3.8-27b + `qwen3_5_mtp`: 214 tokens
  delivered in 63 deltas over 9.08s — a real 23.6 tok/s displayed as 6.9. Enabling MTP
  therefore made the model ~3.4x faster *and* the meter ~3.4x slower, which reads exactly
  like a performance regression. The rate is now scaled by a tokens-per-delta ratio learned
  from the exact usage count of each finished stream, and that ratio is persisted on the
  model's existing speed-ledger entry so a new session's first turn is honest too. When the
  ratio has never been measured the live rate is suppressed rather than assuming 1.0 — no
  number beats a wrong number — leaving a blind window of one stream per model, not one per
  session. End-of-stream verified rates were always correct and are unchanged.
- `record_tps` replaced its whole ledger entry instead of updating it, discarding any other
  field on that entry. Sibling fields now survive a tps write.

## [0.12.8] — 2026-09-02

### Added
- **`localharness update`**: upgrade an installed LocalHarness to the latest PyPI release
  without retyping a long installer invocation. Detects how the copy was installed and
  shells out to that installer (`uv tool upgrade` for a uv-managed tool environment, else
  `pip install --upgrade`) rather than mutating a running interpreter's own site-packages.
  `--check` reports whether an update exists and changes nothing. A source/editable
  checkout is detected and refused with a pointer to `git pull` — upgrading one with pip
  would shadow the working tree with a published wheel. Exits non-zero, with a plain
  message rather than a traceback, when PyPI is unreachable.
- `localharness start --model <name>`/`-m`: a session-only model override that
  is never persisted to config.yaml. Restricted to a model already being
  served — an attach-only provider (Ollama/LM Studio) can pick any live
  model, but a harness-managed single-model server (llama.cpp/vLLM) errors
  out rather than hot-switching, pointing at `localharness model <name>`
  (persist + restart) or the REPL `/model` command instead.
- `localharness start --list-models`: lists live-served and configured models
  and exits, without loading agents or starting a session.
- `localharness model --download <repo_id>` (optionally `--file <name>`):
  standalone Hugging Face download, independent of `init`'s guided vLLM
  setup. `--file` fetches exactly one sibling file — the correct way to pull
  a single GGUF quant out of a repo that ships several — instead of the
  whole-repo snapshot `--download` alone performs.
- **`doctor` warns when an AMD GPU is paired with a Vulkan-linked llama.cpp binary**
  (#144, #148 — contributed by @mjdufresne, verified on real AMD hardware). llama.cpp's
  cmake quietly prefers Vulkan when the SDK is present, and `-ngl` offloads onto the GPU
  either way, so a Vulkan build looks healthy while running the slower backend. For a
  harness-managed llama.cpp server, `doctor` now sniffs sysfs for an AMD GPU and `ldd`s
  the configured binary; Vulkan-without-HIP linkage gets an advisory warning naming the
  exact rebuild flags. Advisory only, Linux only, silent whenever it cannot tell.

### Changed
- **`localharness start` adopts the model an endpoint is actually serving, instead of
  failing on a stale configured name.** A single-model runtime (vLLM / llama.cpp) serves
  exactly one checkpoint, so a configured name that no longer matches has exactly one
  sensible meaning — but `start` previously hard-errored, so any server-side model swap
  404'd every client still pinned to the old name (acutely for a remote client on a
  different machine from the endpoint). In attach mode with no `--model`, `start` now
  reconciles the configured name against the live endpoint and adopts the sole served
  model, printing one line naming the substitution. This makes `start` consistent with
  `init`, which has always discovered `available_models` from the endpoint.
  Guardrails: an explicit `--model` still fails loud (naming a model is a deliberate act);
  two or more served models is a real choice and is never guessed at; an unreachable
  endpoint does not adopt, so it still surfaces as "unreachable" rather than being masked.
  The reconciliation runs BEFORE the capability probe, so a stale name no longer burns
  three probe retries and emits a spurious "falling back to xml" warning — and the session
  cannot start in the wrong tool-call mode.
  Harness-managed servers are unaffected: they launch the model the config names, so
  config and reality cannot drift.

### Fixed
- **`context.compaction_threshold_pct` is now actually wired into compaction** (#147 —
  contributed by @mjdufresne). The config field was previously parsed but never
  consulted: `SummaryCompactionStage` and `TokenBudget.needs_summary_compact` both
  hardcoded the 0.80 trigger directly. `start` now threads the configured value through
  `ContextManager`/`CompactionPipeline`; every direct construction (including all
  existing callers) keeps the historical 0.80 default, so behavior is unchanged unless a
  caller opts in. The now-dead `needs_summary_compact` property is removed.
  `FullAutoCompactStage`'s emergency full-compact stage — which forces a fire once
  utilization hits 95% — derives its own forced-fire budget FROM the configured trigger
  (instead of a fixed constant), so a raised trigger can never silently no-op that
  emergency stage and reopen the mechanical-truncation-before-full-compact ordering hole
  v0.12.7 closed. Shipped defaults are unchanged in this release; retuning them is
  tracked separately in #149.
- **`ReadTool` no longer dumps raw binary content into context.** A binary file (e.g. a
  SQLite `.db`) previously decoded as replacement-character soup that bypassed the
  line-count limit entirely — observed live as a single read injecting ~287K garbage
  characters. `read` now sniffs for binary content (the same heuristic `grep` already
  used, via the shared `BINARY_SNIFF_BYTES` constant) and returns a short error instead.

### Security
- **Memory-recall output now enters the ContentStore with untrusted origin** (#140).
  The store's origin tag is the structural injection floor: only clean-origin
  handles may be bound into a cruncher exec namespace. Web content has carried
  the untrusted tag since the model landed; memory recall didn't — a bulky
  `memory_search`/`memory_get` result evicted into the store arrived with the
  default trusted origin, even though memory can hold content that originally
  came from untrusted channels (remembered web material) and facts carry no
  per-item provenance. Recall results still evict to restorable stubs like any
  other bulky body, but the stored body is now untrusted by default: verbs read
  it as data, the exec floor refuses to bind it, and the tag stays sticky across
  restore/re-evict (the same body hash never relaunders). Closes the "known
  gaps" note shipped with 0.12.7.

## [0.12.7] — 2026-08-31

### Fixed
- **The context window's reply reserve was subtracted twice, and it inverted the
  compaction ordering.** `init` wrote `served_window − 4,096` into new configs
  while the harness subtracted another 4,096 at the emergency floor, so an
  init-written config ran on two reserves' worth less than the window it named.
  Worse, `TokenBudget` measured its 0.80/0.95 compaction triggers against the
  RAW window: on a 32,768-token window the floor's threshold (28,672) sat BELOW
  the 0.95 full-compact trigger (31,130), so the last-resort mechanical cut
  fired before the stage designed to prevent it was ever eligible — for every
  window under ~82K, which is every llama.cpp/Ollama/LM Studio default.

  `max_context_tokens` now means the FULL served window, and the harness
  reserves response room internally in one shared place
  (`agent.context.response_reserve`): the flat 4,096 for normal windows, a
  proportional reserve for windows too small to give that up. `init` and the
  `/model` hot-swap refit write the detected window verbatim, `start`'s window
  guard bounds the config by the served window rather than served-minus-reserve,
  and the floor and the triggers now measure the same effective limit — so the
  0.95 stage is strictly earlier than the floor at every window size (#145).

- **Small-window sessions could 400 on strict servers**, because the tokens a
  request asks to generate were never clamped to the window. History is allowed
  to fill `window − reserve`, so on an 8,192-token server a request could ask for
  7,168 tokens of prompt plus the flat 4,096-token output default — 11,264
  against an 8,192 window, which vLLM rejects outright (it validates prompt +
  max_tokens against max_model_len) and recent Ollama hard-errors on. The output
  cap now fits the same shared reserve, so input + output fit the window by
  construction: 1,024 output tokens on an 8,192 window, 512 on 4,096, and no
  change at all on a normal window, where the reserve already is the 4,096
  default. Applied when the session's client is built, re-derived on a `/model`
  swap (down AND back up), and on bench matrix entries that pin a small
  `num_ctx` (#145).
- The emergency context floor logged the same ERROR line however many times it
  fired. A **second fire within one turn** — the per-turn compaction budget is
  spent and history is being cut mechanically, turn after turn — now logs a
  distinct escalated line with the fire count, the window size, the overshoot,
  and what to change (#145).

### Changed
- **Context percentages read slightly higher.** `usage_fraction` (the REPL's
  `ctx` reading, `Heartbeat.context_utilization_pct`, and
  `CompactionTriggered`'s pre/post fractions) is now denominated against the
  usable budget — the window minus the reply reserve — not the raw window. Same
  history, a few points higher: 80,000 tokens of a 100,000-token window reads
  83%, not 80%. Compaction therefore triggers marginally earlier in absolute
  tokens.
- **A tight-but-valid served window no longer aborts startup.** `start`'s guard
  bound is the served window, so a 4,096-token Ollama — which previously failed
  the guard outright ("too small to run the harness", its bound computed to 0)
  — now starts and runs on 3,584 usable tokens. It is tight, and the escalated
  floor signal above is what says so. What is still refused, loudly, is a window
  too small to hold any reply reserve at all: at or below 1,024 tokens nothing is
  left for the model's answer once history fits, so every request would overrun
  the window. The practical minimum is 1,025 tokens, which subsumes the 1,000
  configurable minimum. `init` will not write such a window either, and says why.

### Migration
- **Nothing breaks, and nothing is dangerous.** A config written by an older
  `init` holds `served_window − 4,096` (e.g. `126976` for a 128K server). That
  value is still valid and still safe — it is simply conservative now, because
  the reserve it already subtracts is taken again internally. To reclaim the
  ~4,096 tokens, set `context.max_context_tokens` to the window your server
  actually serves (`126976` → `131072`). Re-running `localharness init` writes
  the full window for you.

## [0.12.6] — 2026-08-19

Two community-surfaced fixes, shipped same-day.

### Fixed
- llama.cpp **router mode** (one server hosting several models) rejected exact
  token counting: `/tokenize` and `/apply-template` requests now name the
  session's model on every hop — single-model servers ignore the field
  (live-verified, including with mismatched names). `doctor`'s tokenizer probes
  send it too, and a tokenizer endpoint that answers with an error is now
  reported as "rejected the request (with the server's own message)" instead of
  "unreachable" (#141 — reported by @bgtmanuel with a complete repro).
- **Ollama reasoning deltas were invisible**: the client only read
  `reasoning_content` (the vLLM/llama.cpp spelling), not Ollama's `reasoning`.
  On reasoning models the decode-speed window opened only when the answer began
  — a 21-token generation with 1.5 s of thinking recorded 40 tok/s where the
  honest figure is 10 — and reasoning text never reached
  `message.reasoning_content`. Both spellings are read in both paths now; an
  empty-text thinking delta counts as the start of generation; and the
  streaming path exposes reasoning text on the assembled message at all — it
  previously did for no provider (#142 — surfaced by an external fork's commit
  trail, credit Ruivalim).

## [0.12.5] — 2026-08-16

A day of scripted live-use sessions across the four reference serving
configurations surfaced seven shipped bugs — one live since the earliest
releases — all fixed here, each adversarially reviewed, and each re-verified
live against a real server after the fix.

### Fixed
- The tool-result audit trail (bus events, history records, the terminal's
  line-count badges) silently capped every result at 200 characters and
  stamped it `truncated: false`. The model always saw the full result, but
  every audit surface lied — it misled this project's own tool-use audit
  within hours of being exercised. Events now carry the full output with
  honest `truncated`/`original_length`; grep's limit-capped results set the
  real flag (it was buried in metadata); error payloads are capped at the
  dispatch choke point like outputs (#133).
- Large-read eviction could trap a turn in a read → evict → restore → re-read
  loop at small context budgets — measured live as a 24-minute never-returning
  turn at a 64k window. Restored bodies are now pinned for the rest of the
  turn; the same six-file ask completes unaided in ~6 minutes with zero
  re-reads (#134).
- Bare `/model` left the input box pre-filled with the active model name, so
  the next command was appended and misparsed — `/quit` silently became a
  no-op. The prefill is now a loan: typing, pasting, or backspacing replaces
  it whole; the one-Enter pick and Escape behavior are unchanged (#135).
- The speed ledger admitted physically impossible tok/s samples on vLLM
  (client-side chunk-arrival timing over coalesced stream bursts — 60 tokens
  in 12 ms reads as ~5,000 t/s, under the 10,000 cap). Client-measured samples
  now require ≥16 tokens over ≥0.25 s; llama.cpp's engine-reported rates are
  unaffected (#136, follow-up to #130).
- `doctor` reported the global context budget even when a per-model pin
  (#132) governed the session, and on multi-model endpoints could judge one
  model's pin against another model's served window. doctor and start now
  resolve the same effective budget, name the pin, and match the window to
  the same model; start confirms an active pin at startup (#137).
- A dead endpoint made start repeat its identical 3-attempt probe cycle three
  times (~14 s of noise); one cycle now, ~4 s to the same honest error (#138).
- Trace packs emitted empty tool messages — the pack reader looked for a
  field name the event bus never writes. Live since trace packs shipped in
  v0.9.25 (#139).

### Changed
- Spec 08 (context management) reconciled to the implementation: a currency
  banner, three false specifics corrected (a fictional exception class, wrong
  preserve counts, a wrong cap name/unit/value), and the previously
  undocumented eviction layer — ContentStore, the 50% usage gate,
  stub/restore, the new restore pin — written in. Spec 03's twin falsehood
  corrected; spec 06 documents per-model pins and the real default budget.
- Reference-architecture docs fold in the live-pass measurements with
  provenance labels: controlled figures stay the headlines, live-session
  spread is labeled as such, and the one config the pass did not cover says
  so explicitly.

### Known gaps (documented, deliberately unfixed here)
- Memory-recall output is not marked untrusted in the ContentStore taint
  model — the spec previously claimed it was. The docs now tell the truth,
  and #140 tracks the hardening.

## [0.12.4] — 2026-08-16

Completes the fork-surfaced bug sweep (credit
[Ruivalim](https://github.com/Ruivalim/localharness) — commit trail read as
bug signal; their feature work remains theirs to PR) and refreshes the
reference-architecture docs to match measured reality.

### Added
- Per-model context pins: `context.model_context_overrides` maps a model name
  to its own token budget, honored by the start guard and the `/model` swap
  refit; the global scalar remains the fallback (#132).
- Reference architectures rewritten around four tested DGX Spark configs
  (Qwen3.8-27B + MTP on llama.cpp — the current default — Qwen3.6-35B-A3B on
  vLLM/NVFP4, DeepSeek V4 Flash + drafter, Qwen3.6-27B), with measured
  numbers labeled measured and unmeasured depths said out loud.

### Fixed
- Window-guard errors name the model whose window they reject (#128).
- The REPL `/model` swap says when it saves the new default instead of
  silently writing overrides.yaml — and stays honest when the write fails (#129).
- Implausible tok/s samples (degenerate timing windows reporting 40,000 t/s)
  are rejected before they reach the speed ledger (#130).
- The test suite no longer inherits ambient `NO_COLOR`/`TERM` — green under
  hostile color environments (#131).

Verified-invalid from the same sweep, no change shipped: Ollama reasoning-token
counting (no per-provider tally exists to have missed) and a claimed doc
overstatement of failing tests (no such claim exists; the suite has zero).

## [0.12.3] — 2026-08-16

First-run fix, credit to an external fork's commit trail
([Ruivalim](https://github.com/Ruivalim/localharness)) for surfacing it.

### Fixed
- The factory-default context budget (131,072) could never pass the start
  guard on the reference setup it was derived from — default == served means
  default > served − reserve, always, so a stock config aborted at startup
  (#127). An untouched default now auto-fits to the served window with a
  printed note (session-only, never persisted); explicitly configured values
  keep the honest abort.

## [0.12.2] — 2026-08-14

Board-clearing follow-up to 0.12.1: the issues that release left open are
fixed, and the tool-mode probe stops guessing.

### Added
- Deciding probe: when the capability probe exhausts its attempts without the
  server ever demonstrating a native tool call, the client spends one more
  request with the taught XML syntax folded in — the model emits
  `<tool_call>` → xml is proven workable; it does not → native. A transport
  error keeps xml (fail-safe, logged). Both static defaults failed silently
  in opposite directions; evidence replaces the guess.

### Fixed
- `init --endpoint` auto-selects the model when the server serves exactly
  one, and lists the served ids when it cannot pick for you (#118).
- `validate` and `components` give doctor's "Run 'localharness init'"
  guidance when the config is missing (#119).
- Budget and stuck-recovery summaries no longer splice a prior turn's answer
  into the current turn (the residual paths documented on #91).
- The emergency context floor no longer crashes on an empty message list
  with an oversized tools block (#124; reachable since v0.9.1).
- The first-run input-box hint is consumed on first submit instead of
  persisting all session (#125).
- Managed LM Studio liveness is probed at the endpoint instead of read from
  a pidfile it never writes (#126).
- The summarizer subagent's numbered rules reach the model with real
  newlines, and swap-announcement speed notes are colorized by band as
  intended.

## [0.12.1] — 2026-08-13

Fresh installs had been broken since 2026-07-28: the unpinned `mcp` dependency
resolved to mcp 2.0, whose renamed import crashed `localharness start` with a
raw traceback before any UI appeared. This release pins `mcp<2` and ships the
rest of an adversarially-verified audit of the interactive path — every fix
below carries a regression test that failed before it.

### Added
- Measured decode speed: verified tok/s per (provider, model) — the engine's
  own reported rate when present, exact completion-tokens-over-wall-clock
  otherwise, never an estimate — persisted per config dir and surfaced in
  `/model` (median + green/yellow/red band) and the input-box status line.
- Compactions are visible: `CompactionTriggered` is wired to the event bus and
  the terminal prints one line ("context compacted: 74% → 29% of the window")
  when the harness summarizes history. Interactive compactions used to be
  fully silent — a real one fired with zero telemetry the day this was found.

### Fixed
- Fresh installs: `mcp` pinned `>=1.27.1,<2` (#117).
- Tool-call honesty: exhausted parse retries fail the turn instead of posing
  as a successful answer (#108); native mode reads the taught XML its own
  nudge asks for (#109); native calls dropped in sanitization publish
  ParseFailed (#111); non-dict parameters (#103) and non-object arguments
  (#110) are parse failures, not turn-killing exceptions; the Hermes-JSON
  "parameters" alias keeps its arguments (#104); a plain ```json answer no
  longer trips the tool-call detector (#105).
- History integrity: a bare sentinel reply no longer deletes the user's own
  message (#106); no duplicate system message on user-turn-less history (#107).
- CLI: `start` refuses to overwrite an unparseable agent yaml (#112); the
  context-window guard only enforces server-reported windows and prints a
  satisfiable remedy at the right config location (#113); `init --endpoint`
  fails honestly on unreachable endpoints (#114) and detects the runtime
  instead of writing provider_type "unknown" (#115); probe failures name the
  endpoint when TCP connect fails (#116).
- Server lifecycle: stop re-polls after SIGKILL and refuses to report a stop
  it cannot confirm (#121) — closing the verified-stop gap disclosed in the
  0.11.0 notes.
- Terminal: the `/model` picker no longer clobbers typed text (#122) or
  strands its injected prefix (#123); a stale Ctrl+C queued during a long
  command can no longer replay and exit the session (#120).

Known and deliberately not in this release: `init --endpoint` still requires
`--model` even when the server advertises exactly one (#118), and no-config
guidance is inconsistent across commands (#119).

## [0.12.0] — 2026-08-06

A tool call the serving runtime did not parse is no longer silent. It used to
reach the user as an ordinary assistant message, so a model that had called its
tools correctly all session looked like it was narrating work it never did.

### Added
- **Unparsed tool calls now reach the user.** The agent loop has always
  published `ParseFailed` when a reply looks like a tool call but nothing
  parsed — no channel subscribed to it, so the signal went only to the bench
  metrics sink. The terminal and Discord channels now surface it with the
  retry count and the runtime flag to check. The loop's existing behavior is
  unchanged: it still nudges the model with the taught format and retries up
  to three times, and a run is never killed over one unparsed turn.
- **Detection of runtime-native tool syntax arriving as chat text.**
  `has_tool_call_attempt` recognizes DeepSeek's DSML (V4-Flash) and the V3
  `tool_calls_begin` envelope. **This is detection, not parsing** — the
  harness deliberately does not add per-model tool-call parsers. Converting a
  model's native syntax into structured `tool_calls` is the serving runtime's
  job (llama.cpp `--jinja` reads the GGUF's embedded template; vLLM needs
  `--tool-call-parser`), and it already works when that flag is set. What this
  changes is that the failure is now named instead of rendered as prose.

### Fixed
- **The capability probe no longer condemns a session on one hiccup**
  (`provider/client.py`). Tool-call mode for an entire session was decided by
  a single generation, and any failure — a busy slot, a slow first token, a
  connection blip — silently downgraded every later turn to XML mode. For a
  model whose native syntax is not `<tool_call>`, that meant every tool call
  in the session was rendered as chat and nothing ran. An inconclusive probe
  is now retried; a definitive answer (native confirmed, taught XML seen, or
  the server rejecting `tools` outright) still resolves on the first attempt,
  so the healthy path costs exactly one request. Exhausting the retries still
  ends in XML mode with the error recorded — the retry widens the window for a
  transient blip, it never assumes a capability the server did not show.
- **`doctor` no longer tells healthy multi-slot llama.cpp servers to relaunch**
  (#101). The slot-split advisory fired on `total_slots > 1` alone, but modern
  llama.cpp shares one KV cache across slots (`kv_unified`) and does not divide
  `--ctx-size`. The check now compares the per-request window reported by
  `/props` against the configured budget and speaks up only when a request
  genuinely cannot hold it.
- **An explicit `provider_type` no longer hard-fails `start` when it disagrees
  with the running server** (#102, residual of #8). The stored value narrowed
  the `/tokenize` probe to one contract and raised when it went unanswered,
  which made an explicit setting strictly worse than an absent one — absent
  tried both shapes and self-healed. `provider_type` now orders the probe
  instead of narrowing it, so a config that has drifted (vLLM swapped for
  llama.cpp behind the same port) recovers with a logged warning. Correct
  config still costs one round trip, and the hard error when neither shape
  answers is preserved.

## [0.11.0] — 2026-07-29

Full provider lifecycle: the harness can now start, stop, and swap the model
server itself on all four supported runtimes — and token counting is exact
everywhere, verified against each server's own numbers.

### Added
- **Harness-managed server lifecycle for all four runtimes.** A pluggable
  lifecycle-strategy layer (spec 13, provider support):
  vLLM (docker — stop polls until the container is gone and fails loud —
  or binary), llama.cpp (the harness spawns `llama-server` itself), Ollama
  (the harness spawns and owns `ollama serve`; stop kills the whole daemon,
  SIGTERM→SIGKILL, so no runner child keeps the GPU), LM Studio (the harness
  drives headless `lms`; stop is `lms daemon down` and is re-verified — a
  bare `server stop` leaves the model resident).
- **Cross-framework heavy swap with a GPU lock.** `/model` can stop the GPU
  incumbent (e.g. the vLLM docker) and launch a cold llama.cpp peer from
  config, then swap back — stopping the incumbent is the accelerator-free
  step, with restore-on-failure; see Known limitations for which stop paths
  re-verify death. Live-proven on a DGX Spark in an attended run
  (35B vLLM ⇄ llama.cpp).
- **Exact token counting on every runtime.** Ollama and LM Studio serve no
  tokenize endpoint, so the harness loads the served model's *own* GGUF vocab
  and chat template in-process (optional `exact-tokenizer` extra) and counts
  to the token — verified equal to each server's own count. vLLM and llama.cpp
  are now *message-level* exact too: the server renders its own chat template
  (vLLM `/tokenize` messages-mode; llama.cpp `/apply-template`), tools block
  included, verified equal to the real call's `usage.prompt_tokens` — with
  opt-in live certification tests (`live_vllm` / `live_llamacpp`).
- **Provider support matrix + setup pages.** Honest per-runtime status in the
  README; `docs/runtimes/{llamacpp,ollama,lmstudio}.md` walk through real
  configs; `doctor` reports each runtime's counting capability and why.

### Changed
- Token counting has two named contracts: `count_messages` (exact whole
  request) and `estimate_messages` (fragment-safe budget arithmetic — the
  estimator all budget thresholds were tuned on).
- Docker autostart liveness checks the container by name, not by client pid.

### Fixed
- A turn-killing crash where budget code fed message fragments to the exact
  template renderer (templates reject non-conversations) — caught by live
  first-run dogfooding before release.
- Ollama/LM Studio activate failures now map into the model-swap handlers'
  error contract instead of crashing the session and orphaning the daemon.
- `/model list` lists models instead of answering "Unknown model 'list'".
- No-usage token estimates count the same wire-format tools the call carried
  (and stop counting them once a server has rejected the tools param);
  malformed tokenize replies degrade gracefully instead of crashing startup.

### Known limitations (named, not hidden)
- `~` is not expanded in configured `binary:`/`model:` paths — use absolute
  paths (documented in each runtime page).
- Launchable peers must be GPU peers; CPU peers attach to an already-running
  server instead.
- The GGUF-based counting path (Ollama/LM Studio) does not count the rendered
  tools block; vLLM/llama.cpp do. Its server-parity was verified live once,
  manually — the automated live parity certification currently covers
  vLLM/llama.cpp only.
- SIGKILL-based stops (binary vLLM, spawned llama.cpp, the Ollama daemon) do
  not re-poll for process death after the kill signal; docker-mode vLLM and
  LM Studio stops do poll and fail loud if the process survives.

## [0.10.0] — 2026-07-27

Cross-framework provider support: switch between models served on different
backends, and llama.cpp validated as a second provider.

### Added
- **Cross-endpoint model switching.** `/model` switches the live client between
  models served on *different* endpoints/frameworks, not just different models on
  one server. Configure peers under `extra_endpoints`; the switch re-points the
  client (base_url + provider type), re-probes capabilities, and rebinds the token
  counter. Same-server model switch is unchanged.
- **Grouped model tree in `/model`** — the picker groups models by endpoint/
  framework (`▸ framework · host:port`), discovered by probing configured peers
  concurrently (unreachable peers are noted, not fatal).
- **llama.cpp validated as a second provider** (alongside vLLM): auto-detected by
  response shape, exact token counting via `/tokenize`, served-window discovery via
  `/props`, and a live agentic tool-call round trip (multi-step web research driven
  through the harness). Opt-in live markers `live_llamacpp` / `live_ollama` /
  `live_lmstudio` + a `test_provider_round_trip` certification test.

### Changed
- Capability + token-counter probes are provider-aware (vLLM / llama.cpp / Ollama /
  LM Studio), selected by detected type: exact counts where the runtime serves a
  tokenizer, honest-labeled approximation where it does not.
- The context budget is validated against the endpoint's *served* window and fails
  loud if the configured context exceeds it, instead of silently truncating.

### Fixed
- Context budget could exceed a small served window (e.g. Ollama's default) →
  silent prompt truncation; now clamped below the served window.
- Native-mode 400s on unsupported params now retry scoped to known params.
- The provider certification test false-failed thinking models (a small token cap
  was consumed by reasoning, leaving `content` empty); it now accepts reasoning
  output as proof of generation.

### Notes
- Ollama and LM Studio go through the same OpenAI-compatible client path, but their
  full on-GPU certification — and the harness *launching* non-vLLM servers itself
  (lifecycle) — land in 0.11. This release is the switch + attach + llama.cpp
  validation.

## [0.9.26] — 2026-07-20

Swap-reliability fix from the first user-driven swap in live use.

### Fixed
- **Managed-server swap raced the old container's removal** (#100): `docker stop`'s
  20s grace could be outlasted by vLLM's connection drain; the daemon then SIGKILLed
  the container and, with `--rm` removal still in flight, the immediate relaunch hit
  "container name already in use" and died (surfaced fast by the #99 fail-fast;
  `localharness start` recovered by relaunching once the name freed). Docker-mode
  stop is now a **verified stop**: 60s drain grace, then poll the daemon until the
  name is actually free, `docker rm -f` as fallback, and an explicit error if the
  name never frees — a relaunch can no longer race removal. The swap runs the stop
  off the event loop so the session stays responsive through the drain. Verified
  live with a full 35B → 27B → 35B round trip: zero conflicts.

## [0.9.25] — 2026-07-20

The trace pack: bench runs become a versioned, graded dataset artifact.

### Added
- **`localharness bench pack`**: turns a bench results tree into
  `{manifest.json, trajectories.jsonl}` — one chat-format record per run, labeled
  with the pass/fail gate verdict. Graded trajectories: a regression-eval baseline
  for candidate models today, fine-tune material only if that ever clears the bar.
  Safety by construction: only ScenarioCompleted-verdicted files pack (live session
  files are skipped and counted — they contain real user life and never belong in a
  dataset), and any home-path/key/secret pattern in packed content fails the build
  outright before anything is written. Prompts reconstruct from
  `TurnStarted.task_summary` (bench runs publish no UserMessage event). The manifest
  stamps the harness version and source tree, so packs are regenerated per release
  and supersede cleanly as functionality evolves.

## [0.9.24] — 2026-07-20

The picker becomes a true picker: /model, scroll, one Enter.

### Added
- **One-Enter model picker**: bare `/model` now pops the completion menu by itself
  with the first model highlighted — scroll (or type to filter) and a single Enter
  switches. Picking a model is an action, not text editing; slash-command
  completions keep their accept-then-Enter contract. Typing `/model <name|number>`
  still works.
- **Per-model info in the menu and listing**: registry entries carry `quant` and
  `tps` (measured tokens/sec on this hardware — set only from real measurements,
  never estimates), rendered as the menu's right column ("serving now · nvfp4
  (modelopt) · ~30 t/s") and in the /model listing.
- **Menu de-noised**: the picker offers only live + registry models. HF-cache
  repos (many not vLLM-servable) remain in the printed listing but no longer
  clutter the scroll path.

## [0.9.23] — 2026-07-20

The full in-REPL model swap: pick a local checkpoint in the /model menu and the
harness restarts its managed server with it, live loading line included.

### Added
- **Local-model registry for the managed server** (`server.local_models`): named
  local checkpoints with per-model `extra_args` (e.g. a MoE-only backend flag that
  must never reach a dense sibling; quantization flags that differ per checkpoint).
  The /model listing and the picker menu offer registry names alongside live and
  HF-cache models; picking one drives the existing stop → relaunch → readiness
  swap. In docker mode the checkpoint directory is bind-mounted read-only and
  served under `--served-model-name <name>`, so the picker name is the model id.
- **Live loading line during a swap**: the readiness poll now reports elapsed time
  into the input box's status row ("loading qwen3.6-27b · 42s"), cleared on
  success and failure alike — a minutes-long model load no longer looks frozen.
  Honest expectation: a 27B/35B-class NVFP4 load on DGX-Spark-class hardware takes
  5–7 minutes, not seconds.

### Fixed
- **Zombie docker-run client defeated the managed server's crash fail-fast** (#99):
  a startup crash left the `docker run --rm` client as an unreaped zombie;
  `os.kill(pid, 0)` succeeds on zombies, so the readiness poll spun toward its full
  30-minute timeout instead of surfacing the crash log. Zombies now count as dead:
  pidfile cleared, opportunistic reap, fail-fast with the serve-log tail (which
  names the actual error). Found live when a quantization flag mismatched a
  checkpoint — the crash surfaced only after manual interruption.

## [0.9.22] — 2026-07-19

The /model picker — the last of the three REPL items queued from live dogfood.

### Added
- **/model picker**: typing `/model ` opens the completion menu with the models your
  server actually serves — scroll/Tab to pick, Enter to accept, Enter to switch. The
  menu is fed by a session cache (warmed by a non-blocking prefetch at startup,
  refreshed on every `/model` run) and never fetches from inside the menu: an
  unreachable or malformed server simply means no menu, and typing a name or number
  still works exactly as before. Ids filter case-insensitively but complete
  case-true, since model ids are case-sensitive. Works in both the persistent input
  box and the classic prompt.

## [0.9.21] — 2026-07-19

Bugfix release from live dogfood: a nudge echo could replace the visible answer.

### Fixed
- **Sentinel instruction-echo no longer replaces the user-visible answer** (#98): on
  a turn answered with zero tool calls, the act-guard asks for the bare `CONFIRMED`
  sentinel; a literal subject model echoes the instruction's own delivery tail back
  ("CONFIRMED — my previous reply will be delivered to the user unchanged."), and
  the bare-only matcher shipped that meta-line as the turn summary — which the
  terminal renders as the entire answer, so the real reply displayed nowhere
  (observed live, 2/2 turns). The matcher now also accepts exactly the echoed
  delivery tail (pronoun/dash-flexible, nothing looser — real content starting with
  "Confirmed" still never matches), the history splice drops echoed pairs the same
  as bare ones, and the act-guard / self-check nudges ask for "only the single
  word: CONFIRMED" with a clean sentence boundary so the wording stops inviting
  the echo. Live since v0.7.0 for any tool-less prompt, subject-model-dependent.

## [0.9.20] — 2026-07-18

Two REPL UX features from live dogfood feedback, plus a version-truth fix.

### Added
- **Slash-command menu**: typing `/` pops a scrollable completion menu of all slash
  commands with descriptions, directly above the input line — arrow keys navigate,
  Enter/Tab accepts, Esc dismisses, typing filters. Enter still submits a fully-typed
  command even while the menu is open (accept-only when an item is actively
  highlighted). Works in both the classic prompt and the persistent input box; the
  menu is part of the prompt_toolkit layout (no second renderer). The command list
  and /help now derive from one table, so they cannot drift.
- **/memory renders as a tree**: the bare overview is now a proper tree — buckets →
  child tags (with counts) → the most recent memories as leaves, discovery
  candidates as their own dim branch, empty shelves shown dim rather than hidden.
  `/memory show <id>` draws the supersede chain as a mini-tree (ancestors above,
  current highlighted, descendants below). Listings and search keep their paged list
  form. The interactive Obsidian-style graph remains the deliberately-later item.

### Fixed
- **The banner and `--version` now report the source version** (#97): both
  previously read installed distribution metadata, which goes stale on editable
  installs — observed live as a v0.9.16 banner on v0.9.19 code. They now prefer
  `localharness.__version__`, with metadata as fallback only.

## [0.9.19] — 2026-07-18

### Added
- **`/memory` REPL command** — the user-facing window into the agent's memory store,
  navigated by the tag hierarchy:
  - `/memory` — overview: buckets and child tags with counts (discovery candidates
    shown separately), plus the most recent memories.
  - `/memory <bucket>[/<child>]` — browse what's filed under a tag path (bare child
    names accepted when unambiguous), newest first, paged.
  - `/memory show <id>` — full detail: value, tags, confidence, source, provenance,
    the supersede chain in both directions, and an **ambient-eligibility line** that
    teaches why a memory does or doesn't ride into prompts (confidence vs the 0.70
    injection floor, now a named constant).
  - `/memory forget <id>` — preview, then `/memory forget <id> confirm` retires the
    memory: never a hard delete — it supersedes with a `user_forget` provenance
    marker, leaves every active hot path, and stays fully auditable in history.
    The two-step confirm is deliberate: stateless, and identical across classic,
    non-TTY, and input-box modes.
  - `/memory search <words>` — the deterministic search path, rendered with ids so
    show/forget can follow.
  - No model calls anywhere in the command; safe to run mid-session against a live
    store. In box mode it queues like any slash command typed mid-turn.

Known v1 limits (disclosed): tag-path matching is exact-case; a discovered child tag
literally named `show`/`forget`/`search` would be shadowed by the subcommands; a
`localharness memory` CLI twin was deliberately skipped (the dispatch is factored as
a pure function so a future twin is a thin wrapper).

## [0.9.18] — 2026-07-18

Chapter-reliability batch from the 3-run designed-month replication: the eval's one
persistently missing chapter (3/3 runs) turned out to be a small topic getting absorbed
into a dominant neighbor over a single shared child tag — a thin-bridge weld at the
chapter fold/supersede decision.

### Added
- **Absorption guard** (`agent.memory.consolidation.absorption_guard_enabled`, default
  on): a chapter fold/supersede where the absorbed side is much smaller than the host
  (size-ratio knob) is refused when the two sides share fewer than 2 distinct child
  tags — the signature of a cross-topic bridge rather than genuine same-topic
  containment. Refusals are logged and evented; both chapters stay independent. Design
  note, honestly: the originally sketched "genuine subset containment always folds"
  exemption was dropped after the forensic data showed the observed weld WAS full
  subset containment — the shared-tag count is the discriminator that actually
  separates the two cases. Known scope limit: this fixes the formed-then-absorbed
  shape (2 of the 3 observed failures); a topic swallowed at initial cluster formation
  happens upstream of this guard and is expected to persist until measured further.

### Fixed
- **Contradictory mined facts no longer coexist as both-active** (#95): a newly mined
  atom that shares its bucket/child tag and ≥2 salient tokens with an active atom
  while carrying a differing config-value token (multi-digit number or dotted version)
  now supersedes the older atom — newest wins, chain preserved, evented. Distinct
  facts sharing only a generic token, and same-value corroboration, are unaffected
  (tested negatives). Known heuristic bound: multi-digit identifiers (e.g. two model
  sizes) could in principle false-fire within the same-subject gates; supersede is
  append-only and recoverable by design.
- **Empty-shelf turns now record an injection trace** (#96): the trace write was gated
  on list truthiness, silently skipping turns where nothing was injected; a zero-fired
  row is now recorded so per-turn coverage accounting holds (consumers verified
  zero-signal-safe).

## [0.9.17] — 2026-07-18

Four defects from live-session forensics (#91–#94) — headlined by a genuinely
interesting one: a turn whose model output was only the internal confirmation
sentinel got a **previous turn's reply** served as its answer, byte-identical,
because the summary fallback walked conversation history with no turn boundary.

### Fixed
- **Turn summaries can no longer splice in a prior turn's reply** (#91): the
  confirmation-sentinel fallback now searches only the current turn's messages;
  a turn with no real in-turn answer gets one bounded "provide the full answer
  now" re-prompt, and if that still yields nothing, an honest "No answer was
  produced this turn." — never someone else's answer. Contributing cause also
  fixed: the act-guard's internal nudge + CONFIRMED exchange is no longer
  persisted verbatim into conversation history, so small local models stop
  seeing an imitable precedent that a bare "CONFIRMED" is sometimes the right
  reply (observed live: the model pattern-completed exactly that, two turns
  after a legitimate act-guard firing).
- **Mid-turn tier-2 input classification actually gets model access** (#92):
  the classify call serialized behind the single-flight inference gate held for
  a stream's full duration, so its 5s clock could expire before the call even
  started. The generation timeout now starts after the inference permit is
  acquired (bounded permit wait), the call runs with thinking disabled (it's an
  internal routing decision), and its failure path logs the swallowed exception
  instead of vanishing. A message optimistically queued while classification is
  pending is upgraded to a live nudge if the verdict arrives before dispatch.
  `InputRouted` for tier-2 messages now fires at verdict resolution.
- **Exiting the REPL right after an answer no longer skips turn bookkeeping**
  (#93): box-mode exit cancelled the in-flight turn task between rendering the
  answer and publishing its completion; exit now drains finalization under a
  bounded 2s grace (the turn-end micro-pass may still be cut short on exit —
  disclosed, acceptable).
- **Discovery candidates can no longer sit in permanent limbo** (#94): evidence
  re-accrual fired on every pass for unchanged clusters, keeping candidates
  perpetually "fresh" for the 21-day staleness prune while adding nothing
  toward promotion. Accrual now counts only real growth (a new member or a new
  distinct sitting). Behavior change: single-sitting candidates age out at 21
  days unless their topic genuinely recurs — by design; promotion floors and
  scoring untouched.
- **Role prompts stop teaching parrotable examples** (landed on main from live
  forensics): concrete example tickers in researcher role prompts are replaced
  with placeholders — small models parroted them verbatim into real answers.
  Also: the agent tool passes through the runner's actionable error instead of
  a self-contradictory not-found message, and the bench runner advertises only
  dispatchable built-ins.

## [0.9.16] — 2026-07-17

### Added
- **Ambient-injection activation traces** (an owner-ruled reversal of the original
  trace design's exclusion): the every-turn injected memory shelf is now recorded as
  a co-firing event — one best-effort, per-turn-deduped row at the single injection
  choke point, `source='injection'` so it stays distinguishable from model-initiated
  retrieval (search/get trace rows unchanged). Discovery's trace co-fire factor
  discounts injection-source strength via
  `agent.memory.consolidation.trace_injection_weight` (default 0.3) — the raw log
  keeps full fidelity; the discount lives in consumers. Kill-switch
  `agent.memory.trace_ambient_injection` (default on; off = exactly the previous
  behavior). Migration v7→v8 adds a partial unique index for the per-turn dedupe.
  Why: production stores held zero trace rows ever — stock local models answer from
  the injected index and never call the retrieval tools, so the co-activation
  substrate the pattern-completion design rests on was never accruing; ambient
  injection is the only co-firing signal such models reliably emit.
- **Subagent result interface hardening** (landed on main from live agentic-search
  forensics): subagent results open with an explicit completion header ("SUBAGENT
  RUN COMPLETE… No further results will arrive"), the web-researcher gains an
  ANSWER-first output contract ("ANSWER: …" / "ANSWER: NOT FOUND — why"), a child
  final that only announces further work is labeled "NO RESULT" instead of passing
  as findings, and the baton gate gains a `max_nudges` knob (default 1 = previous
  behavior).

Honest limits: injection traces are recorded at write time but no retrieval-time
consumer exists yet (the pattern-completion hop remains deliberately unbuilt);
per-turn dedupe keys on the user-message hash, so two identical messages in one
sitting collapse to one row (disclosed fidelity loss, not correctness).

## [0.9.15] — 2026-07-17

Tagging-reliability batch from the 2026-07-17 live store audit (#87–#90): the tag
classifier only ever ran on the mining stream, so explicitly saved memories went in
untagged; and the consolidation tail (candidate naming, promotion, backfill) sat
behind an idle pass that user activity routinely cancels — 35 discovered tag
candidates had waited unnamed for a week.

### Added
- **Turn-end micro-pass** (#90,
  `agent.memory.consolidation.turn_end_micro_pass_enabled`, default on): a bounded
  slice of consolidation tail-work now runs right after each turn's final answer is
  delivered — up to 5 untagged atoms backfill-classified, up to 2 discovery
  candidates named (the model-names-the-cluster step that had never run live; naming
  now writes a real definition, also fixing a latent path where idle-incorporated
  tags kept their placeholder), and all pure-SQL promotion/prune checks — in atomic
  oldest-first units under a hard wall-clock budget (config knob). A new user message
  cancels it between units, exactly like the idle pass; running at every turn end is
  what guarantees the tail drains anyway. Heavy stages (mining, chapters) stay in the
  idle pass; the micro-pass and full pass never run concurrently. Every firing emits
  a `TurnEndMicroPassCompleted` event with unit counts and budget spent.

### Fixed
- **Explicit `remember` saves are classified at save time** (#87): the same two-pick
  bucket/child classification the miner uses now files user-saved memories the
  moment they're written (bounded; classification failure or timeout never blocks
  the save — the atom lands untagged and the micro-pass catches it later).
- **Exactly one bucket per memory** (#88): mining re-classified corroborated
  re-mints and could attach a second, contradictory L1 bucket (observed live, two
  buckets ~1s apart). All bucket writes now route through a chokepoint that keeps
  the first bucket and refuses a different one (logged); the micro-pass heals legacy
  double-bucket rows by the same keep-earliest rule. Known residue: the redundant
  re-classify model call on a corroboration re-mint still happens (bounded,
  wasteful, not incorrect).
- **Tool-novelty capture is store-checked** (#89): "first successful use of tool X"
  now consults the durable store before claiming a first — one observed fact had
  re-fired 14 times across 9 days, silently bumping its timestamp each time.
  Genuine first-use behavior unchanged.

Honest limits: not driven against a live model before release (the classifier call
is mock-tested; the wiring paths are unit-exercised end-to-end); the micro-pass
backfill scans the semantic pool each firing before slicing to its cap (O(pool) —
fine at current store sizes, a LIMIT query is the flagged optimization).

## [0.9.14] — 2026-07-17

First live REPL dogfood on the 4GB-laptop setup (Gemma 4 E2B on llama.cpp, 32k window):
one user question ("what market holiday is closing index tonight"), full event-chain
forensics, three failure classes. Two are fixed here; the third — the orchestrator held
the retrieved answer (a public holiday, 9 ledger mentions, all inside web-researcher
events) and never relayed it — is a model-behavior class the existing default-off
`agent.self_check.enabled` review pass targets, left as a config flip.

### Fixed
- **Baton gate catches bare future-intent, present-progressive, and polite-wait
  announces** (#84): six live turns shipped announces the now/next-anchored patterns
  missed — "I will search for…", "I am executing the search now.", "Please wait a
  moment for the search results." — at both the orchestrator and web-researcher seams
  (same loop, same gate; chain verified: enabled, no overrides, pure pattern gap).
  Widened under the same precision contract: final sentence, start-anchored, tight
  action-verb whitelist, idiom lookaheads ("running out/low/late/behind"); deliberate
  misses documented in-pattern ("finding this confusing", "working on the assumption",
  user-directed "please wait for"). Seven live positives + seven idiom/instruction
  negatives added as regression cases.

### Added
- **doctor: parallel-slot context-split advisory**: llama-server defaults to multiple
  slots and divides `--ctx-size` among them — a 32k launch silently served 8k per
  request, and `init` then clamped the whole pipeline to the quartered window. doctor
  now reads `/props` `total_slots` and, when >1, prints the `--parallel 1` remedy with
  the per-slot math. Advisory only; silent on single-slot or `/props`-less builds. The
  reference-architecture docs now carry the same note on every llama-server launch line.

## [0.9.13] — 2026-07-17

Two UX corrections to the type-anytime input box from its first live dogfood session.

### Fixed
- **Typed messages persist in the transcript** (#85): every box submission now leaves
  a permanent `❯ <text>` line in the scrollback the moment it's submitted — plain for
  a turn-starting prompt, annotated for mid-turn routing (`· queued (2)`, `· → nudge`),
  and re-echoed when a queued message starts its turn so the transcript reads
  chronologically. Same patch_stdout-safe output path as the tool/agent lines.
- **Working indicator moved out of the input box border** (#86): the spinner now
  renders as its own status row at the bottom of the log area, directly above the
  box — showing thinking / tool-burst progress and, between turns, the background
  `· dreaming…` consolidation pass (closing a v0.9.10 cosmetic gap). The row collapses
  to zero height when idle; the box border now carries input metadata only (queued
  count, decision flash, hints, context meter). Still rendered by the prompt_toolkit
  layout — the v0.9.10 single-renderer freeze fix is preserved and its tests stay
  green.

Honest limits: the nudge-annotation echo, the burst-counter text in the status row,
and the dreaming display are unit-tested but were not exercised in the live release
proof (live captures cover idle echo, queued echo, playback re-echo, and the working
row above a glyph-free border); terminal-resize behavior is by-design safe (no fixed
dimensions) but was not explicitly resize-tested.

## [0.9.12] — 2026-07-16

Bench scoring integrity batch. A full train-slice run against a live llama.cpp /
Gemma-4-E2B backend (Windows, 8k-token served window) scored 8 scenarios at 0/20;
transcript forensics traced five of them to harness mechanisms rather than the model —
including turns that produced CORRECT answers and were then scored dead. All five fixed
test-first and re-verified live on the merged tree (v0.9.11 baton gate active).

### Fixed
- **xml-fallback name regexes rejected namespaced registry names** (`mcp:fetch`,
  `plugin:research_tools.exa_search`) that the system-prompt injection itself teaches —
  the `[\w\-]` name class silently produced no match at all; widened to allow `:`/`.`.
- **bench built its ContextManager from the scenario's aspirational window** (e.g. 32k)
  instead of clamping to the machine's real ceiling — a 26,667-token prompt sailed past
  the "overflow must be IMPOSSIBLE" pre-flight into a server 400 with zero compaction
  events. The effective ceiling now clamps to the org config's window.
- **an explicit `limits.max_tool_calls: 0` was silently floored to 1** by the
  `max(1, min(...))` iteration-floor formula; pure-recall scenarios' models answered
  correctly, then died `budget_exceeded` and the right answer was discarded. New
  `BudgetConfig.max_tool_calls` (None = uncapped) decouples the dispatch cap from the
  ≥1-iteration floor; a refused dispatch feeds a tool-role explanation and the turn
  runs on to a normal completion.
- **memory tools were force-registered against `tools_allowed: []`** in pure-recall
  scenarios; registration is now gated per-tool on the allowlist (seeded stores still
  feed system-prompt recall unchanged).
- **the emergency context floor head+tail-shrank oversized prompts without publishing
  `CompactionTriggered`** — a silent context cut is exactly what the event exists to
  record; it publishes now.

Live receipts (merged tree): near_compaction 0/20 → 8/8, loop_resilience_compaction_partial
0/20 → 20/20, stateful_behavior_two_facts 0/20 → 10/10, stateful_behavior_overwrite_recall
0/20 → 20/20, memory_recall 1/20 → 19/20.

Honest remainder: `extension_systems_*` and `plugin_mcp_tool` stay 0 on an unconfigured
machine — bench does not yet wire MCP servers/plugins into its tool registry at all (only
the live REPL path does); that port is the known follow-up. `file_exploration`'s 0/20 is a
genuine model loss (flat, non-recursive glob), left standing.

## [0.9.11] — 2026-07-16

Two owner-ruled changes from live dogfood feedback: the web-researcher's budget was
starving real research (21% of assignments still hit the ceiling after the last raise),
and a turn could end by *announcing* its next step instead of doing it — accepted
verbatim as the final answer (the "dropped baton", #84).

### Added
- **Built-in subagent configs are now user-overridable**: an `agents/<name>.yaml`
  overlay applies on top of the built-in base config for `explore`, `web-researcher`,
  and `search-verifier` (previously such files were silently ignored for built-ins) —
  budgets and other AgentConfig fields become a config edit instead of a code change.
  Bad values fail loudly (`ConfigValidationError`); the built-in toolset itself stays
  fixed by the dispatcher, so an overlay cannot grant new tools.
- **Baton gate** (`agent.baton_gate.enabled`, default on): at the tool-less acceptance
  seam, a deterministic detector flags a reply whose closing move is an announced
  next step ("Now let me read X…", "Next I'll…") and pushes back once — do the work
  now, or state the final answer — bounded to one retry per turn, session-persisted
  like the v0.9.7 recovery nudges. Precision-first: final sentence only,
  start-anchored openers; question-ending handbacks, closing courtesies, and
  mid-reply announces never fire. Live receipt: a turn did 13 successful reads, then
  shipped "Now let me read the notebooks…" as its final answer (2026-07-15).
  Fixes #84 (live since 2026-05-24).

### Changed
- **Web-researcher budget raised**: 28 → 56 tool calls, 14 → 20 minutes. Owner-ledger
  data behind the numbers: 69% of research assignments tripped the old 12-call cap,
  21% still tripped 28, and completions clustered just under the wire. The
  researcher's role-prompt discipline numbers scale to match, and the parent
  agent-tool timeout rises 30 → 40 min to keep its 2× headroom invariant. One
  observed trip class — token-heavy reading blowing the TIME cap at only 20 calls —
  is not addressed by a call-cap raise and stays on the watch list.

Honest limits: neither change was live-dogfooded against a real model before release
(both are exercised through the real loop/runner/dispatch seams in tests); the baton
detector intentionally misses compound closings ("…and now let me check X") and
question-phrased announces — precision over recall, a false positive costs a wasted
round-trip on a good turn.

## [0.9.10] — 2026-07-16

The terminal REPL gets a type-anytime input box. Previously the input prompt only
existed between turns — while the agent worked, the terminal was read-only. The box
now stays live during turns: messages typed mid-turn are routed either INTO the
running turn (a "nudge", delivered at the agent's next step boundary through the same
session-persisted seam as the v0.9.7 stuck-recovery warnings) or into an ordered
queue that plays back as normal turns afterwards. Also ships two fixes that landed
directly on main after v0.9.9.

### Added
- **Persistent input box during turns** (`terminal.inputbox_enabled`, default on,
  TTY-only): the prompt_toolkit input application runs alongside streaming output
  under `patch_stdout(raw=True)`; the frame shows a working glyph, the queue count,
  and each routing decision the moment it's made. Disabling the flag restores the
  previous between-turns-only prompt exactly; non-TTY sessions always use it.
- **Two-tier nudge/queue routing** (`channels/input_router.py`): tier 1 is a small
  deterministic rule table (correction shapes → nudge; future-framed / new-task
  shapes → queue); only the ambiguous middle goes to tier 2 — a single bounded (5s)
  two-way classification call to the configured model, validated in code. Any tier-2
  timeout/error/invalid output → queue (a late message is harmless; a false nudge
  pollutes a running turn). A leading `!` force-nudges. Every decision emits an
  `InputRouted` event with `{decision, tier, rule_or_reason}` so the rules can be
  tuned from real usage. Tier 2 has its own off-switch
  (`terminal.input_router_tier2_enabled`).
- **User-nudge inbox on the agent loop** (`push_user_nudge`): drained into durable
  session history at step boundaries; deliberately outside the stuck detector's
  warning accounting.
- Slash commands typed mid-turn queue deterministically (never classified).

### Changed
- While the box is active, the tool-burst counter and thinking indicator render
  inside the box frame instead of as rich `Status` spinners: the two renderers
  running concurrently could reproducibly freeze the screen when Ctrl+C landed
  mid-burst (verified by a targeted repro before and after the fix). The background
  "dreaming" indicator is not animated in box mode (v1 cosmetic regression).
- With box mode on, Ctrl+C during a turn routes through the box's key binding
  (buffer empty → cancel turn) rather than a signal handler.

### Fixed
- **MCP/plugin tools stay on the native tool path**: registry names like
  `mcp:fetch` violate the OpenAI function-name grammar, so llama.cpp rejected the
  whole `tools=` request (HTTP 400) and every MCP/plugin scenario silently fell to
  XML fallback. Wire names are now sanitized with an unmap at the response choke
  point, and xml mode remembers a `tools=` rejection per client instead of re-buying
  the 400 each iteration.
- **`bash_exec` never launches the Windows WSL stub**: PowerShell PATH order
  resolves `bash` to the System32 WSL launcher, whose distro-less UTF-16LE error
  decoded as NUL-riddled mojibake the model stuck-looped on. Bash discovery rejects
  the stub, searches git-bash locations, honors `LOCALHARNESS_BASH`, and errs
  clearly; tool output decoding sniffs UTF-16 BOMs/NULs before falling back to
  utf-8.

Known limits at release: the tier-2 live path was not exercised end-to-end in the
release proof (its contract is unit-tested; its failure mode is the safe default,
queue); the queue does not persist across REPL restarts; interrupt-and-restart is
out of scope.

## [0.9.9] — 2026-07-16

Packaging release — localharness is now installable from PyPI (`pip install localharness`,
`uv tool install localharness`, `uvx localharness`), so the CLI works from any directory
instead of only inside a repo checkout via `uv run`. No harness behavior changes; v0.9.8
runtime is identical.

### Added
- PyPI publishing via GitHub Actions Trusted Publishing (OIDC, no stored tokens):
  `.github/workflows/publish.yml` builds, smoke-tests the wheel from a clean environment
  and a foreign working directory, and publishes on every GitHub Release.
- sdist build config — source tarballs ship `src/` + docs metadata instead of the whole
  repo (bench corpus, tests, assets were all being packed in).
- Python 3.13 trove classifier.

## [0.9.8] — 2026-07-15

First live validation of llama.cpp as a provider — Gemma 3 4B QAT Q4_0 on stock
`ggml-org/llama.cpp` b10025, run on a 4 GB RTX 3050 Ti / 14 GiB RAM Windows 11 laptop.
The OpenAI-compat transport needed nothing: detection mapped :8080 → llamacpp, `init`
auto-fitted context from `/props`, and the zero-tool scenario converged 19/19 first try.
The road from there to a green *tool-using* scenario surfaced one silent failure class
and a series of Windows onboarding breaks. Headline: in XML fallback mode the model was
never told its tools exist, and the harness's own metrics could not see that —
`tool_call_count=0.0`, `parse_failures=0.0`, every tool scenario 0/n, each turn ending as
a clean "natural completion." Found by one bench run on one machine (n=1); the fixes are
deterministic mechanisms, no broader reliability claim. First release with the full test
suite green on Windows (1956 passed, 0 failed).

### Fixed
- **XML-mode tool schemas no longer depend on the server's chat template**: `_complete_xml`
  sent tools only via the OpenAI `tools=` param and injected the XML syntax block into the
  system prompt only after a `BadRequestError`. llama.cpp answers 200 and silently drops
  `tools=` when the template has no tool block (Gemma 3), so the model free-associated its
  pretrained ```` ```tool_code ```` convention or fabricated results (observed live:
  `HELLO_BENCH_OK` "produced" with zero tool calls). The syntax block now folds into the
  system prompt unconditionally in xml mode, marker-guarded against double-injection;
  `tools=` is still sent for templates that do support it.
- **Foreign tool-call attempts now register as parse failures**: `has_tool_call_attempt()`
  only matched the harness's own taught tags, so an untaught model's genuine attempt
  (```` ```tool_code ```` fences, bare `{"name": …, "arguments": …}` JSON) read as "no tool
  calls" and the act-guard accepted the second tool-less reply as natural completion —
  mechanically `iterations=2.0` on every failing run. Fences and JSON-call shapes now count
  as attempts, and the ParseFailed nudge includes the concrete expected syntax.
- **All-failure bench runs no longer "converge"**: `should_stop` blanket-passed
  `successes==0`, and the Wilson relative half-width at p=0 is Infinity — 0-success
  scenarios stopped early with `succ=inf%` in the stop reason and bare `Infinity` (invalid
  JSON) in summary.json. All-failure now samples to max_runs (`— all failures`), non-finite
  widths render `n/a`, and both summary writers sanitize non-finite floats and dump with
  `allow_nan=False`.
- **Endpoint preflight is dual-stack-safe**: Windows resolves `localhost` to
  `['::1', '127.0.0.1']` and llama.cpp binds IPv4 only; the 200 ms TCP probe could burn its
  whole budget on ::1 — `doctor` said reachable (httpx fell back to v4) while `bench`
  refused to queue, same URL. The probe now races address families
  (`happy_eyeballs_delay=0.1`) inside a 500 ms budget, and detection/bench defaults write
  `127.0.0.1` instead of `localhost`.
- **CLI survives non-UTF-8 Windows consoles**: `init`/`doctor` crashed with
  `UnicodeEncodeError` printing ✓/⚠ under cp1252; stdout/stderr now reconfigure to UTF-8
  (`errors="replace"`) at entry.
- **`bash_exec` launches bash on Windows**: shell-mode spawning re-parses the interpreter
  path, so git-bash under `C:\Program Files\…` split at the space and every command died
  before bash started; exec-form spawning (`bash -c <command>` as argv) is quote-safe
  everywhere and semantically identical on POSIX.
- **Glob tool accepts absolute and `~` patterns**: pathlib rejects non-relative patterns;
  absolute patterns now split into anchor + relative remainder and glob from the anchor,
  on any platform and separator style.
- **doctor's tokenizer check names the real cause**: a 200 response with an unexpected body
  shape no longer prints "returned 200" as its own failure reason (llama.cpp `/tokenize`
  and vLLM `/tokenize` branches both).
- **XML-mode history replay no longer 400s on template-less servers**: the loop records
  native `role:"tool"` turns and assistant `tool_calls` fields; Gemma-class templates
  hard-reject that shape ("Conversation roles must alternate"), killing every iteration
  after the first tool call — and retrying without the `tools` param can't fix a role
  sequence the template refuses to render. xml mode now downgrades outgoing history: tool
  results as `<tool_response>` user turns, `tool_calls` stripped (re-rendered as the taught
  XML when content would be empty), consecutive same-role turns merged. Live rerun:
  zero server-side 400s.
- **Post-tool-call fabrication no longer poisons history**: models trail prose after a
  `<tool_call>` block — invented results written before any result existed — and replaying
  that lets the model trust its own confabulation over the real tool response (observed:
  half of single_read runs answered from imaginary file contents). The history copy of an
  assistant turn is now truncated at its last tool-call block; events keep the full text.
  Live effect: 20/20 grounded "Apricot." finals, up from ~50%.
- **Rubric `contains:` matching is case-insensitive**: `contains:apricot` scored a correct
  "Apricot." as failure. Natural-language containment must not fail on capitalization;
  case-exact checks remain available via `regex:`.
- **Native file tools and bash_exec agree where `/tmp` is on Windows**: pathlib anchors
  `/tmp/...` at `C:\tmp` while git-bash mounts `/tmp` at `%TEMP%`, so `write` and
  `python3 /tmp/...` operated on two different trees — observed as three identical failing
  write/exec retry cycles per run while the scenario stayed green (event counts don't check
  outcomes; caught only by transcript + filesystem forensics). All builtin file tools now
  map `/tmp/...` to `tempfile.gettempdir()` on Windows; write_execute verified end-to-end
  with real `HELLO_BENCH_OK` output from a really-executed file.

### Changed
- **`bench` synthesizes its matrix entry from the live config on provider mismatch**:
  previously `matrix[0]` ran blindly, so benching a llama.cpp backend meant hand-editing
  `bench/bench.yaml` and knowing to add `base_url`. When `matrix[0]`'s provider doesn't
  match the active backend, the entry now comes from `~/.localharness/config.yaml`;
  `--model` and `--matrix` behavior unchanged.
- **Bench fixtures auto-stage**: `bench run` stages `tests/fixtures/bench/` to the
  scenario-visible `/tmp/bench_fixtures` itself — on Windows to both the native `\tmp`
  resolution and git-bash's `%TEMP%` mount, so Python file tools and `bash_exec` see the
  same files. The manual-copy instruction is gone from README/CONTRIBUTING.

### Known gaps
- Managed server lifecycle (`localharness start` spawning/killing the model server) uses
  POSIX process groups; on Windows it degrades to a clear error instead of a traceback and
  its tests are skipped. Launching `llama-server` manually is the supported Windows path
  this release.

## [0.9.7] — 2026-07-14

Five bugs (#79–#83) found by forensic analysis of a failed live replay session — two of
four user turns died in stuck-loop escalations, and the run's own event ledger showed
why: the harness misled the model (a bash tool that wasn't bash, "success" lines for
writes that changed nothing), then its stuck failsafe warned off stale evidence, forgot
its own warning, and killed turns without a summary. All five fixes are deterministic
mechanisms, filed first and fixed test-first. They are designed to break repeat loops
and end unrecoverable turns honestly; live validation is a single replay (n=1) still
pending at release time — no reliability improvement is claimed beyond the mechanisms
described.

### Fixed
- **`bash_exec` now actually runs bash** (#79): it executed via the platform `/bin/sh`
  (dash on Debian/Ubuntu), so bashisms silently misbehaved — observed live as
  `mkdir -p …/{a,b}` creating a literal junk `{a`-named tree with exit 0, corrupting the
  model's picture of its own workspace from its first action. Note: commands that relied
  on strict POSIX-sh behavior now get bash semantics.
- **Write tool reports create/overwrite/no-change honestly** (#80): overwrite results are
  now `Created … (N bytes)`, `Overwrote … (was M bytes, now N bytes)`, or — for
  byte-identical content — an explicit `No change: … do not rewrite it; take the next
  step.` with `unchanged=True`. Previously every write returned the same
  `Written N bytes` success line, so a model rewriting an identical file saw progress
  each time (observed live: the same bytes written 3× in each of two failed turns).
  Anything parsing the old overwrite message must adapt; `mode=append` is unchanged.
- **Stuck detector gives a clean slate after warning** (#81): the repeat-detection window
  is now cleared when a recovery warning fires, and escalation requires fresh evidence —
  the same signature repeated again post-warning, or more than `max_nudges_per_turn`
  (new config, default 3) warnings in one turn. Previously the window was never cleared:
  a model that complied with the warning was re-warned on stale counts, and one further
  repeat killed the turn. Behavior change: uniformly-identical repeats now escalate one
  iteration later (warn at 2, clean slate, escalate on the post-warning repeat).
- **Recovery warnings persist in the conversation** (#82): the nudge was appended only to
  the immediate LLM request and vanished from context the next iteration — session
  ledgers showed the model replying to a warning that wasn't in its history. It is now a
  durable user-role message; history consumers will see it.
- **Stuck escalation ends with the model's partial work, not a dead notice** (#83): on
  escalation the agent now gets one forced tool-less wrap-up ("what's done, what
  remains, next step" — mirroring the existing budget-exhaustion summary) before the
  turn fails; the plain notice remains as fallback on provider error. Costs one extra
  LLM call at escalation time. Turn telemetry (`TurnFailed`, reason `stuck_detected`)
  is unchanged.

## [0.9.6] — 2026-07-14

Shaped by a maintainer live-dogfooding session: four bugs found in real use (#75–#78,
including two mined from the session's own event ledger) plus the first slice of the
during-turn UX work. All receipted and test-first as before.

### Added
- **In-turn progress narration** (terminal): during a long multi-stage task, the model's
  short stage statements now render as dim lines opening each chunk of tool activity —
  "· Pulling the data… ◆ read … · Now building the model…" — at most one per chunk, first
  line only, 160-char cap, with the final answer still rendered exactly once in its panel.
  A one-line prompt nudge encourages the model to announce stage transitions; the render
  is the mechanism, the nudge only shapes wording.

### Fixed
- **Truncated tool calls are never executed** (#77): when a completion hits the
  output-token ceiling mid-tool-call, the loop previously executed the mangled call —
  yielding either a confusing validation error retried blind, or a "successful" silently
  truncated file, at ~a minute of dead air and a full context resend per retry (a real
  session burned ~2M tokens in one such turn). The finish reason is now captured (it was
  read nowhere) in both tool-call modes; a length-truncated response's calls are
  suppressed and the model is told exactly what happened and to write in smaller pieces.
  The write tool's description now steers large files toward `mode=append` chunks.
- **Memory consolidation defers while a turn is in flight** (#78): "activity" previously
  meant new user messages only, so a long agent turn could have the background pass (and
  its embedder) running concurrently with live inference on the same GPU — observed for a
  full 194 seconds inside an active turn. Turn start now defers/cancels the pass exactly
  like typing does, and idleness is measured from turn END (it was measured from the
  user's message, i.e. turn start).
- **The agent knows its working directory** (#75): the system prompt stated the date but
  never the location, so "make a folder for yourself" landed in `$HOME` instead of the
  project directory the session was launched from. The prompt now states the launch
  directory with guidance to create files under it unless told otherwise.
- **The embedding model loads once and silently** (#76): the tag-discovery embedder was
  reconstructed — weights reloaded — on every idle pass, and its loader chatter
  (HuggingFace/torch/tqdm write directly to the terminal, bypassing logging) printed over
  the interactive input box. It now loads once per process inside an output-suppression
  guard; the quiet "· dreaming…" status is the only visible sign of background memory work.
- **Cleaner tool counter lines**: the burst counters dropped their decorative description
  suffix (`◆ web_search · web_fetch · 23/23`); the separate untrusted-web-results security
  note is unchanged.

## [0.9.5] — 2026-07-14

The third audit wave: 13 fixes (#62–#74) closing out every verified finding from the
post-ship audit — including the memory (chapter-writer) batch that needed maintainer
design rulings. Same discipline: each bug filed before its fix, fixed test-first, closed
by its fixing commit.

### Fixed
- **Healing a memory chapter can no longer steal another chapter's identity** (#64): when
  the staleness recheck rewrites a chapter, the rewrite previously re-picked which chapter
  to replace by best overlap with no preference for the original — on a tie (common, since
  a chapter overlaps itself perfectly) the healed content could take over a near-duplicate's
  identity while the original's history dead-ended. The heal now hard-prefers the original's
  key and only moves to another chapter when strictly better, always recording a successor.
- **The chapter-writing kill switch now kills** (#65, maintainer-ruled): setting
  `schema_writer_enabled: false` stops BOTH chapter-writing paths — the writer AND the
  staleness recheck, which previously kept minting/rewriting chapters with the "kill lever"
  off. The recheck keeps its own sub-switch for fine control when the master is on.
- **Chapter bookkeeping integrity** (#66, #67, #69, #70, #71): containment and
  refresh-adoption now score against the same ACTIVE-primary member sets — dead members and
  auxiliary rows no longer skew the comparisons that decide folding vs minting (the
  duplicate-sibling-chapter class); one claimed-key set is shared per consolidation pass
  (the writer can no longer undo the recheck's heal in the same pass); chapters superseded
  mid-pass are skipped instead of redrafted; and member maps are built once per pass
  instead of per write (thousands of redundant queries removed).
- **The chapter recheck no longer starves** (#68): a healthy revalidation now advances the
  chapter's recheck cursor, so the oldest-first window rotates across the whole population
  instead of re-checking the same few forever. Disclosed behavior note: decay and ranking
  read the same timestamp, so a chapter that keeps passing revalidation now also stays
  fresher — revalidation counts as corroboration, consistent with how folds already work.
- **Chapter redrafts read history once, asynchronously** (#72): previously each redraft
  performed two synchronous full-file history reads on the event loop.
- **Doomed inference requests fail fast; queue waits are visible and bounded** (#62,
  maintainer-ruled semantics): a dead endpoint is now detected by a sub-millisecond TCP
  probe BEFORE entering the inference queue — previously such a request could wait 90+
  seconds behind unrelated work with only a generic spinner. Waiting for a busy-but-healthy
  server logs its state after ~2s and is bounded by a new, generous
  `provider.inference_queue_wait_seconds` (default 600, 0 disables) — the ceiling applies
  to the WAIT only; a generation in flight is never timed out.
- **Delegation outcomes are receipted** (#73): every `agent` tool completion now renders a
  truthful terminal line derived from the tool result — `◆ agent <name> — completed` or
  `— FAILED: <reason>` — so a failed delegation is visible regardless of how the model
  narrates it (observed live: a failure presented as a sub-agent success). The delegation
  tool's description now teaches passing a self-contained task, with worked examples.
- **The glob tool finds files under a trailing `**`** (#74): Python's `pathlib` returns
  directories only for patterns ending in a bare `**`; the tool now normalizes these, and
  its description discloses that `~` is expanded and relative patterns root at the process
  working directory. This combination had let the assistant confidently tell a user their
  own agent was "a built-in" that couldn't be edited.
- **Internal eval-sweep token pollution** (#63 — dev-only script, not shipped in the
  package): dispute-bookkeeping prefixes are stripped before the stale-token comparison,
  preventing false retractions of freshly mined facts containing ordinary words like
  "user".

## [0.9.4] — 2026-07-14

The second wave of the same audit (see 0.9.3): seven agent-lifecycle bugs found by driving
the full create → see → use → persist → collide → escape journey against a live server
(#55–#61), each filed before its fix and fixed test-first.

### Fixed
- **`localharness agent create` refuses to overwrite an existing agent** (#55): it
  previously reported "✓ created" while silently replacing the file — erasing, in the live
  test, the user's explicit read-only tool restriction. Now: an explicit error naming the
  path, exit 1; `--force` opts into replacement. This brings the CLI path in line with the
  invariant the conversational flow already enforced.
- **Answering "change" at the creation confirm prompt now actually changes something**
  (#56): the follow-up is appended to the stored description so both the original intent
  and the correction reach the generator — previously the correction was silently discarded
  and an identical config regenerated. A too-short first description no longer wedges the
  wizard permanently.
- **Generated YAML is validated before you are asked to approve it** (#57): validation
  previously ran only at deploy, so you could approve the product's own output and then get
  a raw Pydantic error wall (complete with a pydantic.dev link). Now an invalid generation
  triggers one regeneration with the error fed back, then a truthful abort; errors are
  compacted to `field: message`; and the generation prompt states the legal values for the
  enum fields it names, derived from the models so they cannot drift.
- **A newly created agent exists immediately** (#58): deploy now registers it into the live
  session — `/agents` lists it and the delegation tool advertises it — where previously it
  was invisible and unreachable until restart. Covered by unit/integration tests (not a
  live-model run); editing an existing agent's YAML by hand still needs a restart.
- **You can escape the creation wizard like a human** (#59): leading cancellation phrases
  ("never mind", "forget it", "actually, cancel", …) deterministically cancel — previously
  only four undocumented exact-match words worked, and "actually, never mind, forget it"
  became the agent's description. Descriptions that merely contain such words ("an agent
  that helps me cancel subscriptions") are unaffected, and the escape is now advertised in
  the wizard's own prompts.
- **`/quit` mid-wizard cancels the wizard, not your session** (#60): it previously
  hard-exited the entire session silently while bare "quit" cancelled safely. The first
  `/quit` now cancels creation and says so; a second one exits.
- **The CLI spec no longer documents commands that don't exist** (#61): `agent run` and
  `agent delete` are marked as planned (design retained), and a note documents how to edit
  or remove an agent today.

## [0.9.3] — 2026-07-14

A hardening release: 28 bugs found by a systematic post-ship audit — adversarial code
verification plus scripted "live user journey" testing against a real server — each filed
as a GitHub issue before its fix (#27–#54), fixed test-first, and closed by the fixing
commit. No new features beyond a `--version` flag and honest new warnings.

### Added
- `localharness --version`: prints the installed version.
- `localharness model` now **warns when your configured default model is not among the
  models the server is actually serving (or you have downloaded)** (#50) — previously the
  list simply showed no `[active]` marker and said nothing, so a default that had drifted
  from reality was invisible until `start` failed.
- `localharness model --config-dir` for parity with every other command (#35).

### Fixed
- **Conversational agent creation is now honest, and the schema gap behind most of its
  failures is fixed** (#33, #27, #29, #28): the YAML-generation prompt now states the real
  config contract — required fields, allowed keys, and the nested `tools`/`permissions`
  shapes, all derived from the Pydantic models so prompt and schema cannot drift. Failures
  are truthful ("Agent was NOT created …") instead of the previous unconditional "Agent
  created." after a failed deploy; a provider error during generation no longer kills the
  whole session; a nameless config fails explicitly instead of deploying as a silent
  "new-agent" placeholder that overwrote its predecessor. Live-tested against a real model:
  the truthful-failure fixes held on every attempt; the schema fix turned a reproducible
  0-of-4 deploy failure into a working generation — but generation is still sampling-based,
  so a model can occasionally emit invalid YAML on a given attempt (you now get the truth
  when it does).
- **`localharness start` no longer hangs forever on a startup failure** (#43): any hard
  failure after the memory store opened (e.g. the configured model isn't served) used to
  leave a non-daemon database worker thread alive, hanging process exit indefinitely. The
  whole startup window is now covered by ordered teardown — the same scenario exits
  non-zero in seconds.
- **Startup actually checks whether your model is reachable** (#44): the capability probe's
  failure result was computed and then ignored, so the "Cannot reach model" guard could
  never fire and the eventual error blamed the tokenizer. Startup now fails fast, names the
  real cause (model not served vs endpoint unreachable), and points at `localharness doctor`
  / `localharness model`.
- **A `/model` switch is durable and honest** (#30, #31, #32, #34): a failed tokenizer
  rebind restores the previous binding and tells you in-channel (previously it reported
  success and every later turn errored until restart); the context-window budget is re-read
  from the server per switch (a 128K→32K hot-swap no longer keeps the old ceiling and 400s
  mid-session); the probe runs off the event loop (no more multi-second UI freezes); and a
  managed-server switch persists the server's launch model, so the next cold start boots
  what you switched to.
- **`--config-dir` now truly isolates an instance** (#35): the user overlay, kill-file,
  audit log, and REPL history all previously resolved to hardcoded `~/.localharness` paths
  regardless of `--config-dir`, so two instances silently shared (and clobbered) state. One
  resolution rule now applies everywhere (explicit flag → `LOCALHARNESS_DIR` →
  `LOCALHARNESS_HOME` (legacy) → `~/.localharness`); defaults are unchanged for
  single-instance setups. Also: the model-switch pin warning now catches division-level
  pins (#36), an audit-log write failure is no longer misreported as a failed persist
  (#37), a reachable-but-malformed server response is no longer diagnosed as "Is it
  running?" (#38), and `localharness model ""` is rejected instead of silently persisting
  an empty default (#39).
- **Correcting one memory can no longer corrupt a different one** (#45): a user correction
  used to dispute whichever fact was most recently *retrieved*, with no check that it was
  related — silently downgrading an unrelated fact below the injection threshold. A
  correction now only disputes a content-related staged fact, and quarantines otherwise.
  **Reconciliation — the only repair path for disputed facts — now runs before the heavy
  cancellable steps** (#46), so ordinary typing no longer starves it forever.
- **Ctrl+C during generation cancels the turn, not the session** (#47) — previously the
  safe case (idle) was absorbed while the case you actually reach for (mid-generation)
  killed the whole session. A second Ctrl+C while cancelling still hard-exits.
- **Unknown slash commands are rejected instantly and deterministically** (#48) — `/typo`
  no longer gets sent to the model as chat to improvise an answer.
- **The first-run hint actually reaches interactive terminals** (#49): "Describe a task,
  or /help for commands." now renders inside the managed input box (it was fragile
  scrollback the box repainted over — visible in piped mode, missing in a real TTY, i.e.
  for every actual human). Returning sessions get a short `/help` reminder.
- **Internal eval-harness honesty** (#40, #41, #42 — dev-only scripts, not shipped in the
  package): the memory-quality grader could certify a run as passing even when one of its
  required checks had failed (its pass/fail gate and its failure reporting had drifted
  apart); its regression comparator could flag a false regression on a run the grader had
  already excused for a known, disclosed reason; and its dead-server detector could misfire
  on ordinary reply text containing words like "refused" — it now matches connection-level
  failure signatures only.
- **Docs and messages that lied** (#51, #52, #53, #54): the first-run pointer no longer
  links a 404 page; `init --help` documents the real probe order (`:8000` — vLLM's default
  — was omitted); `doctor`'s missing-agents-directory remedy now works (`init` creates the
  directory); `validate --strict` discloses that it is reserved instead of silently doing
  nothing. Plus: `model` fat-finger help (case-insensitive "did you mean", numeric-range
  hints) and a README row for `model`.

## [0.9.2] — 2026-07-12

### Added
- **Security defaults now update themselves on first start after an upgrade** (#15).
  `init` bakes the fully-resolved `org.permissions.deny_patterns` into your config.yaml,
  so a later growth of the shipped default deny list (v0.9.1 grew it 7→24) used to require
  a manual re-run or hand-edit — the gap the v0.9.1 notes disclosed. Now the first
  `localharness start` after a package upgrade folds the new defaults in automatically:
  additive only (your own entries are never removed or reordered, no other key is touched),
  a timestamped backup is written first, and it is **revision-stamped** — so a default you
  deliberately deleted is respected and never re-added, and an up-to-date config is a silent
  zero-cost no-op. Run `localharness config migrate --dry-run` to preview it, or
  `localharness config migrate` to apply it explicitly (same engine).

### Fixed
- **Background memory work no longer prints into the REPL — it shows as a quiet
  "· dreaming…" status instead** (#20). When a session starts (or goes idle) with pending
  work, the memory consolidation/mining pass used to spill its internal progress and
  warning lines into the interactive prompt — landing over the input box before you had
  typed anything, so it read as "something is broken." Those details now go to a log file
  (`<agent-dir>/memory.log`) instead, and while a pass runs the terminal shows a single
  unobtrusive `· dreaming…` spinner that clears the instant the pass ends, you start
  typing, or a new turn begins — it never draws over the input box (it can only appear when
  the prompt isn't up). Terminal-only: Discord, bench, and eval channels are unchanged. The
  leak was Python's default last-resort stderr handler surfacing the memory subsystem's
  `WARNING`/`EXCEPTION` log records, since the interactive start path configured no logging
  handler of its own.
- **Every LLM call path now streams at the transport level** (#18). Timeouts and
  cancellations no longer leave the local server generating into the void: with a
  whole-response request the client read-timeout races the *entire* generation, and a
  cancel leaves the engine decoding up to `max_tokens` of wasted GPU with no client
  listening. Two defects are closed. (1) XML tool-call mode was silently non-streaming —
  `_complete_xml` accepted a `stream` flag and ignored it, so any model whose capability
  probe fell back to XML mode lost streaming across the whole agent loop, with no log
  signal. (2) Four call sites still sent whole-response requests and now stream: the idle
  memory-consolidation adapter (cancelled by design on every idle→active transition, so it
  fired constantly), the compaction summarizer, the autoresearch proposer, and REPL
  agent-creation. Streaming makes the read-timeout apply between chunks and a client
  disconnect observable mid-generation. Present since the first release (the idle-
  consolidation path since v0.9.0).
- **Directory `grep` is bounded and returns partial results instead of hanging** (#21).
  A directory search used to materialize the entire recursive tree (`sorted(rglob(...))`) with
  no exclusions and read every file whole — including `.git`, virtualenvs, caches, and multi-GB
  binaries — so a `grep` at a repo root hung the full tool timeout and returned nothing (observed
  live: four `path: "."` greps each burned the 35 s timeout for zero output). The walk is now an
  iterative `os.scandir` that prunes hidden and vendor/VCS dirs (`.git`, `.venv`, `node_modules`,
  `__pycache__`, caches, `dist`/`build`) at traversal time, skips files over 1 MB and binaries
  (NUL sniff), and stops at a 20 000-file / 20-second budget — returning the matches found so far
  with an explicit `... (scan capped: …)` note and `truncated=True` rather than dying silent at
  the harness timeout. Opt hidden/vendor dirs back in with `include_hidden=True`. Present since
  the tool's first release.
- **`localharness components set agent.<axis> <value>` now works instead of always failing**
  (#22). Every agent-scoped set — including the documented safety lever
  `components set agent.memory.consolidation.tag_grouping_enabled <true|false>` — died with a
  Pydantic `Extra inputs are not permitted` error before writing anything. The set validated the
  whole merged config against `HarnessConfig`, whose top level has no `agent` key (agent axes live
  in the separate `AgentConfig` model), so the advertised mechanism was structurally dead for every
  agent axis even though `components get`/`list` displayed those axes fine. The set now routes
  `agent.*` validation through `AgentConfig` and writes an `agent:` section into the user overlay
  (`~/.localharness/overrides.yaml`) — the same layer `components get` reads back, and one that
  `ConfigLoader.load_agent()` now deep-merges as a LOW-priority default beneath each agent's own
  yaml (per-agent config still wins). `load_harness` and the harness-path validation exclude that
  `agent:` section (it is not a `HarnessConfig` field), so `org.*`/`provider.*` sets are byte-
  unchanged even after an agent axis has been set. Scope note: `bench`/eval and programmatic
  subagents build `AgentConfig` directly and do NOT read the overlay — only the live
  `localharness start` load path honors it. Present since `components set` first shipped.

### Changed
- **Tag-keyed memory grouping ships built-but-OFF, honestly.** This release contains the
  "tags become grouping truth" re-key (memory folding and correction validity keyed to the
  validated tag axis instead of the free-text topic word, so a wrong topic word cannot merge
  unrelated facts or authorize a correction) behind
  `agent.memory.consolidation.tag_grouping_enabled` — **default `false`**. Its pre-committed
  regression gate fired on the first live proof: with tag-keying on, a correction whose tag
  classification differs from its target's stopped superseding the stale value (a real
  reconciliation gap the old topic-word keying caught). Per the pre-committed kill, the
  mechanism ships dormant: `false` is byte-identical to the previous behavior (test-pinned on
  both re-keyed paths), and the flag is the re-attempt surface. Also included, inert until
  then: a backup-guarded, idempotent, bounded-revert tag backfill script and a reproducible
  grouping-regression comparator.
- Clustering cleanup: the dead slug-based grouping helper was removed; chapter membership has
  derived from validated tags (not topic words) since v0.9.0 — now regression-locked both ways.

## [0.9.1] — 2026-07-12

### Security
- **Default deny list grows destructive service/process commands** (#15). New default-denied
  `bash_exec` forms: `docker stop/kill/rm`, `systemctl
  stop/disable/kill/mask`, `pkill`, `killall`, `kill`, `shutdown`, `reboot`, `poweroff`,
  `docker compose down` / `docker-compose down`, plus embedded forms of `rm -rf` and `sudo`
  (e.g. inside `x && …` chains). Read-only ops (`docker ps`, `systemctl status`, …) stay
  allowed. Found in live use: an agent stopped its own vLLM inference containers mid-run.
  **Behavior change:** agents that legitimately need these commands must now re-allow them
  via an explicit `org.permissions.deny_patterns` override in the root config (division-
  and agent-level config can only narrow, never re-allow). **Existing installs do not pick
  the new list up automatically:** `localharness init` writes the fully-resolved deny list
  into `~/.localharness/config.yaml`, so an already-generated config keeps its old
  7-pattern list until you re-run `init` or add the new patterns to
  `org.permissions.deny_patterns` by hand.
- **The shipped `sudo` deny pattern had never matched.** `bash_exec(sudo:*)` required a
  literal colon after `sudo`, so this defense-in-depth layer never fired on a real command
  in any release. Corrected to `bash_exec(*sudo *)`, with tests that replay real commands.
- **Opt-in workspace fence: `permissions.workspace_root`.** When set, `write`/`edit`
  targets and `bash_exec`'s `working_dir` must resolve inside it (symlink-safe via
  `resolve()`), and a confined bash call's default working directory becomes the workspace
  root. Off by default (`None`) — existing file-write/run behavior is unchanged.
  Motivating incident, also from live use: model-authored files landed inside the
  harness's own repo checkout. The repo's own eval scripts now run their subject agent
  confined to a per-run scratch directory.
- Honest limits: deny patterns match raw argument strings (no shell parsing — a `cd`
  inside a single command string is not caught); the no-OS-level-sandbox gap is unchanged
  and documented in SECURITY.md. The deny list and the fence are policy layers, not a
  sandbox.

### Fixed
- **`doctor` probed `/v1/v1/models` and reported the model check green anyway** (#16). The
  model-availability probe appended `/v1/models` to a base URL that already ends in `/v1`
  (and `/api/tags` onto the `/v1` base for Ollama, whose tags endpoint lives at the server
  root), and a non-2xx response still passed. Doctor now builds probe URLs from the
  stripped server root and fails the model check on HTTP errors. Present since the first
  release.
- Removed the dead `DEFAULT_DENY_PATTERNS` constant (`config/defaults.py`) — it referenced
  a nonexistent tool name and was consumed nowhere; the live defaults are the
  `PermissionConfig` field defaults.

### Changed
- **Memory: `mining_novelty_fold_threshold` default 0.5 → 0.70** — the parameter-sweep
  winner. Folding is more conservative: near-duplicate facts still merge, distinct facts
  are safer from erroneous merges.
- Eval harness: the subject agent now runs with service-ops commands denied and a confined
  per-run workspace; the eval loop's context bound was raised 32,768 → 131,072 tokens (the
  served window) — the old 32k cap dated to a hardware fault since resolved by RMA.

## [0.9.0] — 2026-07-11

### Added
- **Amortized re-mining (the "residue ledger").** Transcript records the extractor saw but
  never used are queued and re-mined during later idle passes in small isolated chunks,
  with a bounded attempt cap that retires exhausted entries — nothing is deleted, coverage
  becomes recoverable instead of lossy (schema v7).
- **Mining coverage telemetry.** Every consolidation pass reports records seen, cited,
  queued, re-mined, rescued, and retired.
- **Novelty gate.** A re-extracted fact folds into its existing atom (strict token-subset +
  matching numbers + similarity threshold) instead of minting a duplicate — deliberately
  conservative so distinct facts never merge.
- **Self-echo guard.** Only user-authored evidence advances a fact's confidence — the model
  restating its own claims no longer reinforces them.
- **Embedding-similarity clustering edge, two-factor.** Topics can relate via embedding
  cosine similarity, but never on similarity alone — an edge still requires a shared
  salient token.
- **Chapter refresh.** A topic chapter keeps its identity as membership drifts — a grown
  cluster supersedes its old chapter instead of spawning a duplicate.
- **Cluster hygiene.** A chapter can no longer be absorbed into a cluster containing its
  own member atoms.
- Eval protocol: configurable idle passes; facet-aware chapter grading.

### Changed
- Terminal view: tool calls render as compact one-line summaries instead of full bodies;
  all dynamic text is markup-escaped so bracketed content displays verbatim.
- Production mining budget default raised to 50 records/pass; write budgets configurable
  to 10k.

### Fixed
- A correction now retires the stale fact even when the corrected value already exists in
  the store (the duplicate-skip previously dropped the supersede silently).
- The supersede directive is recognized in any field position of an extraction line, not
  only the canonical last field.
- Terminal display corrupted bracketed text by interpreting it as style markup; misleading
  result line counts removed.

### Known issues
- Under a stricter grounding re-grade (supermajority instead of majority) the passing
  validation verdict flips; the standard-rule pass is disclosed as such by the eval.
- Long-output models can pressure the context-compaction budget (emergency truncations
  observed); compaction rework is queued.
- Occasional recoverable HTTP 400s on parallel tool calls with larger models.
- Tool-grounded and ungrounded numeric claims currently receive equal memory trust; a
  source-reliability gate is planned.

## [0.8.1] — 2026-07-09

### Fixed
- **The live bench suite can no longer pass vacuously.** Three open live-suite bugs shared
  one disease: with a misconfigured vLLM endpoint the suite could run to GREEN while every
  run errored (#3, #4, #5). The synthetic gate corpus scored its success rubric with an
  empty `contains:` needle — `"" in text` is always true, so a run that died before
  emitting a token still scored 1.0; the corpus now demands a literal the prompt tells the
  model to emit, and `SuccessCriteria` rejects any empty-needle `contains:`/`regex:`/bare
  rubric at load time so the footgun cannot silently recur. The budget-cap test asserted
  only `success is False`, which any unrelated failure also satisfied — it now requires
  exactly the capped behavior: one action dispatched (an early-erroring run dispatches
  zero → RED, an uncapped run dispatches two → RED), the second step's effect absent. And
  the live provider baked its own model/endpoint defaults while the preflight resolved
  `base_url` from a different source, so an opted-in run could probe one server and test
  another — both now share a single `live_target()` resolver (`LOCALHARNESS_LIVE_*` env)
  that hard-fails loud when unpinned, and the preflight verifies the pinned model is
  actually served. Verified against a live endpoint: the full live suite is green when
  correctly pinned, and RED/loud on wrong-model, unpinned, and errored runs.

## [0.8.0] — 2026-07-05

### Added
- **The write gate now predicts.** Alongside the motif capture floor (a tool error that
  later resolved, a stuck loop that recovered), the harness now scores *every* tool outcome
  against that tool's own history — per-tool statistical priors computed in pure SQL, zero
  model calls, zero decode tokens. Each outcome falls into one of four quadrants — *routine*,
  *surprising failure*, *unsurprising failure*, *quiet surprise* — plus an honest *cold start*
  when a tool has too little history to predict from. A **surprising failure** (a
  normally-reliable tool erroring) becomes a captured memory; an **expected** failure stops
  being news — the junk the old motif gate had no way to suppress. The whole
  expectation→outcome→surprise reconciliation rides the event bus the harness already carries,
  as a sibling subscriber that changes no existing gate.
- **User corrections write quarantined, reversible facts.** A zero-NLU tripwire flags
  correction-class turns ("no", "i meant…", "actually…"). An explicit correction *phrase*
  scoped-supersedes the single most-recently-staged fact it was most likely about — the full
  original text is preserved behind a dispute marker, never truncated or erased — while every
  other in-scope correction writes a standalone quarantine fact from the user's own words.
  All reversible through fact history; all keyed so a repeat corroborates instead of
  duplicating.
- **Everything new is capture, not behavior.** Every write in this tranche lands *below* the
  injected-memory visibility line (confidence ≥ 0.7 **and** retrieval-strength ≥ 0.2): the new
  facts live in the store and are searchable, but they do not enter the prompt — and so do not
  change what the agent *does* — until an idle consolidation pass confirms them. Correction and
  disputed rows are held back from promotion pending a deeper reconciliation pass. One config
  lever (`predictive_gate.write_live`) reverts the entire live-write path to motif-only capture
  while the scorer keeps logging telemetry — a pre-committed KILL.
- **Proven by offline replay.** Replaying one real bus-events trace through both gates, the
  predictive gate's capture recall on the surprising-failure population is **73/73** versus the
  motif gate's **68/73** — measured directly against the population, independent of any
  hand-label proxy. The junk-write-rate comparison is methodology-sensitive (it depends on the
  grading applied — under the strictest re-grade the precision comparison inverts, while the
  recall result is grading-independent), so both gradings ship in the repo's report tooling
  (`scripts/gate_replay_comparison.py`) rather than as one headline number.

### Known limits (named, not hidden)
- **Correction detection is lexical.** The trigger lexicon is a recall-first tripwire, not a
  classifier — measured recall ~23% on a real hand-labeled census, so corrections that don't
  use a trigger word are missed. A model look is future work; a false trigger costs one logged
  record, a miss costs a missed correction.
- **Expected-failure suppression and stuck-recovery are synthetic-proven.** The real trace
  carries zero unsurprising-failure and zero stuck-recovered events; both are covered by unit
  tests, not a real occurrence — disclosed, not declared won.
- **Statistical priors are per-tool and silent below 5 observations** of a tool (neutral
  score, cold-start quadrant); the motif capture floor covers from turn one.
- **The injected block still does not steer the first move.** New writes sit below the
  visibility line, so they capture — they do not yet change the agent's opening action.

## [0.7.0] — 2026-07-04

### Added
- **Sessions are real now, and the next sitting remembers the last one.** Each run of
  `localharness start` is a "sitting" with its own session record. When it ends, the
  harness derives a one-line, payload-first summary of what actually happened — the error
  you resolved, the stuck loop it recovered from — and saves it to the agent's memory
  (a sitting with nothing of substance is suppressed, never padded with filler). A fresh
  sitting can then answer "what did we do last time?" straight from its injected memory
  block, with zero tool calls. Summaries the harness writes when it compacts context now
  persist too, so what got compacted away isn't lost to the next sitting. This closes the
  0.6.0 known-limit "session-history recording is not wired yet."
- **Session summaries carry the topic, and the shelf carries the timeline.** The
  end-of-sitting summary now leads with a trimmed slice of what you asked
  (`asked: "any fun events this weekend…" — 3 turns, 1 delegation`) whenever there is no
  error-lesson to lead with — a pure conversation is no longer invisible to memory. The
  injected "Recent Session History" renders each sitting with a relative day and clock
  time (`- today 11:47am: …`), newest first, hard-capped at 8 lines; older sittings stay
  in the store and remain searchable. Rendering reads the sessions table directly — the
  on-disk format is unchanged, and the block stays byte-stable within a day (the labels
  flip with the existing daily date change, preserving the prefix cache). Still zero
  model calls end to end; empty sittings still write nothing.
- **A live "thinking…" indicator in the REPL.** While the model is generating, the
  terminal shows an animated spinner that clears the instant real output arrives — a
  tool-call line, the answer panel, or the input prompt. Replaces the occasional static
  "Working…" line, so long generations no longer look like a hang.

### Changed
- **The root agent is now the orchestrator, by name.** `localharness start` creates and
  selects the root agent as `orchestrator` (was `default`), matching the architecture's
  own vocabulary. Existing installations migrate automatically on first start and keep
  every memory: `agents/default.yaml` becomes `agents/orchestrator.yaml`, and the memory
  store (facts, sessions, MEMORY.md, history) is adopted under the new name — one-time,
  idempotent, crash-safe. If you already have your own agent named `orchestrator`, the
  migration refuses (nothing is merged or overwritten) and the root keeps its old name;
  a console warning explains how to resolve. `--agent default` redirects to
  `orchestrator` with a note. Direct subagent addressing is unchanged, except the
  name `orchestrator` is now reserved for the root (mirroring the old `default` guard).

### Fixed
- **Conversational turns no longer surface meta-narration or duplicated answers** (#6).
  The act-guard — the nudge that turns "I'll go look that up" into an actual tool call —
  used to ask the model to restate its final answer when no tools were needed, which
  could produce a narrated duplicate ("You're right, my previous reply was just a
  conversational response…") in the output panel. The nudge now requests a sentinel the
  harness swallows, and the original reply is delivered unchanged. The leak had been
  live since v0.5.0.

## [0.6.0] — 2026-07-03

### Added
- **Persistent memory that learns from experience.** Agents now write, rank, consolidate,
  and retrieve long-term memory automatically — no memory prompt-engineering required:
  - **Two write paths.** A `remember` tool for deliberate saves, plus an automatic write
    gate that captures lessons from prediction-error signals the harness already emits —
    a tool call that failed then later succeeded, a stuck loop that recovered — at zero
    additional model calls.
  - **Nothing is overwritten.** A conflicting fact *supersedes* the old one (still
    retrievable on explicit request); every fact carries provenance to its source episode.
  - **Ranking at zero token cost.** Activation scoring (used-often + used-recently,
    ACT-R-inspired) runs in-query inside SQLite to decide which facts earn prompt space.
    Trust and accessibility are tracked as separate numbers.
  - **A byte-stable injected index.** The in-prompt memory block is an index (fact names +
    one-line payload-first descriptions) whose bytes are untouched by reads and retrieval —
    reads accumulate in a staging ledger instead of reordering anything. The bytes change
    only at consolidation folds, genuine new writes (a `remember`, a supersede), and day
    boundaries — preserving the inference server's prefix cache between those points.
    Measured on reference architecture A: one changed byte near the top of a 32k-token
    prompt costs ~16 s of time-to-first-token, so this stability is load-bearing, not
    cosmetic.
  - **Idle consolidation ("sleep").** When the user goes idle (or a session starts with a
    stale watermark), a background pass promotes lessons seen in ≥2 episodes (or one
    salient recovery) into the prompt-visible tier, decays unused facts out of the index
    (never out of the store), and trims a soft capacity cap by demotion — never silent
    deletion. A user message cancels an in-flight pass immediately.
  - **Hierarchy + structure-aware search.** Over-window document analyses persist their
    gist/schema trees, and `memory_search` routes through the graph neighborhood — gists
    route the search, leaf records anchor the answer. The 0.5.1 number-provenance net
    extends to memory: a figure in a promoted gist that appears in no source leaf is
    flagged.

### Changed
- **Local inference is serialized by default.** Completions against a local endpoint queue
  through a two-layer inference gate — an in-process semaphore
  (`LOCALHARNESS_MAX_CONCURRENT_INFERENCE`, default 1) and a cross-process per-endpoint
  lock (`LOCALHARNESS_INFERENCE_LOCK=0` disables) — held for the full request including
  stream consumption. Motivation: a 2026-07-02 hard-freeze postmortem on unified-memory
  hardware — concurrent prefills can push the GPU driver into allocation failure that no
  OOM killer sees. Decode on one GPU is engine-serialized anyway, so serial costs almost
  no wall-clock. The cruncher's map stage follows the same default
  (`LOCALHARNESS_CRUNCHER_MAP_CONCURRENCY`, was hard-coded 8).
- **`web_fetch` downloads are streamed and capped** at `LOCALHARNESS_FETCH_MAX_BODY_BYTES`
  (4 MB default) — unbounded response bodies were a whole-box OOM vector via one
  pathological URL. The cap is surfaced in the retained page, never silent.
- The cruncher's chunk-size cap doubled (16k → 32k tokens) after a chunk-size/quality
  knee measurement.
- The injected memory block's index render is now activation-ordered,
  retrieval-strength-gated, and payload-first. (Index-mode injection itself — names +
  descriptions in the prompt, full bodies on demand via `memory_get`/`memory_search` —
  was already the default.)
- The 0.5.3 FTS5 MATCH quoting is generalized into a full query sanitizer: operator
  characters anywhere in a `memory_search` query are literal terms, never syntax.

### Fixed
- Promoted lesson payloads survive every render layer (payload-first line rendering; the
  index line budget no longer truncates the discriminating content out of a lesson).
- The live-vLLM test suite resolves endpoint/model from `LOCALHARNESS_LIVE_MODEL` /
  `LOCALHARNESS_LIVE_BASE_URL` env vars instead of a hermetic-fixture placeholder that
  broke server-side token counting.

### Known limits (named, not hidden)
- Session-history recording is not wired yet; the injected block omits that section until
  it is (planned next milestone).
- The consolidation LLM-replay step ships wired OFF (built, gated, unit-tested — including
  cancellation of its in-flight generation the instant a user message arrives); 0.6
  consolidation decisions are heuristic (recurrence + salience), not model-judged.
- Auto-capture is motif-gated (resolved-error / stuck-recovery); a statistical surprise
  gate is future work.
- Injected memory currently improves *recovery* (the agent consults what it knows after
  context makes it relevant); steering the *first* move is explicitly future work.
- There is no user-facing forget tool yet: auto-captured facts can be superseded and decay
  out of the index, but not user-deleted; a curation surface is future work.
- A persisted gist's leaf pointers are session-scoped (content handles do not survive the
  session); the gist text itself persists and stays searchable.
- Live-verified end-to-end on reference architecture A (DGX Spark GB10, Qwen3.6-27B on
  vLLM); other setups are covered by the hermetic suite only.

## [0.5.3] — 2026-07-03

(0.5.2 is intentionally skipped — that number is already publicly attached to the
in-progress hierarchical-memory milestone on the devnotes page.)

### Changed
- **The default subagent roster is now quarantined-or-read-only.** `data-analyst` and
  `frontend-designer` no longer ship in the default roster: both hold `bash_exec`
  (host-dangerous), which sat uneasily next to the harness's fenced-by-construction
  security story, and neither had bench coverage. A live quality battery (2026-07-03,
  receipts in the repo history of this entry) found `frontend-designer`'s first-run
  build task hangs against an undeclared Playwright dependency; `data-analyst` passed
  its battery cleanly and was demoted on security posture alone. Both are preserved as
  fully documented opt-in configs under `examples/agents/` — drop one into
  `~/.localharness/agents/` to restore it. The remaining defaults: `explore`
  (read-only), `web-researcher` (web-quarantined), `search-verifier` (blind verifier),
  `cruncher` (grant-fed reducer), plus your own YAML agents.
- The grant-target safety gate and its tests now exercise host-dangerous CONFIG
  children (yaml allowlists) rather than host-dangerous builtins — there are none left.

### Fixed
- `memory_search` no longer fails on hyphenated queries ("no such column: in") —
  FTS5 MATCH input is tokenized and quoted, so operator characters in real-world
  queries (`built-in`, `123456.XX`, `A/B`) are literal terms, never syntax.
- No-tool instant answers no longer terminate with a meta "I already provided the
  answer" summary. The act-guard and self-check prompts now state that only the
  latest reply is user-visible, and the self-check confirm path is a deterministic
  sentinel (`CONFIRMED`) whose summary selection walks back to the answer it
  confirmed — cheaper and loss-free versus asking the model to repeat itself.

## [0.5.1] — 2026-06-26

### Added
- **Number provenance for over-window document reading.** LocalHarness reads documents
  larger than the model's context window by fully reading every section and combining the
  notes — losslessly, on local hardware. As of 0.5.1, when that combine runs in multiple
  stages, every figure in the final answer is checked back against the verbatim per-section
  notes the model actually read, and any figure that doesn't trace back is surfaced. This
  keeps the numbers in an over-window answer anchored to their source — built for financial
  filings, contracts, and long reports, where a drifted figure is unacceptable.

  Verified by deterministic tests in both directions (through the real reduction path), an
  independent adversarial review, and a live run on a real 27B local model over a
  ~600k-character filing (0 of 24 figures flagged on a faithful answer; all 24 confirmed
  present in the notes). Surfaced as a warning, never a silent rewrite; engages on large
  multi-stage reductions; figure-matching is heuristic.

## [0.5.0] — 2026-06-25

### Added
- **Lossless, secured over-window context.** Cross-agent content grants (hand a child a
  handle, not re-inlined bytes) plus a "cruncher" subagent that reads an over-window
  document by handle and faithfully map-reduces it — every chunk fully read, nothing
  truncated — with structure-aware splitting and per-section context headers.
- A **capability floor**: untrusted-ingested web/tool content cannot co-reside with
  host-dangerous tools in the same agent (defense-in-depth above model refusal).
- Bench instrumentation for over-window eviction, plus a scored faithfulness scenario.
