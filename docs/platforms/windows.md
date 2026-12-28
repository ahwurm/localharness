# LocalHarness on Windows

LocalHarness is developed mainly on Linux. On Windows you can chat, run tasks and use a model server that you start
yourself. For anything this page lists as missing, use WSL and follow the [Linux guide](linux.md).

## Install

1. Install [uv](https://docs.astral.sh/uv/) and [Git for Windows](https://git-scm.com/downloads/win). The agent runs
   its commands in Git's bash.
2. Run `uv tool install localharness`. uv fetches a Python that fits if you have none.
3. Start a model server, such as Ollama, LM Studio or llama.cpp.
4. Run `localharness start`.

If something looks wrong, `localharness doctor` checks each part and says what to do.

## What is different on Windows

| Part | On Windows |
|---|---|
| Shell | The agent uses Git's bash. The harness looks at `LOCALHARNESS_BASH`, then `PATH`, then Git's usual folders, and skips WSL's own `bash.exe`. |
| Model servers | The harness uses one that you started. It cannot install, start or stop one. |
| Private sessions | Refused with `private sessions need POSIX file locks; use WSL on Windows.` |
| Autostart | Not available, because it needs systemd. |
| Browser plugin | Linux and macOS only. |
| GPU | Read through `nvidia-smi`. AMD cards are not detected. |
| Config and key files | As private as your user folder. On Linux and macOS the harness also makes them readable by you alone. |
| `cruncher_exec` (off by default) | Has a time limit but no memory limit. |
| Paths | Git's bash spells some folders its own way. See [Paths](#paths). |
| New line in the prompt | Type `\` and then Enter. [Shift+Enter](../terminal-keys.md) is not covered in a native Windows console. |
| `localharness update` | Finishes in the background, because Windows cannot replace a running program. |
| Saving pages and downloads | Not available. `web_fetch` with `save_to`, and saving a download, save nothing and say `the downloads folder cannot be written safely`. |
| Oversized MCP results | Not saved to a file. Nothing is saved. |
| Importing a running model server during `init` | Linux only, because it reads `/proc`. On Windows it finds nothing, so nothing is imported. |
| `serve` | Its unit body is Linux only. |
| Project records | Concurrent harness processes can lose an update. Unlike the four rows above, this does not refuse. |

## Paths

The permission gate and the file tools read these spellings as Git's bash reads them, except that a file tool's `~`
is your user folder:

- `/c/…`, `/C/…` and `/proc/cygdrive/c/…` mean drive C, in shell commands and in the file tools, also with `.`, `..`
  or a doubled slash in the path, as in `/./c/…` or `/tmp/../c/…`. Every other drive letter works the same way.
- `/tmp` means the Windows temp folder.
- In a shell command, `~` means Git's bash home. That is `HOME` when it is set, and your user folder (`USERPROFILE`)
  when it is not. The config-file rule, which guards the harness's own settings files, reads `$HOME` as that folder
  too; the other rules do not read a variable. In a file tool, `~` is always your user folder. When the two homes
  differ, the protected folders in your home, such as `.ssh`, are protected in both.

A path with a stream name (`notes.txt:name`, `notes.txt::$DATA`) or a device path (`\\?\C:\…`, `\\.\C:\…`, `//?/C:/…`,
`//./C:/…`) names a file by a route the gate does not read. The gate refuses a write or an edit to such a path in
every mode; read, glob, grep and load_document refuse it themselves. In a shell command, the gate asks about a word
with a device path, in auto too (unattended allows it, as it allows the plain path's ask). Where it refuses the plain
path, as in the config-file rule, it refuses a device path to a drive (`//?/C:/…`) as the path after the prefix, and
it reads a folder that `cd` or `pushd` changes into through a device path to a drive as the folder after the prefix,
so what the command does there is judged as in the plain folder. Git's bash itself makes no stream: a `:` in a name it
writes is an ordinary character. Other programs, such as PowerShell, cmd or an interpreter, can still write to a
stream or a device path: those run code, and the gate does not read what code does.

These are not translated, so the gate may judge a different file from the one Git's bash or Windows opens:

- Git's bash's other folders, such as `/etc`, `/usr` and `/home`. The gate reads them as folders at the root of the
  current drive, not as the folders inside the Git install.
- `/cygdrive/…` and `/mnt/…`. In Git's bash they name folders inside the Git install, not drives.
- Administrative shares such as `//localhost/c$/…`, also when written through a device prefix as
  `//?/UNC/localhost/c$/…`. The gate does not read one as the drive it names (`C:/…`).
- Short 8.3 names such as `PROGRA~1`, and a name that ends in a dot or a space.
- An empty `HOME`. Git's bash then uses another folder, while the gate uses your user folder.

## What to test in an update

CI runs the test suite on Windows, on Python 3.14, for every change. `tests/known_failures/win32.txt` is an inventory, not a place for new failures:
what failed when testing on Windows began on 28 December 2026, 87 files that cannot be imported and 1,374 tests. No other failure is allowed. Anyone may delete a line whose test now passes; nobody adds lines. The lists exist only to be emptied, and the list files and the hook are removed when they are. Check by hand what a runner lacks, and
especially a real console, a real model and a real upgrade. Use PowerShell, not Git Bash, on a machine with a model server running.

A security triage of the 1,461 entries found 555 that might test a protection, and 17 of those do not. Of the other 538:
291 fail because the test assumes Linux (shell path spelling, FIFOs, user ids, encodings, the console), and the product does
the right thing. 216 test features that exist only on Linux or macOS and are refused or absent on Windows. 25 cover protections
that are weaker on Windows than on Linux and are being worked on. 5 are fixed by a pending change to how the gate reads Git Bash paths.
1 is undetermined. The other 906 entries (model-server launch and units, autostart, init and import, procfs, help-text drift,
CRLF and encoding output) were not triaged line by line.

| Do this | It should | This broke before |
|---|---|---|
| Install the new build and run `localharness --version` | Print the version, with no traceback | 0.38.0 to 0.41.0 (#182) |
| Run `localharness start` in a new empty folder, say hello, then `/exit` | Answer, then return to the prompt | 0.27.0 to 0.27.2 |
| Run `localharness run "create hello.txt containing hi"`, then `echo $LASTEXITCODE` | Create the file and print `0` | Before 0.35.0 |
| Press Ctrl-C while it answers, and again while it runs `sleep 60` | Stop and take your next message, with no `sleep.exe` or `bash.exe` left in Task Manager | Before 0.13.1 |
| Exit, then look in Task Manager | Leave no `python.exe` of the session behind | 0.41.0 and earlier (#183) |
| Ask it to run `mkdir -p a/b && ls` | List `a`. PowerShell has no Unix tools on its path, so this shows that the harness found Git's | Before 0.13.1 |
| Ask it to change one word in a file with Windows line endings, then run `git diff` | Show one changed line | Task notes, before 0.27.3 |
| Run `localharness doctor` in `cmd.exe` | Print its report without a `UnicodeEncodeError` | Before 0.9.8 |
| Run `localharness update` from the previous release, wait a minute, then `localharness --version` | Print the new version | Before 0.13.1 |

The Ctrl-C check matters most: no automated test presses it in a real Windows console.

## Reporting a problem

Please [open an issue](https://github.com/ahwurm/localharness/issues/new/choose) when something works on Linux and not
on Windows. Include your Windows version, the terminal you used and the output of `localharness doctor`.
