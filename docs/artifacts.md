# Exported files: getting what the agent made

A report the agent wrote is a path on the machine it runs on. On a phone or in a chat app that path opens nothing, and reading the whole file back into the conversation fills a small model's context window. localharness exports the file instead. The agent has one call for it, `export(path)`, and the tool's description tells the model to make it when you ask for a file or a report, and for no other file. localharness stores a copy of the file's own bytes, an artifact, and puts a short stub of it in the conversation.

## Where the file reaches you

| Front end | What you get |
|---|---|
| Terminal | one line, `artifact: <path of the stored copy>` |
| Phone ([the mobile channel](mobile.md)) | a download link for a text, CSV, or Markdown file; a picture shows in the chat |
| Discord ([the dispatch plugin](plugins/dispatch.md)) | the file, uploaded to the conversation that asked, else to you |
| An editor or bridge on ACP ([bridges](bridges.md)) | a resource link to the stored copy, on the call's result |

## What it takes

`export` takes .png, .jpg, .jpeg, .webp, .txt, .csv, and .md files of up to 64.0 MB inside the project folder. The copy does not change when the file does, so ask for a new export after an edit.

## What it refuses

localharness checks the file the path leads to, writes nothing when a check fails, and answers the model with one sentence that says why.

- **Not a regular file inside the project:** a missing file, a folder, a file outside the project folder, or one under the session's temporary folder (`$TMPDIR`). A session started in your home folder, or above it, has no project folder and can export nothing: start localharness inside a project folder.
- **Not a listed kind:** any other suffix, or a picture whose bytes are not the type its name says.
- **Larger than the limit above.**
- **A secret, or one of the harness's own files:** a file on the secret list, as written or as resolved; anything in a `.git`, `.localharness`, `.agents`, or config folder (for a file in this session's scratch folder, only the folders inside the scratch count); and a file whose text holds a value localharness masks as secret, or that it could not check.

## What the checks do not catch

localharness checks a picture's first bytes and takes a text, CSV, or Markdown file by its suffix, so a binary or packed file renamed to `.txt` passes. A copy or hard link of a secret file under another name passes the secret-list check, which leaves the masker as the one check on its text. The masker is accident prevention, not a boundary: a short, encoded, or split value, a value on a line without the name the secret file gives it, a secret in a file it never read (such as one git tracks unchanged), UTF-16 text with no byte-order mark, and whatever a picture or a packed file holds all pass ([what the masker reads](../SECURITY.md#what-ends-up-in-logs)).

## Who decides

An export is a tool call like any other and adds no prompt of its own: your request, whether the agent holds the tool, and the permission mode decide.

| Mode | `export` |
|---|---|
| `guarded` | asks; an "always" then covers every later file in this workspace |
| `auto` (the default), `trusted`, and `unattended`, a scheduled run in any of them included | runs unasked |
| `read-only` | refused |

An agent that has the global tools holds `export`. `tools.deny: [export]` in its file takes it away, in your file or a project's, and a project's file cannot give back what yours denies. A helper holds it only when its own agent file names it under `tools.add`, so a built-in helper never does.

## Where the copies are

localharness stores each copy under `artifacts/core/`: in the project's `.localharness/` when it has one, else in `~/.localharness/`. Each is named by its id and its kind's suffix, such as `art-20261231-120000-1a2b3c.csv`, and on Linux and macOS only your account can read it. A private session's copies are in its run folder and go with it. A picture a tool made is under `artifacts/<plugin>/`.

Apart from a private session's, localharness never deletes them: you delete them by hand. The agent's own write tools are refused there in every mode; a script it runs is not covered.
