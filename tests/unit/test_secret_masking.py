"""Secret masking: grammars, the 8-character floor, and where a value is masked."""
from __future__ import annotations

import json
import os
import time

import pytest

from localharness.core.artifacts import WRITTEN_STUB_PREFIX, stub_head
from localharness.core.masking import MIN_VALUE_CHARS, Masker, exempt, parse
from localharness.tools.base import ToolResult

KEY = "sk-live-abcdef123456"


def masker(text: str, path: str = ".env", names=lambda tool, arguments: ()) -> Masker:
    m = Masker(names)
    m.add_file(path, text)
    return m


def test_an_assignment_with_equals_is_a_pair():
    assert parse(f"API_KEY={KEY}\n") == (("API_KEY", KEY),)


def test_export_and_quotes_are_peeled_off_the_value():
    assert parse(f'export TOKEN="{KEY}"\nOTHER=\'{KEY}x\'\n') == (("TOKEN", KEY), ("OTHER", KEY + "x"))


def test_a_quoted_value_runs_across_lines_to_its_closing_quote():
    body = "line-one-of-secret\nline-two-of-secret"
    assert parse(f'CERT="{body}"\nNEXT=short\n') == (("CERT", body),)


def test_a_commented_out_key_is_still_a_key():
    assert parse(f"# OLD_KEY={KEY}\n; OTHER_KEY: {KEY}x\n") == (("OLD_KEY", KEY), ("OTHER_KEY", KEY + "x"))


def test_an_ini_file_yields_its_keys_and_not_its_sections():
    assert parse(f"[default]\naws_secret_access_key = {KEY}\nregion = us-east-1\n") == (
        ("aws_secret_access_key", KEY), ("region", "us-east-1"))


def test_nested_yaml_lines_are_pairs_whatever_the_indentation():
    assert parse(f"db:\n    auth:\n        password: {KEY}\n") == (("password", KEY),)


def test_a_docker_style_json_file_yields_each_string_leaf_under_its_key():
    doc = {"auths": {"https://index.docker.io/v1/": {"auth": "dXNlcjpwYXNzd29yZA=="}}, "n": 3}
    assert ("auth", "dXNlcjpwYXNzd29yZA==") in parse(json.dumps(doc, indent=2))


def test_a_git_credentials_line_is_a_pair_named_by_its_host():
    assert parse("https://alice:hunter2hunter2@github.com\n") == (("github.com", "hunter2hunter2"),)


def test_a_userinfo_without_a_password_is_the_whole_pair_value():
    assert parse("https://ghp_abcdefghijkl@github.com\n") == (("github.com", "ghp_abcdefghijkl"),)


def test_a_database_url_masks_the_password_and_keeps_the_host():
    m = masker("DATABASE_URL=postgres://app:p4ssw0rd-long@db.example.com:5432/app\n")
    assert m.text("DATABASE_URL=postgres://app:p4ssw0rd-long@db.example.com:5432/app") == (
        "DATABASE_URL=postgres://app:[masked DATABASE_URL, 13 chars]@db.example.com:5432/app")


def test_a_seven_character_value_is_shown_and_an_eight_character_one_is_masked():
    m = masker("SHORT=1234567\nLONGER=12345678\n")
    assert m.text("SHORT=1234567 LONGER=12345678") == "SHORT=1234567 LONGER=[masked LONGER, 8 chars]"


def test_a_read_style_numbered_line_is_masked():
    assert masker(f"NAME={KEY}").text(f"12\tNAME={KEY}") == "12\tNAME=[masked NAME, 20 chars]"


def test_a_grep_style_line_is_masked():
    assert masker(f"NAME={KEY}").text(f"./.env:NAME={KEY}") == "./.env:NAME=[masked NAME, 20 chars]"


def test_a_printenv_style_line_is_masked():
    assert masker(f"NAME={KEY}").text(f"HOME=/root\nNAME={KEY}\nPATH=/bin") == (
        "HOME=/root\nNAME=[masked NAME, 20 chars]\nPATH=/bin")


def test_a_json_style_line_is_masked():
    assert masker(f"NAME={KEY}").text(f'{{"NAME": "{KEY}"}}') == '{"NAME": "[masked NAME, 20 chars]"}'


def test_a_multi_line_value_is_masked_whole_from_its_name_line():
    body = "line-one-of-secret\nline-two-of-secret"
    m = masker(f'CERT="{body}"\n')
    assert m.text(f'CERT="{body}"\nafter') == f'CERT="[masked CERT, {len(body)} chars]"\nafter'


def test_a_bare_value_in_unrelated_text_is_shown():
    assert masker("REGION=us-east-1\n").text("deploying to us-east-1 now") == "deploying to us-east-1 now"


def test_the_same_bare_value_is_masked_when_the_call_names_its_file():
    m = masker("REGION=us-east-1\n", names=lambda tool, arguments: [".env"])
    out = m.result("bash_exec", {}, ToolResult(output="us-east-1", error="failed: us-east-1"))
    assert (out.output, out.error) == ("[masked REGION, 9 chars]", "failed: [masked REGION, 9 chars]")


def test_a_call_that_names_a_folder_masks_the_files_inside_it():
    m = masker("REGION=us-east-1\n", path="/w/cfg/.env", names=lambda tool, arguments: ["/w/cfg/"])
    assert m.result("bash_exec", {}, ToolResult(output="us-east-1")).output == "[masked REGION, 9 chars]"


def test_a_call_that_names_another_file_leaves_the_value_alone():
    m = masker("REGION=us-east-1\n", names=lambda tool, arguments: ["other"])
    assert m.result("bash_exec", {}, ToolResult(output="us-east-1")).output == "us-east-1"


def test_a_result_with_nothing_to_mask_is_returned_as_it_came():
    r = ToolResult(output="plain")
    assert masker("A=12345678\n").result("read", {}, r) is r


def test_a_pem_block_in_arbitrary_text_keeps_its_armor_lines():
    pem = "-----BEGIN RSA PRIVATE " "KEY-----\nAAAA\nBBBB\nCCCC\n-----END RSA PRIVATE " "KEY-----"
    assert Masker().text(f"before\n{pem}\nafter") == (
        "before\n-----BEGIN RSA PRIVATE " "KEY-----\n[masked, 3 lines]\n-----END RSA PRIVATE " "KEY-----\nafter")


def test_config_secrets_are_masked_anywhere():
    m = Masker()
    m.add_config(["cfg-secret-value"])
    assert "cfg-secret-value" not in m.text("x cfg-secret-value y")


def test_the_longest_value_goes_first_when_one_contains_another():
    m = masker(f"SHORT={KEY}\nLONG={KEY}-extra\n")
    out = m.text(f"SHORT={KEY} LONG={KEY}-extra")
    assert out == "SHORT=[masked SHORT, 20 chars] LONG=[masked LONG, 26 chars]"


def test_names_with_regex_metacharacters_match_literally():
    m = masker(json.dumps({"a.b+c(x)": KEY}))
    assert m.text(f"a.b+c(x)={KEY}") == "a.b+c(x)=[masked a.b+c(x), 20 chars]"
    assert m.text(f"aXb+c(x)={KEY}") == f"aXb+c(x)={KEY}"


def test_a_name_inside_a_longer_word_does_not_trigger_masking():
    assert masker(f"KEY={KEY}\n").text(f"MY_KEY={KEY}") == f"MY_KEY={KEY}"


def test_repr_shows_a_count_and_no_parsed_text():
    m = masker(f"API_KEY={KEY}\n")
    assert repr(m) == "Masker(1 pairs)" and KEY not in repr(m) and "API_KEY" not in repr(m)


def test_masking_masked_text_changes_nothing():
    pem = "-----BEGIN PRIVATE " "KEY-----\nAAAA\nBBBB\n-----END PRIVATE " "KEY-----"
    m = masker(f"NAME={KEY}\nDATABASE_URL=postgres://u:p4ssw0rd-long@h.example.com/d\n")
    m.add_config(["cfg-secret-value"])
    once = m.text(f"NAME={KEY}\n{pem}\ncfg-secret-value postgres://u:p4ssw0rd-long@h.example.com/d")
    assert m.text(once) == once


def test_fifty_thousand_characters_with_three_hundred_pairs_mask_quickly():
    m = masker("\n".join(f"NAME_{i}=value{i:04d}abcdef" for i in range(300)))
    text = "\n".join(f"NAME_{i % 300}=value{i % 300:04d}abcdef plus filler words" for i in range(1300))
    assert len(text) > 50_000
    start = time.perf_counter()
    out = m.text(text)
    took = time.perf_counter() - start
    print(f"masked {len(text)} chars, 300 pairs, in {took:.4f}s")
    assert took < 1.0 and "value0001abcdef" not in out


def test_arguments_holding_the_mask_of_a_held_pair_are_recognised():
    m = masker(f"NAME={KEY}\n")
    assert m.holds_mask({"command": "echo [masked NAME, 20 chars]"})
    assert not m.holds_mask({"command": "echo $NAME"})


def test_text_that_merely_mentions_the_mask_format_is_not_a_held_mask():
    m = masker(f"NAME={KEY}\n")
    assert not m.holds_mask({"content": "a mask reads [masked OTHER, 20 chars] or [masked NAME, 5 chars]"})
    assert not Masker().holds_mask({"content": "[masked NAME, 20 chars]"})


def test_a_url_value_masks_its_password_and_path_and_keeps_scheme_and_host():
    hook = "https://hooks.example.com/services/T000/B000/XXXXXXXXXXXX"
    m = masker(f"WEBHOOK={hook}\n")
    assert m.text(f"WEBHOOK={hook}") == "WEBHOOK=https://hooks.example.com[masked WEBHOOK, 32 chars]"


def test_a_url_with_a_short_path_masks_nothing():
    assert parse("API_URL=https://api.example.com/v1\n") == ()


def test_a_name_may_carry_slashes_dots_and_a_colon_so_an_npmrc_line_parses():
    line = f"//registry.npmjs.org/:_authToken={KEY}\n"
    assert parse(line) == (("//registry.npmjs.org/:_authToken", KEY),)


def test_a_tracked_unchanged_file_is_exempt_and_a_changed_one_is_not():
    assert exempt(".env.example", {".env.example"}, set())
    assert not exempt(".env.example", {".env.example"}, {".env.example"})
    assert not exempt(".env", {".env.example"}, set())


def test_a_deeply_nested_json_file_adds_nothing_and_does_not_raise():
    assert parse("[" * 1500 + "]" * 1500) == ()


def test_crlf_line_endings_stay_out_of_the_value():
    assert parse(f"A_KEY={KEY}\r\nB_KEY={KEY}x\r\n") == (("A_KEY", KEY), ("B_KEY", KEY + "x"))


def test_an_inline_comment_is_not_part_of_the_value():
    assert parse(f"A_KEY={KEY} # note\nB_KEY={KEY}\t# note\nC_KEY=\"{KEY}\" # c\n") == (
        ("A_KEY", KEY), ("B_KEY", KEY), ("C_KEY", KEY))


def test_a_hash_with_no_space_before_it_stays_in_the_value():
    assert parse(f"A_KEY={KEY}#frag\n") == (("A_KEY", KEY + "#frag"),)


def test_a_byte_order_mark_is_not_part_of_the_first_name():
    assert parse(f"﻿A_KEY={KEY}\n") == (("A_KEY", KEY),)


def test_many_begin_lines_with_no_end_mask_in_linear_time():
    text = "-----BEGIN PRIVATE " "KEY-----\n" * 12_000
    start = time.perf_counter()
    assert Masker().text(text) == text
    assert time.perf_counter() - start < 0.3


def test_one_body_line_of_a_private_key_is_masked_wherever_it_appears():
    line = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"
    m = masker(f"-----BEGIN RSA PRIVATE " f"KEY-----\n{line}\nshort\n-----END RSA PRIVATE " f"KEY-----\n", "key.pem")
    assert m.text(f"grep: {line}") == "grep: [masked RSA PRIVATE " f"KEY, 32 chars]"
    assert m.holds_mask({"command": "echo [masked RSA PRIVATE " "KEY, 32 chars]"})


def test_a_masker_that_fails_on_its_check_vetoes_the_call():
    from localharness.tools.base import ToolVetoed
    from localharness.tools.registry import ToolRegistry

    class Broken(Masker):
        def holds_mask(self, arguments):
            raise RuntimeError

    r = ToolRegistry()
    r.set_masker(Broken())
    for tool in ("edit", "write", "bash_exec", "python_exec"):
        with pytest.raises(ToolVetoed):
            r._pre_hooks[0](name=tool, arguments={})


def test_the_written_mask_check_covers_python_exec():
    from localharness.tools.base import ToolVetoed
    from localharness.tools.registry import ToolRegistry

    r = ToolRegistry()
    r.set_masker(masker(f"NAME={KEY}\n"))
    with pytest.raises(ToolVetoed):
        r._pre_hooks[0](name="python_exec", arguments={"code": "print('[masked NAME, 20 chars]')"})


def test_a_text_the_masker_cannot_check_is_withheld_not_passed_through(monkeypatch):
    from localharness.core import masking

    masker = masking.Masker()
    monkeypatch.setattr(masking, "_pem", lambda s: 1 / 0)
    assert masker.text("A_KEY=supersecretvalue") == masking.UNCHECKED


NEW_KEY = "sk-live-zyxwvu654321"


def _held(tmp_path, *names: str):
    """A masker holding each file, and the list of the files it reads from here on."""
    reads: list[str] = []

    def read(path: str) -> str | None:
        reads.append(path)
        with open(path) as fh:
            return fh.read()

    m, paths = Masker(names=lambda tool, arguments: [], read=read), [tmp_path / name for name in names]
    for path in paths:
        path.write_text(f"API_KEY={KEY}\n")
        m.add_file(str(path), path.read_text())
    return m, paths, reads


def _rewrite(path, text: str) -> None:
    path.write_text(text)
    later = os.stat(path).st_mtime + 5
    os.utime(path, (later, later))


def test_a_refresh_reads_again_only_the_held_files_that_changed(tmp_path):
    m, (changed, same), reads = _held(tmp_path, "one.env", "two.env")
    _rewrite(changed, f"API_KEY={NEW_KEY}\n")
    assert NEW_KEY in m.text(f"API_KEY={NEW_KEY}")
    m.refresh()
    assert reads == [str(changed)]
    assert m.text(f"API_KEY={NEW_KEY}") == "API_KEY=[masked API_KEY, 20 chars]"
    m.refresh()
    assert reads == [str(changed)]


@pytest.mark.parametrize("gone", [True, False])
def test_a_held_file_that_cannot_be_read_again_keeps_its_old_values(tmp_path, gone):
    m, (path,), _ = _held(tmp_path, "one.env")
    _rewrite(path, f"API_KEY={NEW_KEY}\n")
    m._read = lambda path: None
    if gone:
        path.unlink()
    m.refresh()
    assert m.text(f"API_KEY={KEY}") == "API_KEY=[masked API_KEY, 20 chars]"


def test_a_tool_result_still_picks_up_a_rewritten_file(tmp_path):
    m, (changed,), _ = _held(tmp_path, "one.env")
    _rewrite(changed, f"API_KEY={NEW_KEY}\n")
    assert m.result("bash_exec", {}, ToolResult(output=f"API_KEY={NEW_KEY}")).output == "API_KEY=[masked API_KEY, 20 chars]"


def test_a_floor_leaves_a_short_config_secret_and_nothing_else():
    m = masker(f"API_KEY={KEY}\n")
    m.add_config(["ollama", "eightchr"])
    said = f"ollama eightchr API_KEY={KEY}"
    assert m.text(said) == "********** ********** API_KEY=[masked API_KEY, 20 chars]"
    assert m.text(said, MIN_VALUE_CHARS) == "ollama ********** API_KEY=[masked API_KEY, 20 chars]"


COPIED_LINE = stub_head(prefix=WRITTEN_STUB_PREFIX, what="write /tmp/report.md", tokens=6000, handle="4c1d77ab02e9")[0]
COPIED = f"{COPIED_LINE}\ntext/markdown · 24166 bytes"


async def _asked(tool: str, arguments: dict, plugin: str | None = None):
    """(the result, whether the tool ran) of one call of a tool that takes those arguments."""
    from localharness.config.models import AgentConfig
    from localharness.tools.base import Tool, ToolSchema
    from localharness.tools.registry import ToolRegistry

    ran = []

    class Takes(Tool):
        def info(self):
            kinds = {str: "string", list: "array", dict: "object"}
            return ToolSchema(name=tool, description="d", host="safe", ingest="none", parameters={
                "type": "object", "properties": {k: {"type": kinds[type(v)]} for k, v in arguments.items()}})

        async def _execute(self, **given):
            ran.append(given)
            return self.ok("ran")

    registry = ToolRegistry()
    registry.set_masker(Masker())
    await registry.register(Takes(), scope="global", source_plugin=plugin)
    return await registry.dispatch(tool, arguments, "root", "", AgentConfig(name="root", role="r").tools), ran


@pytest.mark.parametrize("tool,arguments,plugin", [
    ("write", {"path": "/tmp/report.md", "content": COPIED}, None),
    ("bash_exec", {"command": f"cat > /tmp/report.md <<'E'\n{COPIED}\nE"}, None),
    ("many_edits", {"edits": [{"new": "a"}, {"new": COPIED}]}, None),
    ("many_edits", {"edits": [{"at": {"lines": [f"  > {COPIED_LINE} <"]}}]}, None),
    ("edit", {"path": "/tmp/notes.md", "old_string": COPIED_LINE, "new_string": "gone"}, None),
    ("post_note", {"text": COPIED_LINE}, "notes"),
], ids=["write", "shell", "nested", "nested-deeper-inside-a-line", "text-to-replace", "a-plugins-tool"])
async def test_a_written_stub_copied_into_any_tools_argument_is_refused(tool, arguments, plugin):
    result, ran = await _asked(tool, arguments, plugin)
    assert not result.success and not ran and result.error == (
        "That is the stub of a body already written, not the body. Do not write it again: read the file, "
        "or call tool_result_get for the body.")


@pytest.mark.parametrize("text", [
    "written body evicted", "The prefix is `[written body evicted`.", "[tool result evicted — read a.md — ~10 tokens]"])
async def test_text_that_only_names_a_written_stub_passes(text):
    result, ran = await _asked("write", {"path": "/tmp/notes.md", "content": text})
    assert result.success and ran


@pytest.mark.parametrize("tool,arguments", [
    ("grep", {"pattern": f"{WRITTEN_STUB_PREFIX} — ", "path": "/tmp"}),
    ("write", {"path": "/tmp/notes.md", "content": f"A stub starts with `{WRITTEN_STUB_PREFIX} — `."}),
    ("edit", {"path": "/tmp/notes.md", "old_string": COPIED_LINE[:-1], "new_string": COPIED_LINE[1:]}),
    ("write", {"path": "/tmp/notes.md", "content": COPIED_LINE.replace(" — ~", "\n — ~")}),
    ("many_edits", {"edits": [{"new": COPIED_LINE[:60]}, {"new": COPIED_LINE[60:]}]}),
    ("write", {"path": "/tmp/notes.md", "content": COPIED_LINE.replace("4c1d77ab02e9", "<handle>")}),
], ids=["a-search-for-the-prefix", "a-sentence-that-quotes-it", "part-of-the-line", "over-two-lines", "over-two-arguments",
        "no-handle"])
async def test_a_part_of_a_written_stubs_first_line_passes(tool, arguments):
    result, ran = await _asked(tool, arguments)
    assert result.success and ran
