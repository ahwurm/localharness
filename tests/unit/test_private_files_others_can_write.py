"""`others_can_write`: whether another account can write a path, from its mode, its group and its ACL."""
from __future__ import annotations

import errno
import os
from types import SimpleNamespace

import pytest

from localharness.core import private_files
from localharness.core.private_files import others_can_write

ME = os.geteuid()
ACCESS, DEFAULT = "system.posix_acl_access", "system.posix_acl_default"


@pytest.fixture
def accounts(monkeypatch):
    def set_up(members=(), primary=()):
        monkeypatch.setattr(private_files.grp, "getgrgid", lambda gid: SimpleNamespace(gr_mem=["me", *members]))
        monkeypatch.setattr(private_files.pwd, "getpwall", lambda: [
            SimpleNamespace(pw_name="me", pw_uid=ME, pw_gid=os.getegid()),
            *(SimpleNamespace(pw_name=n, pw_uid=ME + 1 + i, pw_gid=os.getegid()) for i, n in enumerate(primary))])
    set_up()
    monkeypatch.setattr(os, "listxattr", lambda path, follow_symlinks=True: [], raising=False)
    return set_up


def _made(tmp_path, mode, directory=False):
    path = tmp_path / "x"
    path.mkdir() if directory else path.touch()
    path.chmod(mode)
    return path, os.lstat(path)


def test_a_group_writable_path_whose_group_only_the_owner_is_in_is_not_open_to_others(tmp_path, accounts):
    path, st = _made(tmp_path, 0o775)
    assert not others_can_write(path, st)


def test_a_path_nobody_but_the_owner_can_write_is_not_open_to_others(tmp_path, accounts):
    path, st = _made(tmp_path, 0o755)
    assert not others_can_write(path, st)


def test_a_world_writable_path_is_open_to_others(tmp_path, accounts):
    path, st = _made(tmp_path, 0o757)
    assert others_can_write(path, st)


def test_a_group_writable_path_whose_group_holds_another_member_is_open_to_others(tmp_path, accounts):
    accounts(members=("bob",))
    path, st = _made(tmp_path, 0o775)
    assert others_can_write(path, st)


def test_a_group_writable_path_whose_group_is_another_accounts_primary_group_is_open_to_others(tmp_path, accounts):
    accounts(primary=("bob",))
    path, st = _made(tmp_path, 0o775)
    assert others_can_write(path, st)


def test_a_group_writable_path_whose_group_cannot_be_looked_up_is_open_to_others(tmp_path, accounts, monkeypatch):
    def missing(gid):
        raise KeyError(gid)
    monkeypatch.setattr(private_files.grp, "getgrgid", missing)
    path, st = _made(tmp_path, 0o775)
    assert others_can_write(path, st)


@pytest.mark.parametrize("names, directory, open_", [
    ([ACCESS], False, True), ([ACCESS], True, True), ([DEFAULT], True, True), ([DEFAULT], False, False),
    (["user.note"], True, False)])
def test_an_acl_entry_opens_a_group_writable_path_to_others(tmp_path, accounts, monkeypatch, names, directory, open_):
    seen = []
    monkeypatch.setattr(os, "listxattr", lambda path, follow_symlinks=True: seen.append(follow_symlinks) or names, raising=False)
    path, st = _made(tmp_path, 0o775, directory)
    assert others_can_write(path, st) is open_
    assert seen == [False]


@pytest.mark.parametrize("code, open_", [(errno.ENOTSUP, False), (errno.EOPNOTSUPP, False), (errno.EIO, True)])
def test_an_unsupported_acl_read_means_no_acl_and_any_other_failure_means_open(tmp_path, accounts, monkeypatch, code, open_):
    def fail(path, follow_symlinks=True):
        raise OSError(code, "no")
    monkeypatch.setattr(os, "listxattr", fail, raising=False)
    path, st = _made(tmp_path, 0o775)
    assert others_can_write(path, st) is open_


def test_a_path_without_group_write_is_not_read_for_an_acl(tmp_path, accounts, monkeypatch):
    def boom(path, follow_symlinks=True):
        raise AssertionError("read the ACL of a path with no group write bit")
    monkeypatch.setattr(os, "listxattr", boom, raising=False)
    path, st = _made(tmp_path, 0o755)
    assert not others_can_write(path, st)


def test_a_platform_that_cannot_list_xattrs_cannot_clear_a_group_writable_path(tmp_path, accounts, monkeypatch):
    monkeypatch.delattr(os, "listxattr", raising=False)
    path, st = _made(tmp_path, 0o775)
    assert others_can_write(path, st)


def test_where_accounts_cannot_be_read_a_group_writable_path_is_open_and_a_closed_one_is_not(tmp_path, accounts, monkeypatch):
    monkeypatch.setattr(private_files, "grp", None)
    path, st = _made(tmp_path, 0o775)
    assert others_can_write(path, st)
    path.chmod(0o755)
    assert not others_can_write(path, os.lstat(path))


def test_a_linked_folder_is_judged_by_its_target_for_mode_and_acl_alike(tmp_path, accounts, monkeypatch):
    from localharness.core.run_folder import _shared
    seen = []
    monkeypatch.setattr(os, "listxattr", lambda path, follow_symlinks=True: seen.append(str(path)) or [ACCESS], raising=False)
    target = tmp_path / "t"
    target.mkdir()
    target.chmod(0o775)
    link = tmp_path / "l"
    link.symlink_to(target)
    assert _shared(link) and seen == [str(target)]
