"""What a user can see of the background lock outside the gate: the setting's description and the start options."""
import inspect

from localharness.cli import start_cmd
from localharness.config.models import ChannelsConfig


def test_remote_unattended_description_names_the_session_nobody_started():
    text = ChannelsConfig.model_fields["remote_unattended"].description
    assert "no person at a terminal started" in text
    assert "locked whatever this says" in text
    assert "stricter" in text


def test_start_has_no_option_to_pick_the_session_mode():
    names = set(inspect.signature(start_cmd.start_app).parameters)
    assert not {n for n in names if n in {"mode", "permission_mode", "permissions"} or n.endswith("_mode") and n != "channel_mode"}
