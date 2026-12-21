# LocalHarness 0.38.0 validation

Gate build: the release tree, which is 0.37.0 plus several schedules for one agent, each approved by itself;
`localharness plugins pair dispatch` and the dispatch page saying which parts of Discord were seen on a real server;
setup with nobody at the terminal (`init --plan`, `doctor --json`, `localharness runtime install llamacpp`,
`init --no-input --accept-offer`, `model --autostart on --yes` and `docs/unattended-setup.md`); `init` at a terminal no
longer offering a reference row to a machine whose GPU cannot hold it; the Mac mini reference row moved to llama.cpp;
and the version bump.

## Unit tests

The feature-relevant tests, in the release tree after the edits. Each group was its own pytest call.

| Group | Result |
| --- | --- |
| schedules: `test_schedule_keeper.py`, `test_session_autostart.py`, `test_schedule_loop.py`, `test_cron.py`, `test_config_models.py`, `test_registry_catalogue.py`, `integration/test_dispatch_schedule_e2e.py` (the list of entries, each approved by itself) | 410 passed |
| pairing: `test_discord_pairing.py`, `test_gate_own_cli.py`, `test_dispatch_plugin.py`, `test_plugin_step.py`, `test_plugins_cli.py`, `test_plugins_pass.py` (`plugins pair dispatch` and the plugin steps around it) | 946 passed |
| setup with nobody at the terminal: `test_init_plan.py`, `test_autosense_gpu.py`, `test_doctor_json.py`, `test_runtime_install_llamacpp.py`, `test_llamacpp_pin.py`, `test_init_accept_offer.py`, `test_model_autostart_yes.py` | 217 passed |
| the offer and the reference rows: `test_library_offer.py`, `test_refarch_rows.py` | 79 passed |
| the structural tests: `test_import_direction.py`, `test_autoresearch_cli_golden.py`, `test_runtime_structural.py` | 49 passed |
| the tests that pin a release and the docs: `test_docs_convergence.py`, `test_version_source.py`, `test_release_docs.py` | 206 passed |

The backdrop is the whole `tests/` directory on the release tree after the edits: 1 failed, 27,736 passed, 107 skipped,
4 xfailed. The one failure is `test_agent_cmd.py::test_agent_list_json_output`, which fails the same way on the
previous release's tree in this environment and is not in code this release touches.

## Live

- In a throwaway home on a Linux machine with an NVIDIA GPU, the built commands were run for real:
  - `init --plan` read the OS, the GPU, its memory and a server that was already answering, and exited 0.
  - `runtime install llamacpp` fetched the pinned b13368 build for CUDA 12.8 (two archives, 0.84 GB), matched both
    checksums, unpacked it and listed the GPU with `--list-devices`, exit 0. A second run fetched nothing, exit 0.
  - `doctor --json` printed one JSON document on stdout and exited 1 for the missing config.
  - `init --no-input --accept-offer` used the server that already answered and exited 0.
  - `model --autostart on --yes` refused with exit 2 because HOME was not the account's home, and wrote no unit.
- The pin: all nine archives of llama.cpp b13368 passed `gh attestation verify --repo ggml-org/llama.cpp`.

## Not run

- The model download of `init --accept-offer` and the arming of `model --autostart on --yes` on a real machine.
- The six-command script on a clean machine or in a container.
- The llama.cpp builds for macOS, AMD and arm64.
- Windows.
- A real Discord server: pairing, two scheduled messages from two entries, and the dispatch page's live checklist.
- A bench: no scenario was run to claim a number, and the sealed holdout was not opened.
- A real phone and Zed.
