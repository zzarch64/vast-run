# vast-run

A [Claude Code](https://claude.com/claude-code) skill that runs a project's code
or GPU workload on one or more rented [vast.ai](https://vast.ai) GPUs and
collects the result data — provisioning an instance, uploading the repo, running
a command, downloading results, and **destroying the instance automatically**
(even on failure), with a per-run spend cap.

## Contents

- [`SKILL.md`](SKILL.md) — the skill definition Claude Code loads (usage, flags, examples).
- [`vast_run.py`](vast_run.py) — the standalone lifecycle script. Project-agnostic;
  works in any repo. Run `~/.claude/skills/vast-run/.venv/bin/python vast_run.py --help` for all options.

## Install

Clone (or symlink) into your Claude Code skills directory:

```bash
git clone <this-repo> ~/.claude/skills/vast-run
```

The skill activates automatically when a task involves running code on vast.ai GPUs.

## Standalone use

The script works on its own, without Claude. It needs the `vastai` Python SDK;
`pip install vastai` fails with *Permission denied* on managed machines, so use
[uv](https://docs.astral.sh/uv/) to create an isolated venv:

```bash
# one-time setup
curl -LsSf https://astral.sh/uv/install.sh | sh        # install uv (skip if already present)
uv venv ~/.claude/skills/vast-run/.venv                                   # create a dedicated virtualenv
uv pip install --python ~/.claude/skills/vast-run/.venv/bin/python vastai # install the SDK into it
export VASTAI=...                                       # your vast.ai API key (or VAST_API_KEY)

# dry run (picks an offer, creates nothing)
~/.claude/skills/vast-run/.venv/bin/python vast_run.py --gpu-name H100_NVL --command 'make && ./bench > vast_results/bench.txt'

# actually rent + run + download + destroy
~/.claude/skills/vast-run/.venv/bin/python vast_run.py --yes --gpu-name H100_NVL --command 'make && ./bench > vast_results/bench.txt'
```

Every run is capped at a per-run USD budget (default **$1**, via
`$VAST_MAX_COST_USD` or `--max-cost`). See [`SKILL.md`](SKILL.md) for details.
