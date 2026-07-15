---
name: vast-run
description: Use when you need to run a project's code or GPU workload on one or more rented vast.ai GPUs and collect the result data — provisions an instance, uploads the repo, runs a command, downloads results, and destroys the instance automatically (even on failure).
---

# vast.ai On-Demand GPU Runs

Run the current repository on a temporary vast.ai GPU, collect result data, and
destroy the instance automatically. The whole lifecycle is a single script,
[`vast_run.py`](vast_run.py) — prefer it over hand-typed `vastai` CLI commands:
it tears the instance down in a `finally` block, so you never get billed for a
forgotten instance even if the run errors out.

## What the script does

```
search offer → create instance → wait for SSH → rsync repo up →
run --command → rsync results back → destroy instance
```

- **Project-agnostic**: the remote dir is derived from the local directory's
  name (`/workspace/<name>`), so the same script works in any repo.
- Results land locally in `vast_results/<YYMMDD_HHMM>_<gpu>/`, so multiple GPUs
  never overwrite each other and you can tell which run is which.
- Duplicate runs append `_1`, `_2`, etc. to the directory name.
- Remote stdout/stderr is tee'd to `vast_results/command.log` on the instance
  and comes back with the download.
- **Spend cap**: every run is capped at a per-run USD budget (default **$1**,
  from `$VAST_MAX_COST_USD` or `--max-cost`). The workload is auto-stopped once
  GPU time would exceed the budget at the offer's hourly price, then results are
  still downloaded and the instance destroyed. Set `--max-cost 0` to disable.

## Batch everything into one launch

Each invocation rents, boots, rsyncs, and tears down a *fresh* instance. For a
small job the boot/teardown churn — not the compute — dominates the bill, and
big GPUs (B200, H100) bill by uptime. Iterating one experiment per launch is the
most common way to waste money. Make every launch the final one:

- **One program, all experiments.** Put every sweep / probe / variation you'll
  want into a single binary (or one `--command`) so one run emits all outputs.
  Need another experiment? Add it to the same program and do *one* more run — do
  not launch per experiment.
- **Decide all the data up front.** List the experiments before launching. If
  mid-analysis you realize you need another sweep, fold it into the existing
  program and relaunch once, rather than launching repeatedly.
- **Get the code right locally first.** You usually can't compile CUDA locally,
  so re-read the diff carefully — a one-line typo burns a whole rental. Keep the
  build first in `--command` (`make && ./run`) so a build error fails fast/cheap.

**Rule of thumb:** about to launch a second time for the same investigation?
Stop, list everything else you'll want, then launch once with all of it.

## Prerequisites (once)

The `vastai` Python SDK must be importable by whatever interpreter runs the
script. A bare `pip install vastai` assumes write access to the system Python
and typically fails with **`Permission denied`** on shared / managed machines.
Use [uv](https://docs.astral.sh/uv/) to create an isolated virtualenv instead:

```bash
# 1. Install uv (skip if `uv --version` already works)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Dedicated venv + SDK install (no root / no system packages touched)
uv venv ~/.claude/skills/vast-run/.venv
uv pip install --python ~/.claude/skills/vast-run/.venv/bin/python vastai

# 3. API key + SSH key
export VASTAI=...                      # or VAST_API_KEY, or ~/.config/vastai/vast_api_key
ssh-keygen -t ed25519                  # if you don't already have ~/.ssh/id_ed25519
```

The script registers your `~/.ssh/id_ed25519.pub` with vast.ai automatically.

**Always run the script with the venv's interpreter** so it can `import vastai`.
The examples below use `~/.claude/skills/vast-run/.venv/bin/python` directly; equivalently you can
`source ~/.claude/skills/vast-run/.venv/bin/activate` once and then use plain `python`.

## Run on one GPU

Always dry-run first (no `--yes` = just picks an offer, creates nothing):

```bash
~/.claude/skills/vast-run/.venv/bin/python ~/.claude/skills/vast-run/vast_run.py --gpu-name H100_NVL \
  --command 'make && ./my_kernel'        # dry run: shows the chosen offer

~/.claude/skills/vast-run/.venv/bin/python ~/.claude/skills/vast-run/vast_run.py --yes --gpu-name H100_NVL \
  --command 'make && ./my_kernel'        # --yes actually rents + runs + destroys
```

To fetch data back, have `--command` write files into the remote results dir
(`$PWD/vast_results` on the instance, which is what gets downloaded). E.g.:

```bash
--command 'make bench && ./bench > vast_results/bench.txt'
```

## Run across several GPUs (the common case)

`--gpu-name` is the only thing that changes; loop over it:

```bash
for GPU in B200 H100_NVL RTX_5090 RTX_4090; do
  ~/.claude/skills/vast-run/.venv/bin/python ~/.claude/skills/vast-run/vast_run.py --yes --gpu-name "$GPU" \
    --command 'make bench && ./bench > vast_results/bench.txt'
done
```

Each run produces its own `vast_results/<YYMMDD_HHMM>_<gpu>/` (with `_idx` suffix for duplicates).

## Useful flags

| Flag | Purpose |
|------|---------|
| `--gpu-name` | GPU to search: `B200`, `H100_NVL`, `RTX_5090`, `RTX_4090`, `A100_SXM4`, … |
| `--command` | What to run on the instance. **Default is just `nvidia-smi`** (smoke test). |
| `--image` | Docker image (default `nvidia/cuda:12.8.1-devel-ubuntu22.04`). |
| `--max-dph` | Price ceiling, $/hr (default 8.0). |
| `--max-cost` | Per-run total spend cap, USD (default `$VAST_MAX_COST_USD` or 1.0; `0` disables). |
| `--reliability` | Min host reliability (default 0.98); `--allow-unverified` to relax. |
| `--disk-gb` | Instance disk (default 80). |
| `--local-dir` | Directory to upload (default: current dir). |
| `--keep-instance` | Don't destroy afterward (debugging — remember to `vastai destroy` yourself). |
| `--no-upload` / `--no-download` | Skip the rsync up / down steps. |

Run `~/.claude/skills/vast-run/.venv/bin/python ~/.claude/skills/vast-run/vast_run.py --help` for the full list.

## If you only need to poke around manually

For a quick interactive look without the script, the raw CLI still works
(`vastai` is installed into the venv at `~/.claude/skills/vast-run/.venv/bin/vastai`):

```bash
~/.claude/skills/vast-run/.venv/bin/vastai search offers 'gpu_name=RTX_4090 num_gpus=1 verified=true rentable=true' -o 'dph+'
~/.claude/skills/vast-run/.venv/bin/vastai create instance OFFER_ID --image nvidia/cuda:12.4.0-devel-ubuntu22.04 --disk 20 --ssh --direct
~/.claude/skills/vast-run/.venv/bin/vastai ssh-url INSTANCE_ID          # connect, do your thing
~/.claude/skills/vast-run/.venv/bin/vastai destroy instance INSTANCE_ID # ALWAYS destroy when done — disk billing continues otherwise
```

`stop` only pauses GPU billing; disk charges continue. Use `destroy` when done.
