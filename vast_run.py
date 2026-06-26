#!/usr/bin/env python3
"""Run the current repository on a temporary Vast.ai GPU instance.

Lifecycle: search an offer -> create instance -> wait for SSH ->
rsync the project up -> run a command -> rsync results back -> destroy.
The instance is destroyed in a finally block, so it is torn down even
if the run fails (use --keep-instance to opt out).

Project-agnostic: the remote work directory and result directory are
derived from the uploaded local directory's name, so the same script
works in any repo. Override the command with --command.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu22.04"
DEFAULT_EXCLUDES = (".git", ".venv", "__pycache__", "*.exe", "*.o", "*.ptx", "vast_results")
DEFAULT_API_KEY_FILE = Path("~/.config/vastai/vast_api_key")
BAD_STATUSES = {"exited", "unknown", "offline", "stopped"}

# Harmless default that just proves the GPU + pipeline work. Pass your own
# build/run command with --command for real workloads.
DEFAULT_REMOTE_COMMAND = "nvidia-smi"

# Per-run spend cap in USD. The workload is auto-stopped once the elapsed GPU
# time would exceed this budget at the offer's hourly price. Overridable via
# --max-cost; 0 disables the cap.
DEFAULT_MAX_COST_USD = 1.0
MAX_COST_ENV_VAR = "VAST_MAX_COST_USD"


@dataclass(frozen=True)
class SshTarget:
    host: str
    port: int
    user: str = "root"

    @property
    def destination(self) -> str:
        return f"{self.user}@{self.host}"


def read_api_key(env: Mapping[str, str] | None = None) -> str:
    values = env if env is not None else os.environ
    api_key = values.get("VAST_API_KEY") or values.get("VASTAI")
    if not api_key:
        key_path = DEFAULT_API_KEY_FILE.expanduser()
        if key_path.exists():
            api_key = key_path.read_text(encoding="utf-8").strip()
    if not api_key:
        raise SystemExit(
            "Missing Vast.ai API key. Set VAST_API_KEY/VASTAI or create "
            f"{DEFAULT_API_KEY_FILE}."
        )
    return api_key


def load_vast_client(api_key: str) -> Any:
    try:
        from vastai import VastAI
    except ImportError as exc:
        raise SystemExit(
            "Missing Vast.ai SDK. Install it with: python -m pip install vastai"
        ) from exc

    return VastAI(api_key=api_key, raw=True, quiet=True)


def cli_gpu_name(gpu_name: str) -> str:
    return gpu_name.strip().replace(" ", "_")


def build_search_query(
    *,
    gpu_name: str,
    num_gpus: int,
    reliability: float | None,
    max_dph: float | None,
    verified: bool,
    min_direct_ports: int,
) -> str:
    parts = [
        f"gpu_name={cli_gpu_name(gpu_name)}",
        f"num_gpus={num_gpus}",
        "rentable=True",
    ]
    if verified:
        parts.append("verified=True")
    if min_direct_ports > 0:
        parts.append(f"direct_port_count>={min_direct_ports}")
    if reliability is not None:
        parts.append(f"reliability>={reliability:g}")
    if max_dph is not None:
        parts.append(f"dph<={max_dph:g}")
    return " ".join(parts)


def parse_result(result: Any) -> Any:
    if not isinstance(result, str):
        return result

    text = result.strip()
    if not text:
        return text

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return text


def normalize_offers(result: Any) -> list[dict[str, Any]]:
    data = parse_result(result)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("offers", "bundles", "results", "data"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    return []


def choose_offer(offers: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not offers:
        raise RuntimeError("No Vast.ai offers matched the requested filters.")
    first = offers[0]
    if not isinstance(first, dict) or "id" not in first:
        raise RuntimeError(f"Unexpected Vast.ai offer shape: {first!r}")
    return first


def normalize_instance(result: Any) -> dict[str, Any]:
    data = parse_result(result)
    if isinstance(data, dict):
        if "actual_status" in data or "ssh_host" in data:
            return data
        instances = data.get("instances")
        if isinstance(instances, dict):
            return instances
        if isinstance(instances, list) and instances:
            first = instances[0]
            if isinstance(first, dict):
                return first
        instance = data.get("instance")
        if isinstance(instance, dict):
            return instance
    raise RuntimeError(f"Unexpected Vast.ai instance response: {data!r}")


def extract_instance_id(result: Any) -> int:
    data = parse_result(result)
    if isinstance(data, dict):
        for key in ("new_contract", "id", "instance_id"):
            value = data.get(key)
            if value is not None:
                return int(value)
        if isinstance(data.get("instances"), list) and data["instances"]:
            value = data["instances"][0].get("new_contract") or data["instances"][0].get("id")
            if value is not None:
                return int(value)
    raise RuntimeError(f"Could not find instance ID in Vast.ai response: {data!r}")


def target_from_instance(instance: Mapping[str, Any]) -> SshTarget:
    host = instance.get("ssh_host") or instance.get("public_ipaddr")
    port = instance.get("ssh_port")
    if not host or not port:
        raise RuntimeError(f"Instance is running but has no SSH endpoint: {instance!r}")
    return SshTarget(host=str(host), port=int(port))


def ssh_base_options(identity_file: Path | None = None, batch_mode: bool = True) -> list[str]:
    options = [
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
        "-o",
        "ConnectTimeout=10",
    ]
    if batch_mode:
        options.extend(["-o", "BatchMode=yes"])
    if identity_file is not None:
        options.extend(["-i", str(identity_file.expanduser())])
    return options


def build_ssh_command(
    target: SshTarget,
    remote_command: str,
    *,
    identity_file: Path | None = None,
    batch_mode: bool = True,
) -> list[str]:
    return [
        "ssh",
        "-p",
        str(target.port),
        *ssh_base_options(identity_file, batch_mode),
        target.destination,
        remote_command,
    ]


def build_rsync_upload_command(
    *,
    local_dir: Path,
    target: SshTarget,
    remote_dir: str,
    identity_file: Path | None,
    excludes: Iterable[str],
) -> list[str]:
    ssh_cmd = ["ssh", "-p", str(target.port), *ssh_base_options(identity_file)]
    cmd = ["rsync", "-az", "--delete", "-e", shlex.join(ssh_cmd)]
    for pattern in excludes:
        cmd.extend(["--exclude", pattern])
    source = str(local_dir.expanduser().resolve()).rstrip("/") + "/"
    destination = f"{target.destination}:{remote_dir.rstrip('/')}/"
    cmd.extend([source, destination])
    return cmd


def build_rsync_download_command(
    *,
    target: SshTarget,
    remote_results: str,
    local_results: Path,
    identity_file: Path | None,
) -> list[str]:
    ssh_cmd = ["ssh", "-p", str(target.port), *ssh_base_options(identity_file)]
    source = f"{target.destination}:{remote_results.rstrip('/')}/"
    destination = str(local_results.expanduser().resolve()).rstrip("/") + "/"
    return ["rsync", "-az", "-e", shlex.join(ssh_cmd), source, destination]


def wrap_remote_command(command: str, *, workdir: str, remote_results: str) -> str:
    results = remote_results.rstrip("/")
    log_path = f"{results}/command.log"
    return "\n".join(
        [
            "set -o pipefail",
            f"mkdir -p {shlex.quote(results)}",
            f"cd {shlex.quote(workdir.rstrip('/'))}",
            f"( {command} ) 2>&1 | tee {shlex.quote(log_path)}",
            "exit ${PIPESTATUS[0]}",
        ]
    )


def run_command(
    cmd: Sequence[str], *, check: bool = True, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    print("+", shlex.join([str(part) for part in cmd]), flush=True)
    completed = subprocess.run(cmd, text=True, timeout=timeout)
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(completed.returncode, cmd)
    return completed


def offer_dph(offer: Mapping[str, Any]) -> float | None:
    for key in ("dph", "dph_total"):
        value = offer.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


def require_tools(names: Iterable[str]) -> None:
    missing = [name for name in names if shutil.which(name) is None]
    if missing:
        raise SystemExit(f"Missing required local tools: {', '.join(missing)}")


def read_public_key(path: Path) -> str:
    key_path = path.expanduser()
    if not key_path.exists():
        raise SystemExit(
            f"SSH public key not found: {key_path}. Create one with ssh-keygen or pass --ssh-public-key."
        )
    return key_path.read_text(encoding="utf-8").strip()


def register_ssh_key(client: Any, public_key: str) -> None:
    try:
        client.create_ssh_key(ssh_key=public_key)
        print("Registered SSH public key on Vast.ai account.", flush=True)
    except Exception as exc:  # Vast returns an error if the key already exists.
        message = str(exc).lower()
        if "already" in message or "exists" in message or "duplicate" in message:
            print("SSH public key already exists on Vast.ai account.", flush=True)
            return
        if "400 client error" in message or "bad request" in message:
            print(
                "Vast.ai rejected SSH key registration with HTTP 400; continuing "
                "with account keys / attach_ssh.",
                flush=True,
            )
            return
        raise


def attach_ssh_key(client: Any, instance_id: int, public_key: str) -> None:
    try:
        client.attach_ssh(instance_id=instance_id, ssh_key=public_key)
        print(f"Attached SSH key to instance {instance_id}.", flush=True)
    except Exception as exc:
        message = str(exc).lower()
        if "already" in message or "exists" in message or "duplicate" in message:
            print(f"SSH key already attached to instance {instance_id}.", flush=True)
            return
        raise


def offer_summary(offer: Mapping[str, Any]) -> str:
    fields = [
        ("id", offer.get("id")),
        ("gpu", offer.get("gpu_name")),
        ("gpus", offer.get("num_gpus")),
        ("$/hr", offer.get("dph") or offer.get("dph_total")),
        ("dlperf_usd", offer.get("dlperf_usd") or offer.get("dlperf_per_dphtotal")),
        ("reliability", offer.get("reliability") or offer.get("reliability2")),
        ("geo", offer.get("geolocation")),
    ]
    return ", ".join(f"{name}={value}" for name, value in fields if value is not None)


def wait_for_running(
    client: Any,
    instance_id: int,
    *,
    timeout_seconds: int,
    poll_seconds: int,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_status: str | None = None

    while time.monotonic() < deadline:
        instance = normalize_instance(client.show_instance(id=instance_id))
        status = instance.get("actual_status") or instance.get("status") or instance.get("cur_state")
        status_text = "null" if status is None else str(status)
        if status_text != last_status:
            print(f"Instance {instance_id} status: {status_text}", flush=True)
            last_status = status_text

        if status == "running":
            return instance
        if status in BAD_STATUSES:
            raise RuntimeError(f"Instance {instance_id} entered non-recoverable status: {status}")
        time.sleep(poll_seconds)

    raise TimeoutError(f"Timed out waiting for instance {instance_id} to become running.")


def wait_for_ssh(
    target: SshTarget,
    *,
    identity_file: Path | None,
    timeout_seconds: int,
    poll_seconds: int,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    cmd = build_ssh_command(target, "true", identity_file=identity_file, batch_mode=True)
    while time.monotonic() < deadline:
        completed = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        if completed.returncode == 0:
            return
        time.sleep(poll_seconds)
    raise TimeoutError(f"Timed out waiting for SSH on {target.destination}:{target.port}.")


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%y%m%d_%H%M")


def make_result_dir(base_dir: Path, gpu_name: str) -> Path:
    """Create a results directory, adding _idx suffix if duplicate exists."""
    base_name = f"{timestamp()}_{cli_gpu_name(gpu_name)}"
    result_dir = base_dir / base_name
    idx = 1
    while result_dir.exists():
        result_dir = base_dir / f"{base_name}_{idx}"
        idx += 1
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a temporary Vast.ai GPU instance, upload the current repo, run a command, fetch results, and destroy it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--yes", action="store_true", help="Actually create the paid Vast.ai instance.")
    parser.add_argument("--keep-instance", action="store_true", help="Do not destroy the instance after the run.")
    parser.add_argument("--gpu-name", default="B200", help="Vast.ai GPU name to search (e.g. B200, H100_NVL, RTX_4090, RTX_5090).")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs in the instance.")
    parser.add_argument("--max-dph", type=float, default=8.0, help="Maximum dollars per hour for the offer.")
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help=f"Per-run spend cap in USD; the workload is auto-stopped when GPU time would "
        f"exceed it. Default: ${MAX_COST_ENV_VAR} or {DEFAULT_MAX_COST_USD:g}. Use 0 to disable.",
    )
    parser.add_argument("--reliability", type=float, default=0.98, help="Minimum host reliability.")
    parser.add_argument("--allow-unverified", action="store_true", help="Allow unverified hosts.")
    parser.add_argument("--min-direct-ports", type=int, default=1, help="Minimum direct ports for SSH.")
    parser.add_argument("--limit", type=int, default=5, help="Number of offers to request.")
    parser.add_argument("--order", default="dlperf_usd-", help="Vast search ordering.")
    parser.add_argument("--rental-type", default="on-demand", choices=["on-demand", "bid", "reserved"], help="Offer type.")
    parser.add_argument("--bid-price", type=float, default=None, help="Bid price for interruptible instances.")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="Docker image to launch.")
    parser.add_argument("--disk-gb", type=float, default=80.0, help="Instance disk size in GB.")
    parser.add_argument("--label", default="vast-run", help="Vast instance label.")
    parser.add_argument("--env", default=None, help="Docker env/port flags passed to Vast, e.g. '-e K=V -p 8000:8000'.")
    parser.add_argument(
        "--onstart-cmd",
        default="touch /root/.no_auto_tmux; echo vast runner ready",
        help="Command run by Vast when the instance starts.",
    )
    parser.add_argument("--local-dir", type=Path, default=Path.cwd(), help="Local directory to upload.")
    parser.add_argument(
        "--remote-dir",
        default=None,
        help="Remote work directory. Default: /workspace/<local-dir name>.",
    )
    parser.add_argument(
        "--remote-results",
        default=None,
        help="Remote result directory to download. Default: <remote-dir>/vast_results.",
    )
    parser.add_argument("--local-results", type=Path, default=Path("vast_results"), help="Local result root.")
    parser.add_argument(
        "--command",
        default=DEFAULT_REMOTE_COMMAND,
        help="Command to run on the remote instance. Write build/run output into the remote results dir to fetch it back.",
    )
    parser.add_argument("--ssh-public-key", type=Path, default=Path("~/.ssh/id_ed25519.pub"), help="SSH public key to register.")
    parser.add_argument("--ssh-private-key", type=Path, default=Path("~/.ssh/id_ed25519"), help="SSH private key for rsync/ssh.")
    parser.add_argument("--exclude", action="append", default=list(DEFAULT_EXCLUDES), help="rsync exclude pattern. Can be repeated.")
    parser.add_argument("--no-upload", action="store_true", help="Skip uploading local files.")
    parser.add_argument("--no-download", action="store_true", help="Skip downloading remote results.")
    parser.add_argument("--instance-timeout-minutes", type=int, default=20, help="Max wait for Vast instance running status.")
    parser.add_argument("--ssh-timeout-minutes", type=int, default=10, help="Max wait for SSH readiness.")
    parser.add_argument("--poll-seconds", type=int, default=15, help="Polling interval.")
    return parser


def run_lifecycle(args: argparse.Namespace) -> int:
    require_tools(["ssh", "rsync"])

    # Derive project-specific paths from the uploaded directory's name so the
    # same script works in any repo without hardcoded values.
    local_dir_resolved = args.local_dir.expanduser().resolve()
    if args.remote_dir is None:
        args.remote_dir = f"/workspace/{local_dir_resolved.name}"
    if args.remote_results is None:
        args.remote_results = f"{args.remote_dir.rstrip('/')}/vast_results"

    # Resolve the per-run spend cap: explicit flag > env var > built-in default.
    if args.max_cost is None:
        env_cost = os.environ.get(MAX_COST_ENV_VAR)
        args.max_cost = float(env_cost) if env_cost else DEFAULT_MAX_COST_USD

    api_key = read_api_key()
    client = load_vast_client(api_key)

    query = build_search_query(
        gpu_name=args.gpu_name,
        num_gpus=args.num_gpus,
        reliability=args.reliability,
        max_dph=args.max_dph,
        verified=not args.allow_unverified,
        min_direct_ports=args.min_direct_ports,
    )
    print(f"Searching Vast.ai offers: {query}", flush=True)
    search_result = client.search_offers(
        type=args.rental_type,
        limit=args.limit,
        order=args.order,
        storage=args.disk_gb,
        query=query,
    )
    offer = choose_offer(normalize_offers(search_result))
    display_offer_details(offer)
    print(f"Summary: {offer_summary(offer)}", flush=True)

    # Translate the spend cap into a wall-clock timeout for the workload.
    budget_seconds: float | None = None
    if args.max_cost and args.max_cost > 0:
        price_per_hour = offer_dph(offer)
        if price_per_hour and price_per_hour > 0:
            budget_seconds = args.max_cost / price_per_hour * 3600.0
            print(
                f"Spend cap ${args.max_cost:g} at ${price_per_hour:g}/hr -> "
                f"workload auto-stopped after {budget_seconds / 60:.1f} min.",
                flush=True,
            )
        else:
            print(
                "Warning: could not determine offer price; spend cap not enforced.",
                file=sys.stderr,
                flush=True,
            )

    if not args.yes:
        print("Dry run only. Re-run with --yes to create the paid instance.", flush=True)
        return 0

    public_key = read_public_key(args.ssh_public_key)
    private_key = args.ssh_private_key.expanduser()
    if not private_key.exists():
        raise SystemExit(f"SSH private key not found: {private_key}")

    register_ssh_key(client, public_key)

    instance_id: int | None = None
    target: SshTarget | None = None
    caught: BaseException | None = None
    local_result_dir: Path | None = None
    instance_info: dict[str, Any] | None = None

    try:
        create_result = client.create_instance(
            id=int(offer["id"]),
            price=args.bid_price,
            disk=args.disk_gb,
            image=args.image,
            label=args.label,
            onstart_cmd=args.onstart_cmd,
            env=args.env,
            cancel_unavail=True,
        )
        instance_id = extract_instance_id(create_result)
        print(f"Created Vast.ai instance: {instance_id}", flush=True)

        attach_ssh_key(client, instance_id, public_key)
        instance_info = wait_for_running(
            client,
            instance_id,
            timeout_seconds=args.instance_timeout_minutes * 60,
            poll_seconds=args.poll_seconds,
        )
        target = target_from_instance(instance_info)
        print(
            f"SSH: ssh -p {target.port} -i {private_key} {target.destination}",
            flush=True,
        )

        wait_for_ssh(
            target,
            identity_file=private_key,
            timeout_seconds=args.ssh_timeout_minutes * 60,
            poll_seconds=args.poll_seconds,
        )
        print("SSH is ready.", flush=True)

        # Query and display GPU info
        gpu_info = query_gpu_info(target, private_key)
        if gpu_info:
            print("\n=== GPU Instance Info ===", flush=True)
            print(f"  GPU:         {gpu_info['name']}", flush=True)
            print(f"  Driver:      {gpu_info['driver_version']}", flush=True)
            if "cuda_version" in gpu_info:
                print(f"  CUDA:        {gpu_info['cuda_version']}", flush=True)
            print("=========================\n", flush=True)

        if not args.no_upload:
            run_command(
                build_ssh_command(
                    target,
                    f"mkdir -p {shlex.quote(args.remote_dir.rstrip('/'))}",
                    identity_file=private_key,
                    batch_mode=True,
                )
            )
            run_command(
                build_rsync_upload_command(
                    local_dir=args.local_dir,
                    target=target,
                    remote_dir=args.remote_dir,
                    identity_file=private_key,
                    excludes=args.exclude,
                )
            )

        remote_command = wrap_remote_command(
            args.command,
            workdir=args.remote_dir,
            remote_results=args.remote_results,
        )
        try:
            completed = run_command(
                build_ssh_command(
                    target,
                    f"bash -lc {shlex.quote(remote_command)}",
                    identity_file=private_key,
                    batch_mode=True,
                ),
                check=False,
                timeout=budget_seconds,
            )
            if completed.returncode != 0:
                caught = subprocess.CalledProcessError(completed.returncode, completed.args)
        except subprocess.TimeoutExpired:
            print(
                f"Spend cap ${args.max_cost:g} reached; stopping workload and tearing down. "
                "Partial results (if any) will still be downloaded.",
                flush=True,
            )

    except BaseException as exc:
        caught = exc

    finally:
        if instance_id is not None and target is not None and not args.no_download:
            local_result_dir = make_result_dir(args.local_results, args.gpu_name)
            try:
                run_command(
                    build_rsync_download_command(
                        target=target,
                        remote_results=args.remote_results,
                        local_results=local_result_dir,
                        identity_file=private_key,
                    ),
                    check=False,
                )
                print(f"Downloaded results to {local_result_dir.resolve()}", flush=True)

                # Save run info to rent.info
                run_log = []
                run_log.append("=== GPU Run Info ===")
                run_log.append(f"  GPU:         {offer.get('gpu_name')} x{offer.get('num_gpus', 1)}")
                run_log.append(f"  GPU RAM:     {offer.get('gpu_ram', 'N/A')} GB")
                run_log.append(f"  CPU:         {offer.get('cpu_cores', 'N/A')} cores / {offer.get('cpu_ram', 'N/A')} GB RAM")
                run_log.append(f"  Disk:        {offer.get('disk_space', 'N/A')} GB")
                run_log.append(f"  Price:       ${offer.get('dph') or offer.get('dph_total', 'N/A')}/hr")
                run_log.append(f"  Reliability: {offer.get('reliability') or offer.get('reliability2', 'N/A')}")
                run_log.append(f"  Instance ID: {instance_id}")
                run_log.append(f"  Image:       {args.image}")
                run_log.append(f"  Max Cost:    ${args.max_cost}")

                # Query GPU info and add to run.log
                gpu_info = query_gpu_info(target, private_key)
                if gpu_info:
                    run_log.append(f"  GPU Name:    {gpu_info['name']}")
                    run_log.append(f"  Driver:      {gpu_info['driver_version']}")
                    if "cuda_version" in gpu_info:
                        run_log.append(f"  CUDA:        {gpu_info['cuda_version']}")

                run_log.append("=========================")
                run_log.append("")

                (local_result_dir / "rent.info").write_text("\n".join(run_log))

                if gpu_info:
                    cuda_str = gpu_info.get('cuda_version', 'N/A')
                    print(f"GPU info: {gpu_info['name']}, cuda={cuda_str}", flush=True)

            except Exception as exc:
                print(f"Warning: failed to download results: {exc}", file=sys.stderr, flush=True)

        if instance_id is not None:
            if args.keep_instance:
                print(f"Keeping Vast.ai instance {instance_id}; remember to destroy it manually.", flush=True)
            else:
                try:
                    client.destroy_instance(id=instance_id)
                    print(f"Destroyed Vast.ai instance {instance_id}.", flush=True)
                except Exception as exc:
                    print(f"Warning: failed to destroy instance {instance_id}: {exc}", file=sys.stderr, flush=True)

    if caught is not None:
        if isinstance(caught, subprocess.CalledProcessError):
            return int(caught.returncode)
        raise caught
    return 0


def query_gpu_info(target: SshTarget, identity_file: Path) -> dict[str, str] | None:
    """Query GPU name, driver version, CUDA version from the instance."""
    # Try multiple query formats for robustness
    queries = [
        "nvidia-smi --query-gpu=name,driver_version,cuda_version --format=csv,noheader,nounits 2>/dev/null",
        "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader,nounits 2>/dev/null",
    ]
    for query in queries:
        cmd = build_ssh_command(target, query, identity_file=identity_file, batch_mode=True)
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                parts = [p.strip() for p in result.stdout.strip().split(",")]
                if len(parts) >= 2:
                    info = {"name": parts[0], "driver_version": parts[1]}
                    if len(parts) >= 3 and parts[2]:
                        info["cuda_version"] = parts[2]
                    # Try to extract CUDA version from nvidia-smi header if not in query result
                    if "cuda_version" not in info:
                        header_cmd = build_ssh_command(
                            target, "nvidia-smi | grep -oP 'CUDA Version: \\K[0-9.]+' 2>/dev/null || echo ''",
                            identity_file=identity_file, batch_mode=True
                        )
                        header_result = subprocess.run(header_cmd, capture_output=True, text=True, timeout=5)
                        if header_result.returncode == 0 and header_result.stdout.strip():
                            info["cuda_version"] = header_result.stdout.strip()
                    return info
        except (subprocess.TimeoutExpired, Exception):
            continue
    return None


def display_offer_details(offer: dict[str, Any]) -> None:
    """Show detailed offer information."""
    gpu_ram = offer.get("gpu_ram")
    gpu_ram_str = f"{gpu_ram} GB" if gpu_ram else "N/A"

    print("\n=== Selected GPU Offer ===", flush=True)
    print(f"  GPU:         {offer.get('gpu_name')} x{offer.get('num_gpus', 1)}")
    print(f"  GPU RAM:     {gpu_ram_str}")
    print(f"  CPU:         {offer.get('cpu_cores', 'N/A')} cores")
    print(f"  RAM:         {offer.get('cpu_ram', 'N/A')} GB")
    print(f"  Disk:        {offer.get('disk_space', 'N/A')} GB")
    print(f"  Price:       ${offer.get('dph') or offer.get('dph_total', 'N/A')}/hr")
    print(f"  Reliability: {offer.get('reliability') or offer.get('reliability2', 'N/A')}")
    print(f"  Verified:    {offer.get('verified', False)}")
    print("=========================\n", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_lifecycle(args)
    except Exception as exc:
        print(f"ERROR: {sanitize_exception(exc)}", file=sys.stderr, flush=True)
        return 1


def sanitize_exception(exc: BaseException) -> str:
    text = str(exc)
    text = re.sub(r"api_key=[^&\\s]+", "api_key=<redacted>", text)
    return text


if __name__ == "__main__":
    raise SystemExit(main())
