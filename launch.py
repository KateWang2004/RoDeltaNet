"""Run once on each allocated 8-NPU host. Does not request resources."""

import argparse
import os
from pathlib import Path
import shlex
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--node-rank", type=int, choices=(0, 1), required=True)
    p.add_argument(
        "--master-addr", required=True, help="Address of node 0, reachable from both hosts"
    )
    p.add_argument("--master-port", type=int, default=29500)
    p.add_argument(
        "--dry-run", action="store_true", help="Print the torchrun command without starting workers"
    )
    p.add_argument("--variant", choices=("rodeltanet-key", "rodeltanet"), required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--stop-at", type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--precision-check", action="store_true")
    a = p.parse_args()
    if a.precision_check and a.stop_at is not None:
        p.error("--precision-check does not run optimizer steps")
    if not 0 < a.master_port < 65536:
        p.error("Invalid master port")
    os.environ.update(
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        HCCL_DETERMINISTIC="true",
        HCCL_CONNECT_TIMEOUT="600",
        HCCL_EXEC_TIMEOUT="1800",
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        KVCACHE_TRIANGULAR_BACKEND="graphed",
    )
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ.setdefault(name, "4")
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=2",
        "--nproc-per-node=8",
        f"--node-rank={a.node_rank}",
        f"--master-addr={a.master_addr}",
        f"--master-port={a.master_port}",
        str(Path(__file__).with_name("train.py")),
        "--variant",
        a.variant,
        "--data",
        a.data,
        "--run-dir",
        a.run_dir,
    ]
    if a.stop_at is not None:
        cmd.extend(["--stop-at", str(a.stop_at)])
    if a.resume:
        cmd.append("--resume")
    if a.precision_check:
        cmd.append("--precision-check")
    if a.dry_run:
        print(shlex.join(cmd))
        return
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
