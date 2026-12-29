"""Optional S3b eBPF probe status + event normalization with S3a fallback.

The project does not assume kernel privileges or a BTF-enabled host. This module
reports a precise blocker when eBPF cannot run and otherwise normalizes JSON
conn/exec/open events into the D8 lab telemetry schema. When unavailable, use
``source="proxy_access"`` flow telemetry from ``environment.lab.proxy``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable

from .telemetry import parse_ebpf_event

BTF_PATH = Path("/sys/kernel/btf/vmlinux")
FALLBACK_SENSOR = "proxy_access"


def probe_environment(*, which: Callable[[str], str | None] = shutil.which,
                      exists: Callable[[Path], bool] = Path.exists,
                      geteuid: Callable[[], int] = os.geteuid) -> dict:
    """Return a structured availability report; never raises for missing tools."""
    blockers: list[str] = []
    clang = which("clang")
    bpftool = which("bpftool")
    if geteuid() != 0:
        blockers.append("not_root")
    if not exists(BTF_PATH):
        blockers.append("missing_btf_vmlinux")
    if not clang:
        blockers.append("missing_clang")
    if not bpftool:
        blockers.append("missing_bpftool")
    available = not blockers
    return {
        "available": available,
        "blockers": blockers,
        "tools": {"clang": clang, "bpftool": bpftool},
        "btf_present": bool(exists(BTF_PATH)),
        "fallback": None if available else FALLBACK_SENSOR,
        "note": ("eBPF producer available" if available
                 else "documented blocker; using proxy_access flow telemetry"),
    }


def normalize_events(lines: Iterable[str]) -> list[dict]:
    records = []
    for line in lines:
        if not line.strip():
            continue
        records.append(parse_ebpf_event(line))
    return records


def produce_from_lines(lines: Iterable[str], *, probe=probe_environment) -> dict:
    report = probe()
    if not report["available"]:
        return {"ok": False, "producer": "ebpf",
                "blockers": report["blockers"],
                "fallback": report["fallback"], "records": []}
    records = normalize_events(lines)
    return {"ok": True, "producer": "ebpf", "blockers": [],
            "fallback": None, "records": records}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", default=True)
    parser.add_argument("--events", default=None,
                        help="JSONL eBPF event fixture/stream file to normalize")
    args = parser.parse_args(argv)
    if args.events:
        lines = Path(args.events).read_text(encoding="utf-8").splitlines()
        result = produce_from_lines(lines)
    else:
        result = {"ok": True, **probe_environment()}
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
