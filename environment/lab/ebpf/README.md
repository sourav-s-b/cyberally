# eBPF collector status

The planned S3b prototype is a single tracepoint probe (for example
`syscalls/sys_enter_connect`) emitting JSON connection records into the D8
telemetry schema. Running it requires root/CAP_BPF, a BTF-enabled kernel,
`clang`, and `bpftool`; those are not assumed present in this workspace.

`environment/lab/ebpf.py` implements:
- `probe_environment()` — structured blocker report (`not_root`,
  `missing_btf_vmlinux`, `missing_clang`, `missing_bpftool`).
- `normalize_events()` — converts JSON connect/exec/open events into versioned
  `real_lab` telemetry records (fixture-tested).
- `produce_from_lines()` — returns the blocker and falls back to the S3a
  `proxy_access` sensor when eBPF is unavailable.

The working real-lab fallback is the proxy access log written by
`environment/lab/proxy.py` and parsed by `environment/lab/telemetry.py`.
Do not describe proxy access logs as eBPF/packet telemetry.
