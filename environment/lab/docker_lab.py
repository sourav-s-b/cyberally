"""D5/S1/S12 Docker Compose control for the isolated Juice Shop lab.

Command construction and result parsing are fixture-tested with an injected
``run`` callable; a real daemon is only needed for live smoke tests.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .actuators import DockerBackend, validate_container

COMPOSE_FILE = Path(__file__).with_name("compose.yml")
DEFAULT_CONTAINER = "cyberally-juice"
EGRESS_TEST_JS = (
    "const c=new AbortController();"
    "setTimeout(()=>c.abort(),3000);"
    "fetch('https://example.com',{signal:c.signal})"
    ".then(()=>process.exit(0)).catch(()=>process.exit(42));"
)
INTERNAL_TEST_PY = (
    "import urllib.request;"
    "r=urllib.request.urlopen('http://proxy:8080/', timeout=5);"
    "print(r.status)"
)


def _default_run(cmd: list[str], **kwargs: Any):
    return subprocess.run(cmd, **kwargs)


class ComposeLab:
    def __init__(self, compose_file: str | Path = COMPOSE_FILE, *,
                 project: str = "cyberally-lab",
                 container: str = DEFAULT_CONTAINER,
                 runner: Callable[..., Any] | None = None,
                 timeout: float = 120.0):
        self.compose_file = Path(compose_file)
        self.project = project
        self.container = validate_container(container)
        self._run = runner or _default_run
        self.timeout = float(timeout)

    def compose_cmd(self, *args: str) -> list[str]:
        return ["docker", "compose", "-f", str(self.compose_file),
                "-p", self.project, *args]

    def _call(self, args: list[str], *, timeout: float | None = None) -> dict:
        proc = self._run(args, capture_output=True, text=True,
                         timeout=timeout or self.timeout)
        return {
            "command": args,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "").strip(),
            "stderr": (proc.stderr or "").strip(),
        }

    # ------------------------------------------------------------- lifecycle
    def up(self) -> dict:
        return self._call(self.compose_cmd("up", "-d", "--build"))

    def down(self, *, volumes: bool = True) -> dict:
        args = ["down", "--remove-orphans"]
        if volumes:
            args.append("-v")
        return self._call(self.compose_cmd(*args))

    def reset_recreate(self) -> dict:
        """D5 reset semantics: remove containers/volumes and create fresh ones."""
        down = self.down(volumes=True)
        if down["returncode"] != 0:
            return {"ok": False, "down": down, "up": None}
        up = self.up()
        return {"ok": up["returncode"] == 0, "down": down, "up": up}

    def pause(self) -> dict:
        return DockerBackend(self.container, run=self._run).pause()

    def unpause(self) -> dict:
        return DockerBackend(self.container, run=self._run).unpause()

    def restart(self) -> dict:
        return DockerBackend(self.container, run=self._run).restart()

    def logs(self, service: str | None = None, tail: int = 200) -> dict:
        args = ["logs", "--no-color", "--tail", str(int(tail))]
        if service:
            args.append(service)
        return self._call(self.compose_cmd(*args), timeout=30.0)

    # ------------------------------------------------------------ assertions
    def egress_check(self) -> dict:
        """Return denied=True only when the in-container fetch fails (exit 42)."""
        # Pinned Juice Shop image is distroless: node lives at /nodejs/bin/node.
        cmd = self.compose_cmd("exec", "-T", "juice-shop",
                               "/nodejs/bin/node", "-e", EGRESS_TEST_JS)
        result = self._call(cmd, timeout=15.0)
        denied = result["returncode"] == 42
        allowed = result["returncode"] == 0
        return {
            "denied": denied,
            "allowed": allowed,
            "ok": denied,
            "command": result["command"],
            "returncode": result["returncode"],
            "stdout": result["stdout"],
            "stderr": result["stderr"],
        }

    def internal_check(self) -> dict:
        """Attacker zone can reach the proxy; proxy reaches the app."""
        cmd = self.compose_cmd("exec", "-T", "attacker", "python", "-c",
                               INTERNAL_TEST_PY)
        result = self._call(cmd, timeout=15.0)
        return {
            "reachable": result["returncode"] == 0,
            "ok": result["returncode"] == 0,
            **result,
        }

    def wait_ready(self, url: str = "http://127.0.0.1:3000/",
                   *, timeout: float = 60.0, poll: float = 1.0,
                   sleep: Callable[[float], None] = time.sleep,
                   http_get: Callable[[str], int] | None = None) -> bool:
        if http_get is None:
            def http_get(target: str) -> int:
                try:
                    with urllib.request.urlopen(target, timeout=5) as r:
                        return int(r.status)
                except urllib.error.HTTPError as exc:
                    return int(exc.code)
                except (urllib.error.URLError, TimeoutError, OSError):
                    return 0
        deadline = time.monotonic() + float(timeout)
        while True:
            try:
                status = int(http_get(url))
            except Exception:
                status = 0
            if 200 <= status < 500:
                return True
            if time.monotonic() >= deadline:
                return False
            sleep(poll)

    def smoke(self, *, url: str = "http://127.0.0.1:3000/") -> dict:
        """D5/S12 one-command structural smoke checks."""
        up = self.up()
        if up["returncode"] != 0:
            return {"ok": False, "step": "up", "up": up}
        ready = self.wait_ready(url)
        if not ready:
            return {"ok": False, "step": "wait_ready", "up": up}
        egress = self.egress_check()
        internal = self.internal_check()
        return {
            "ok": bool(egress["ok"] and internal["ok"]),
            "step": "checks",
            "up": up,
            "ready": ready,
            "egress": egress,
            "internal": internal,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(
        "up", "down", "reset", "pause", "unpause", "restart",
        "wait-ready", "egress-check", "internal-check", "smoke"))
    parser.add_argument("--compose-file", default=str(COMPOSE_FILE))
    parser.add_argument("--project", default="cyberally-lab")
    parser.add_argument("--url", default="http://127.0.0.1:3000/")
    parser.add_argument("--wait-timeout", type=float, default=120.0)
    args = parser.parse_args(argv)
    lab = ComposeLab(args.compose_file, project=args.project)
    if args.command == "up":
        result = lab.up()
    elif args.command == "down":
        result = lab.down()
    elif args.command == "reset":
        result = lab.reset_recreate()
    elif args.command in ("pause", "unpause", "restart"):
        result = getattr(lab, args.command)()
    elif args.command == "wait-ready":
        ready = lab.wait_ready(args.url, timeout=args.wait_timeout)
        result = {"ok": ready, "ready": ready, "url": args.url}
    elif args.command == "egress-check":
        result = lab.egress_check()
    elif args.command == "internal-check":
        result = lab.internal_check()
    else:
        result = lab.smoke(url=args.url)
    print(json.dumps(result, indent=2))
    if isinstance(result, dict):
        return 0 if result.get("ok", result.get("returncode") == 0) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
