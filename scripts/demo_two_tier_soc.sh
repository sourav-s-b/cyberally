#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LAB_PORT="${LAB_PORT:-3000}"
DASH_PORT="${DASH_PORT:-8765}"
DASH_RELAY_PORT="${DASH_RELAY_PORT:-8766}"
COMPOSE=(docker compose -f environment/lab/compose.yml -p cyberally-lab)
if [[ "${EXPOSE_WINDOWS:-1}" == "1" ]]; then
  OVERRIDE="/tmp/cyberally-lab-ui-override.yml"
  cat > "$OVERRIDE" <<'YAML'
services:
  proxy:
    ports: !override
      - "0.0.0.0:3000:8080"
YAML
  COMPOSE=(docker compose -f environment/lab/compose.yml -f "$OVERRIDE" -p cyberally-lab)
fi

say() { printf '\n\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[warn]\033[0m %s\n' "$*"; }

WSL_IP="$(ip -4 -o addr show eth0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n1 || true)"
WSL_IP="${WSL_IP:-127.0.0.1}"

say "CyberAlly two-tier SOC demo"
echo "Repo: $ROOT"
echo "WSL IP: $WSL_IP"

say "Checking Docker"
if ! docker info >/dev/null 2>&1; then
  warn "Docker daemon not running. Trying to start dockerd (may ask for sudo password)..."
  if command -v sudo >/dev/null 2>&1; then
    sudo dockerd >/tmp/cyberally-dockerd.log 2>&1 & disown || true
  else
    dockerd >/tmp/cyberally-dockerd.log 2>&1 & disown || true
  fi
  for i in $(seq 1 20); do
    if docker info >/dev/null 2>&1; then break; fi
    sleep 1
  done
fi
docker info >/dev/null 2>&1 || { echo "Docker is not running. Start Docker/Desktop/daemon and rerun."; exit 1; }
echo "docker ok"

say "Starting isolated lab (Juice Shop + app defender + network defender)"
"${COMPOSE[@]}" up -d --build
"${COMPOSE[@]}" ps

say "Waiting for proxy"
for i in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${LAB_PORT}/" >/dev/null 2>&1; then
    echo "proxy ready"
    break
  fi
  sleep 1
  if [[ "$i" == "60" ]]; then
    echo "Proxy did not become ready on http://127.0.0.1:${LAB_PORT}" >&2
    "${COMPOSE[@]}" logs --tail=80 proxy app-defender juice-shop || true
    exit 1
  fi
done

say "Resetting defense state"
curl -sS -X POST "http://127.0.0.1:${LAB_PORT}/__lab/reset" \
  -H 'X-Lab-Control-Token: lab-control' \
  -H 'Content-Type: application/json' -d '{}' >/dev/null || true
curl -sS -X POST "http://127.0.0.1:${LAB_PORT}/__app/reset" \
  -H 'X-Lab-Control-Token: lab-control' \
  -H 'Content-Type: application/json' -d '{}' >/dev/null || true

say "Running two-tier attack demo (attacker container -> proxy -> app defender -> juice shop)"
"${COMPOSE[@]}" exec -T attacker python - <<'PY'
import urllib.request, json
def get(url):
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            body = r.read().decode('utf-8', 'replace')
            return r.status, body[:220]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode('utf-8', 'replace')[:220]

cases = [
    ("benign", "http://proxy:8080/rest/products/search?q=apple"),
    ("sqli_attack", "http://proxy:8080/rest/products/search?q='))--"),
    ("after_escalation", "http://proxy:8080/rest/products/search?q=apple"),
]
for name, url in cases:
    status, body = get(url)
    print(f"{name}\tstatus={status}\tbody={body}")
PY

say "Collecting defense logs for dashboard/SOC"
mkdir -p runs/lab_logs
"${COMPOSE[@]}" exec -T proxy sh -c "cat /logs/network_events.jsonl 2>/dev/null || true" > runs/lab_logs/network_events.jsonl
"${COMPOSE[@]}" exec -T proxy sh -c "cat /logs/app_events.jsonl 2>/dev/null || true" > runs/lab_logs/app_events.jsonl
./.venv-train/bin/python -m environment.lab.soc \
  --network-log runs/lab_logs/network_events.jsonl \
  --app-log runs/lab_logs/app_events.jsonl --summary-only || true

say "Starting dashboard (background) and Windows relay"
mkdir -p runs
if ! curl -fsS "http://127.0.0.1:${DASH_PORT}/api/lab-defense" 2>/dev/null | grep -q 'lab-soc-report-v1'; then
  pkill -f "python -m blue.dashboard_server" 2>/dev/null || true
  nohup ./.venv-train/bin/python -m blue.dashboard_server >/tmp/cyberally-dashboard.log 2>&1 & echo $! > /tmp/cyberally-dashboard.pid
  sleep 2
fi
if ! ss -ltn 2>/dev/null | grep -q ":${DASH_RELAY_PORT} "; then
  cat >/tmp/cyberally-dashboard-relay.py <<'PY'
import asyncio, os
PORT=int(os.environ.get('DASH_RELAY_PORT','8766'))
async def pipe(r,w):
    try:
        while True:
            d=await r.read(65536)
            if not d: break
            w.write(d); await w.drain()
    finally:
        try: w.close(); await w.wait_closed()
        except Exception: pass
async def handle(cr,cw):
    ur,uw=await asyncio.open_connection('127.0.0.1',int(os.environ.get('DASH_PORT','8765')))
    await asyncio.gather(pipe(cr,uw), pipe(ur,cw))
async def main():
    s=await asyncio.start_server(handle,'0.0.0.0',PORT)
    async with s: await s.serve_forever()
asyncio.run(main())
PY
  DASH_PORT="$DASH_PORT" DASH_RELAY_PORT="$DASH_RELAY_PORT" nohup python3 /tmp/cyberally-dashboard-relay.py >/tmp/cyberally-dashboard-relay.log 2>&1 & echo $! > /tmp/cyberally-dashboard-relay.pid
  sleep 1
fi

say "Demo ready"
cat <<EOF
Open these in Windows Chrome/Edge (use http, not https):

  Juice Shop (lab target):    http://${WSL_IP}:${LAB_PORT}
  SOC Dashboard (Lab Audit):  http://${WSL_IP}:${DASH_RELAY_PORT}

In dashboard: click "Lab Audit" (left sidebar).
You should see "Two-tier SOC defense (network + application)" with a cross-layer incident.

What the demo proves:
  1. benign request passes (200)
  2. SQLi is blocked by APPLICATION defender (403 blocked_application_attack)
  3. next request is blocked by NETWORK defender (403 blocked_ip) after app->network signal
  4. SOC report correlates both layers into one incident

Useful commands:
  Logs summary: ./.venv-train/bin/python -m environment.lab.soc --network-log runs/lab_logs/network_events.jsonl --app-log runs/lab_logs/app_events.jsonl --summary-only
  Stop lab:     docker compose -f environment/lab/compose.yml -p cyberally-lab down -v --remove-orphans
  Dashboard log: tail -f /tmp/cyberally-dashboard.log
EOF
