#!/usr/bin/env bash
# One-command public access to the local console via a free Cloudflare quick
# tunnel — no account, no card. The printed https://xxx.trycloudflare.com URL
# changes on every launch; share the new one with the team each time.
#
# Usage:
#   ./deploy/tunnel.sh                      # normal mode (needs OPENAI_API_KEY in .env)
#   LLM_DRY_RUN=true ./deploy/tunnel.sh     # keyless demo mode (clean dry_run decisions)
#
# Ctrl+C stops both the tunnel and the server.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cloudflared >/dev/null 2>&1 || {
  echo "cloudflared is not installed — run: brew install cloudflared"; exit 1;
}

python3 -m uvicorn pc.server:app --host 127.0.0.1 --port 8001 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null' EXIT
sleep 3

echo "──────────────────────────────────────────────────────────"
echo "  The public URL appears below in a moment (https://xxx.trycloudflare.com)"
echo "  Teammates open <that URL>/app; Ctrl+C stops the tunnel and the server"
echo "──────────────────────────────────────────────────────────"
cloudflared tunnel --url http://localhost:8001
