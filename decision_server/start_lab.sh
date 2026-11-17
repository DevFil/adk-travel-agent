#!/usr/bin/env bash
# Avvia (o riavvia) il server dei decision model sul PC del lab in una sessione tmux.
# La GTX TITAN X del lab richiede l'autocast in fp16 (vedi server.py).
set -euo pipefail
cd "$(dirname "$0")"
tmux kill-session -t decision 2>/dev/null || true
tmux new-session -d -s decision \
  "DECISION_AUTOCAST_FP16=1 ~/jev-venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port ${DECISION_PORT:-8765} 2>&1 | tee -a ~/decision_server.log"
echo "server avviato in tmux (sessione 'decision'), log: ~/decision_server.log"
