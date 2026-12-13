#!/bin/sh
# Abre el túnel hacia la app (ya corriendo en http://127.0.0.1:8000) y hace que
# https://minero-forestal.pages.dev apunte a él. Ctrl+C cierra el túnel.
#   sh despliegue/cloudflare/compartir.sh            (desde la carpeta codigo/)
set -e
cd "$(dirname "$0")"
CF=${CF:-"/c/Program Files (x86)/cloudflared/cloudflared.exe"}
ID=$(sed -n 's/^id = "\([^"]*\)".*/\1/p' wrangler.toml)
LOG=$(mktemp)
# Al cerrar se deja el link como estaba (p. ej. apuntando a Azure); si no había nada, se borra.
ANTES=$(npx wrangler kv key get url --namespace-id "$ID" --remote 2>/dev/null | grep -o '^https://[^ ]*' || true)
case "$ANTES" in *trycloudflare.com*) ANTES= ;; esac   # un túnel viejo ya no sirve
"$CF" tunnel --no-autoupdate --url http://127.0.0.1:8000 2>"$LOG" &
PID=$!
trap 'kill $PID 2>/dev/null
  if [ -n "$ANTES" ]; then npx wrangler kv key put url "$ANTES" --namespace-id "$ID" --remote >/dev/null 2>&1
  else npx wrangler kv key delete url --namespace-id "$ID" --remote >/dev/null 2>&1; fi' EXIT INT TERM
for i in $(seq 1 30); do
  URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$LOG" | head -1)
  [ -n "$URL" ] && break
  sleep 1
done
[ -n "$URL" ] || { echo "el túnel no entregó un link; ver $LOG"; exit 1; }
npx wrangler kv key put url "$URL" --namespace-id "$ID" --remote
echo "listo: https://minero-forestal.pages.dev  (túnel $URL). Ctrl+C para cerrar."
wait $PID
