#!/usr/bin/env bash
# Render the clef nginx vhost from clef-api.conf.template.
#   deploy/nginx/render.sh            print the rendered vhost
#   deploy/nginx/render.sh --check    exit 1 if it differs from the installed one
#   deploy/nginx/render.sh --install  back up, install, nginx -t, reload (sudo)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

: "${CLEF_SERVER_NAME:=clef.create360.ai}"
: "${CLEF_API_UPSTREAM:=127.0.0.1:18100}"
: "${CLEF_NGINX_SECRETS_DIR:=/etc/nginx/clef-secrets}"
: "${CLEF_ACME_ROOT:=/usr/share/nginx/html}"
: "${CLEF_ACCESS_LOG:=/var/log/nginx/clef-access.log}"
: "${CLEF_TLS_CERT:?set CLEF_TLS_CERT (fullchain.pem path)}"
: "${CLEF_TLS_KEY:?set CLEF_TLS_KEY (privkey.pem path)}"
export CLEF_SERVER_NAME CLEF_API_UPSTREAM CLEF_NGINX_SECRETS_DIR CLEF_ACME_ROOT CLEF_ACCESS_LOG CLEF_TLS_CERT CLEF_TLS_KEY

target=/etc/nginx/conf.d/clef-api.conf
map_hash=/etc/nginx/conf.d/00-map-hash.conf
# An explicit list keeps nginx's own $variables untouched.
vars='${CLEF_SERVER_NAME} ${CLEF_API_UPSTREAM} ${CLEF_NGINX_SECRETS_DIR} ${CLEF_ACME_ROOT} ${CLEF_ACCESS_LOG} ${CLEF_TLS_CERT} ${CLEF_TLS_KEY}'
rendered="$(envsubst "$vars" < "$here/clef-api.conf.template")"
if grep -q '\${CLEF_' <<<"$rendered"; then
  echo "unrendered variable left in template" >&2
  exit 1
fi

case "${1:-}" in
  "")
    printf '%s\n' "$rendered"
    ;;
  --check)
    status=0
    diff -u "$target" <(printf '%s\n' "$rendered") || status=1
    diff -u "$map_hash" "$here/00-map-hash.conf" || status=1
    exit "$status"
    ;;
  --install)
    for f in bearer.map header.map; do
      sudo test -s "$CLEF_NGINX_SECRETS_DIR/$f" || { echo "missing $CLEF_NGINX_SECRETS_DIR/$f" >&2; exit 1; }
    done
    stamp="$(date +%Y%m%d-%H%M%S)"
    sudo cp -p "$target" "$target.bak-$stamp"
    sudo install -o root -g root -m 0644 "$here/00-map-hash.conf" "$map_hash"
    printf '%s\n' "$rendered" | sudo install -o root -g root -m 0644 /dev/stdin "$target"
    if sudo nginx -t; then
      sudo systemctl reload nginx
      echo "installed; previous vhost kept as $target.bak-$stamp"
    else
      sudo cp -p "$target.bak-$stamp" "$target"
      echo "nginx -t failed; restored $target.bak-$stamp" >&2
      exit 1
    fi
    ;;
  *)
    echo "usage: $0 [--check|--install]" >&2
    exit 2
    ;;
esac
