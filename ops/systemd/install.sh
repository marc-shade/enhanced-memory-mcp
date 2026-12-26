#!/bin/bash
# Linux twin of ops/launchd/install.sh: systemd USER units for the memory jobs.
#   install.sh --render-only <dir>   render + systemd-analyze verify; enables nothing
#   install.sh --install             render to ~/.config/systemd/user, enable and start
#   install.sh --uninstall           stop, disable and remove the units
# The node's Claude sessions keep their stdio server; em-http is a second,
# loopback-only instance the lifecycle and canary jobs talk to.
# Overrides: EM_ROOT (server folder), EM_PYTHON, EM_DB, EM_STATE_DIR,
# EM_MEMORY_ROOT, EM_AGENTIC_ROOT, EM_HTTP_PORT, EM_EXTRA_ENV ("K=V K=V"),
# EM_QDRANT_COLLECTION (the vector collection that belongs to EM_DB; required
# for the nightly lesson_dedup and forgetting steps when EM_DB is not the
# default store, e.g. ai-lab: EM_QDRANT_COLLECTION=enhanced_memory__embeddinggemma).
#
# Gaps / not covered: no test renders these templates; the only check is
# systemd-analyze verify plus the units running on the node.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EM_ROOT:-$(cd "$HERE/../.." && pwd)}"
PYTHON="${EM_PYTHON:-$ROOT/.venv/bin/python}"
DB="${EM_DB:-$HOME/.claude/enhanced_memories/memory.db}"
STATE="${EM_STATE_DIR:-$HOME/.local/state/enhanced-memory}"
MEMORY_ROOT="${EM_MEMORY_ROOT:-$HOME/.claude/projects/-home-$USER/memory}"
AGENTIC="${EM_AGENTIC_ROOT:-$(cd "$ROOT/../.." && pwd)}"
PORT="${EM_HTTP_PORT:-9106}"
QDRANT_ARG=""
if [ -n "${EM_QDRANT_COLLECTION:-}" ]; then
  [[ "$EM_QDRANT_COLLECTION" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || { echo "bad collection name: $EM_QDRANT_COLLECTION" >&2; exit 1; }
  QDRANT_ARG=" --qdrant-collection $EM_QDRANT_COLLECTION"
elif [ -n "${EM_DB:-}" ] && [ "$EM_DB" != "$HOME/.claude/enhanced_memories/memory.db" ]; then
  echo "note: EM_DB is not the default store and EM_QDRANT_COLLECTION is not set;" \
       "the nightly lesson_dedup and forgetting steps will refuse to run" >&2
fi
EXTRA=""; [ -n "${EM_EXTRA_ENV:-}" ] && EXTRA="Environment=$EM_EXTRA_ENV"
UNITS=(em-http.service em-reconcile.service em-reconcile.timer em-lifecycle.service em-lifecycle.timer em-canary.service em-canary.timer em-neural-shadow.service em-neural-shadow.timer)
START=(em-http.service em-reconcile.timer em-lifecycle.timer em-canary.timer em-neural-shadow.timer)
DEST="$HOME/.config/systemd/user"

usage() { echo "usage: $0 --install | --render-only <dir> | --uninstall" >&2; exit 2; }

render() {  # render <outdir>
  mkdir -p "$1"
  for u in "${UNITS[@]}"; do
    [ -f "$HERE/$u.in" ] || { echo "missing template $u.in" >&2; exit 1; }
    sed -e "s|@ROOT@|$ROOT|g" -e "s|@PYTHON@|$PYTHON|g" -e "s|@DB@|$DB|g" -e "s|@STATE@|$STATE|g" \
        -e "s|@MEMORY_ROOT@|$MEMORY_ROOT|g" -e "s|@AGENTIC@|$AGENTIC|g" -e "s|@PORT@|$PORT|g" \
        -e "s|@EXTRA_ENV@|$EXTRA|g" -e "s|@QDRANT_ARG@|$QDRANT_ARG|g" "$HERE/$u.in" > "$1/$u"
  done
  systemd-analyze --user verify "$1"/em-*.service "$1"/em-*.timer >&2
}

[ $# -ge 1 ] || usage
case "$1" in
  --render-only) [ $# -eq 2 ] || usage; render "$2" ;;
  --install)
    [ $# -eq 1 ] || usage
    [ -x "$PYTHON" ] || { echo "interpreter not executable: $PYTHON" >&2; exit 1; }
    [ -f "$DB" ] || { echo "database missing: $DB" >&2; exit 1; }
    [ -d "$MEMORY_ROOT" ] || { echo "memory root missing: $MEMORY_ROOT" >&2; exit 1; }
    mkdir -p "$STATE" "$DEST"
    render "$DEST"
    systemctl --user daemon-reload
    systemctl --user enable --now "${START[@]}"
    ;;
  --uninstall)
    [ $# -eq 1 ] || usage
    systemctl --user disable --now "${START[@]}" 2>/dev/null || true
    for u in "${UNITS[@]}"; do rm -f "$DEST/$u"; done
    systemctl --user daemon-reload
    ;;
  *) usage ;;
esac
