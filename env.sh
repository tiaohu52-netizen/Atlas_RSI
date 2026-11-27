# Source this file from Bash to use this Atlas checkout.
ATLAS_ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
export ATLAS_ROOT
export ATLAS_WORK="${ATLAS_WORK:-$(dirname -- "$ATLAS_ROOT")/atlas-work}"
export ATLAS_CODE_VERSION="${ATLAS_CODE_VERSION:-$(git -C "$ATLAS_ROOT" rev-parse --short HEAD 2>/dev/null || true)}"

case ":${PYTHONPATH:-}:" in
  *":$ATLAS_ROOT:"*) ;;
  *) export PYTHONPATH="$ATLAS_ROOT${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
