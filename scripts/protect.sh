#!/usr/bin/env bash
set -euo pipefail

CMD="${1:-status}"
PROTECTED_PATHS=(
  "cae"
  "tests/oracle"
  "params"
  "tests/test_phase1.py"
  "phase1"
)

# Use USERNAME on Windows/Git Bash, fall back to USER elsewhere.
OWNER="${USERNAME:-${USER:-}}"

collect_files() {
  for p in "${PROTECTED_PATHS[@]}"; do
    if [ -d "$p" ]; then
      find "$p" -type f ! -path "*/__pycache__/*"
    elif [ -f "$p" ]; then
      echo "$p"
    fi
  done
}

case "$CMD" in
  lock)
    if [ -z "$OWNER" ]; then
      echo "ERROR: Could not determine the owner user name (USERNAME/USER is empty)." >&2
      exit 1
    fi
    while IFS= read -r f; do
      env MSYS_NO_PATHCONV=1 icacls "$f" /deny "${OWNER}:(W,D)" > /dev/null
    done < <(collect_files)
    echo "Locked protected files."
    ;;
  unlock)
    if [ -z "$OWNER" ]; then
      echo "ERROR: Could not determine the owner user name (USERNAME/USER is empty)." >&2
      exit 1
    fi
    while IFS= read -r f; do
      env MSYS_NO_PATHCONV=1 icacls "$f" /remove:d "${OWNER}" > /dev/null
    done < <(collect_files)
    echo "Unlocked protected files."
    ;;
  status)
    while IFS= read -r f; do
      if env MSYS_NO_PATHCONV=1 icacls "$f" | grep -q "(DENY)"; then
        echo "[LOCKED]   $f"
      else
        echo "[UNLOCKED] $f"
      fi
    done < <(collect_files)
    ;;
  *)
    echo "Usage: $0 {lock|unlock|status}" >&2
    exit 1
    ;;
esac
