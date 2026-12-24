#!/bin/zsh
set -u
cd -- "$(dirname "$0")" || exit 1
for py in "$PWD/.venv/bin/python3" "$HOME/.local/bin/python3.13" "$HOME/.local/share/codex-dev/bin/python3" "$(command -v python3)" /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if [[ -x "$py" ]] && "$py" -B -c 'import sys; sys.exit(sys.version_info < (3,12))' 2>/dev/null; then
    if [[ "${1:-}" == "--sync-defaults" ]]; then
      exec "$py" -B scripts/sync_spec.py --interactive
    fi
    exec "$py" -B launch.py "$@"
  fi
done
echo '未找到 Python 3.12 或更高版本。请按 README.md 安装 Python 3.13.13。'
exit 1
