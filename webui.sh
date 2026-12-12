#!/usr/bin/env bash

set -e

if [[ -f webui.settings.sh ]]; then
    source ./webui.settings.sh
fi

PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-$(cd "$(dirname "$0")" && pwd)/venv}"
SD_WEBUI_RESTART="tmp/restart"
ERROR_REPORTING="FALSE"

if [[ "$VENV_DIR" != "-" && "${SKIP_VENV:-}" != "1" ]]; then
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        echo "Creating venv in directory $VENV_DIR using $PYTHON"
        "$PYTHON" -m venv "$VENV_DIR"
        "$VENV_DIR/bin/python" -m pip install --upgrade pip || echo "Warning: Failed to upgrade pip"
    fi

    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    PYTHON="$VENV_DIR/bin/python"
    echo "venv $PYTHON"
fi

"$PYTHON" launch.py "$@"

if [[ -f "$SD_WEBUI_RESTART" ]]; then
    exec bash "$0" "$@"
fi
