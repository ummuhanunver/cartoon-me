#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    PY_CMD=""
    for candidate in python3.13 python3.12 python3.11 python3.10 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PY_CMD="$candidate"
            break
        fi
    done
    if [ -z "$PY_CMD" ]; then
        echo "Python 3.10-3.13 was not found. Please install Python 3.10-3.13 and try again." >&2
        read -r -p "Press Enter to close..."
        exit 1
    fi
    echo "Creating virtual environment in .venv using $PY_CMD..."
    "$PY_CMD" -m venv .venv
fi

if ! .venv/bin/python -c "import streamlit, cv2, numpy, PIL, pytest" >/dev/null 2>&1; then
    echo "Installing requirements into .venv..."
    .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python -m streamlit run app.py
