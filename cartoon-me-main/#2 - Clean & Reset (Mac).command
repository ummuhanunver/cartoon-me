#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Cleaning Cartoon Me! local environment and caches..."

for d in .venv .pytest_cache .ruff_cache .mypy_cache build dist htmlcov; do
    if [ -d "$d" ]; then
        echo "Removing $d..."
        rm -rf "$d"
    fi
done

find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true

TMP_BASE="${TMPDIR:-/tmp}"
if [ -d "${TMP_BASE%/}/cartoon_me_tray" ]; then
    echo "Removing temp tray cache..."
    rm -rf "${TMP_BASE%/}/cartoon_me_tray"
fi

echo 'Done! Run "#1 - Start App (Mac).command" or "./#1 - Start App (Mac-Linux Terminal).sh" to set up and start.'
read -r -p "Press Enter to close..."