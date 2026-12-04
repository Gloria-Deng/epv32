#!/usr/bin/env bash
set -eu
cd "${BASH_SOURCE[0]%/*}/.."
python_executable="${PYTHON:-python}"
if [ "${1:-}" = "--check" ]; then
    exec "$python_executable" flow/check_demo_artifacts.py
fi
exec "$python_executable" flow/make_demo_video.py "$@"
