#!/usr/bin/env bash
# Install a single pinned Python stack. No changes to the system Python.
set -euo pipefail
cd "$(dirname "$0")/.."
prefix=${1:?Supply the location of the target Python interpreter}
name=${2:?Supply the dependency list name}
constraints=()
if [[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]]; then
    constraints=(-c "requirements/linux-64/$name.lock")
fi
uv pip install --python "$prefix" -r "requirements/$name.txt" "${constraints[@]}"
