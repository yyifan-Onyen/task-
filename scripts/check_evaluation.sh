#!/usr/bin/env bash
# Reissue logged commands only. Each completed entry is cached by the input hash.
set -euo pipefail
cd "$(dirname "$0")/.."
for environment in alfworld sciworld webshop; do
    case "$environment" in
        alfworld) workers=9 ;;
        sciworld) workers=8 ;;
        webshop) workers=4 ;;
    esac
    scripts/env_python.sh "$environment" -m scripts.recheck_evaluation "$environment" --workers "$workers" --available --control
done
