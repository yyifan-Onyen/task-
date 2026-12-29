#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f data/report/fonts.conf ]]; then export FONTCONFIG_FILE="$PWD/data/report/fonts.conf"; fi
if [[ -f data/report/office_env.sh ]]; then source data/report/office_env.sh; fi
mkdir -p data/report/profile "${2:-docs/report}"
"${SOFFICE:-soffice}" --headless "-env:UserInstallation=file://$PWD/data/report/profile" \
  --convert-to pdf --outdir "${2:-docs/report}" "$1"
