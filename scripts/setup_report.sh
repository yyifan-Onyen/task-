#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv-report/bin/python ]]; then uv venv --python 3.11 .venv-report; fi
bash scripts/install_deps.sh .venv-report/bin/python report
mkdir -p data/report
if [[ ! -s data/report/noto.deb ]]; then
    curl -fsSL --retry 4 'https://archive.ubuntu.com/ubuntu/pool/main/f/fonts-noto-cjk/fonts-noto-cjk_20230817%2brepack1-3_all.deb' -o data/report/noto.deb
fi
echo '5c9e5d817477e8f858bfd06469e2eb86c5c62a562a9593732bd8578378720cd1b0cd4146333a21aa86546a374660e88276420e1f8ba965f33dd6dd5d6bda0941  data/report/noto.deb' |sha512sum --check
dpkg-deb -x data/report/noto.deb data/report/noto
mkdir -p data/report/fc-cache
.venv-report/bin/python - <<'PY'
from pathlib import Path
from xml.sax.saxutils import escape

root=escape(str(Path("data/report").resolve()))
Path("data/report/fonts.conf").write_text(f'''<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
<include>/etc/fonts/fonts.conf</include>
<dir>{root}/noto/usr/share/fonts/opentype/noto</dir>
<dir>{root}/office/usr/share/fonts</dir>
<cachedir>{root}/fc-cache</cachedir>
<alias><family>Noto Sans SC</family><prefer><family>Noto Sans CJK SC</family></prefer></alias>
</fontconfig>
''')
PY
export PLAYWRIGHT_BROWSERS_PATH="$PWD/data/report/browser"
.venv-report/bin/python -m playwright install --only-shell chromium
