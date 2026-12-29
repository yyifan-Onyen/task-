#!/usr/bin/env bash
# Install into project-local environments. Reuse an existing Vast image if present.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-all}
case "$mode" in
    all|env|data|check) ;;
    *) echo "Use scripts/setup.sh [all|env|data|check]" >&2; exit 2 ;;
esac
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
export PYTHONHASHSEED=0
mkdir -p data runs/logs
if [[ "$mode" == all || "$mode" == env ]]; then
    command -v uv >/dev/null
    base=${TRAIN_BASE:-/venv/sarl/bin/python}
    if [[ -x "$base" ]]; then
        if [[ ! -x .venv/bin/python ]]; then
            "$base" -m venv --system-site-packages .venv
        fi
        uv pip install --python .venv/bin/python --no-deps trl==1.4.0 ruff==0.17.8
    else
        if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.11 .venv; fi
        bash scripts/install_deps.sh .venv/bin/python policy
        MAX_JOBS="${MAX_JOBS:-6}" uv pip install --python .venv/bin/python --no-build-isolation flash-attn==2.8.3
    fi
    if [[ -z "${SELECTOR_PYTHON:-}" ]] && ! .venv/bin/python -c 'from importlib.metadata import version; assert version("vllm") == "0.22.1"' 2>/dev/null; then
        if [[ ! -x .venv-selector/bin/python ]]; then uv venv --python 3.11 .venv-selector; fi
        bash scripts/install_deps.sh .venv-selector/bin/python selector
    fi
    if [[ ! -x "${ENV_PREFIX:-/venv}/alfworld/bin/python" ||
          ! -x "${ENV_PREFIX:-/venv}/sciworld/bin/python" ||
          ! -x "${ENV_PREFIX:-/venv}/webshop/bin/python" ]]; then
        # The old environments require Python versions independent of TRL.
        export ENV_PREFIX="${ENV_PREFIX:-$PWD/.native}"
        command -v conda >/dev/null
        for name in alfworld sciworld webshop; do
            prefix="$ENV_PREFIX/$name"
            case "$name" in
                alfworld) deps=(python=3.9 pip) ;;
                sciworld) deps=(python=3.8 pip openjdk=11) ;;
                webshop) deps=(python=3.8 pip openjdk=11 faiss-cpu=1.7 numpy=1.22.4) ;;
            esac
            if [[ ! -x "$prefix/bin/python" ]]; then
                if [[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]]; then
                    conda create -p "$prefix" -y --file "requirements/linux-64/$name.conda.txt"
                else
                    conda create -p "$prefix" --override-channels -c conda-forge -y "${deps[@]}"
                fi
            fi
            JAVA_HOME="$prefix" bash scripts/install_deps.sh "$prefix/bin/python" "$name"
            if [[ "$name" == alfworld ]]; then
                # Use the headless OpenCV distribution supplied in requirements.
                uv pip install --python "$prefix/bin/python" --no-deps alfworld==0.3.3
            fi
        done
    fi
fi
if [[ "$mode" == all || "$mode" == data ]]; then
    export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1
    .venv/bin/python -m scripts.download 4b 8b selector webshop
    if [[ ! -d "$ALFWORLD_DATA/json_2.1.1/valid_unseen" ]]; then
        mkdir -p "$ALFWORLD_DATA"
        curl -fLsS --retry 4 https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_tw-pddl.zip -o data/alfworld.zip
        unzip -nq data/alfworld.zip -d "$ALFWORLD_DATA"
    fi
    scripts/env_python.sh alfworld -m tgte.alf_cache
    .venv/bin/python -m scripts.webshop_source
    sha256sum --quiet --check configs/webshop_source.sha256
    wheel=data/en_core_web_sm-3.3.0-py3-none-any.whl
    if [[ ! -s "$wheel" ]]; then
        curl -fsSL --retry 4 "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.3.0/${wheel##*/}" -o "$wheel"
    fi
    sha256sum --quiet --check configs/webshop_data.sha256
    if [[ ! -d data/ws_packages/en_core_web_sm ]]; then
        ws_python="$(scripts/env_python.sh webshop -c 'import sys; print(sys.executable)')"
        uv pip install --python "$ws_python" --no-deps --target data/ws_packages "$wheel"
    fi
    bash scripts/webshop_index.sh
fi
if [[ "$mode" != env ]]; then
    source scripts/runtime.sh
    sha256sum --quiet --check configs/{protocol,analysis,extended,deferral,repeat,runtime}.sha256
    sha256sum --quiet --check configs/webshop_source.sha256
    .venv/bin/python -m scripts.preflight
    for name in alfworld sciworld webshop; do
        .venv/bin/python -m scripts.check_env "$name" 4 >"runs/logs/setup_$name.log" 2>&1
        grep 'same group' "runs/logs/setup_$name.log" |tail -1
    done
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q
fi
