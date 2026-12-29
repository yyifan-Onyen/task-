#!/usr/bin/env bash
set -euo pipefail
name=$1
shift
if [[ -z "${ENV_PREFIX:-}" && -x "$PWD/.native/$name/bin/python" ]]; then
    export ENV_PREFIX="$PWD/.native"
fi
export JAVA_HOME="${ENV_PREFIX:-/venv}/$name"
export PATH="$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$JAVA_HOME/lib/server:${LD_LIBRARY_PATH:-}"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export _JAVA_OPTIONS='-Xmx1500m -XX:ActiveProcessorCount=2 -XX:+UseSerialGC'
exec "$JAVA_HOME/bin/python" -u "$@"
