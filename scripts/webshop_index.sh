#!/usr/bin/env bash
set -euo pipefail
if [[ -z "${ENV_PREFIX:-}" && -x "$PWD/.native/webshop/bin/python" ]]; then
    export ENV_PREFIX="$PWD/.native"
fi
export JAVA_HOME="${WEBSHOP_PREFIX:-${ENV_PREFIX:-/venv}/webshop}"
export PATH="$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$JAVA_HOME/lib/server:${LD_LIBRARY_PATH:-}"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export _JAVA_OPTIONS='-Xmx9g -XX:ActiveProcessorCount=6'
if [[ ! -s data/webshop/products.db ]]; then python -u scripts/prepare_webshop.py; fi
if [[ ! -e data/webshop/index.done ]]; then
    python -m pyserini.index.lucene --collection JsonCollection --input data/webshop/resources \
      --index data/webshop/indexes --generator DefaultLuceneDocumentGenerator --threads 1 \
      --storePositions --storeDocvectors --storeRaw
    touch data/webshop/index.done
fi
