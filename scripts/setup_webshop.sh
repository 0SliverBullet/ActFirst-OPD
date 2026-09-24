#!/usr/bin/env bash
# Download public WebShop resources and build the full-catalog CPU search index.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WEBSHOP_PATH="${WEBSHOP_PATH:-$RELEASE_ROOT/external/webshop}"
WEBSHOP_REVISION=64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd
if [[ "${1:-}" == '--help' ]]; then
  echo 'Usage: WEBSHOP_PATH=/path/to/webshop scripts/setup_webshop.sh'
  echo 'Run in the installed ActFirst environment; downloads public data and builds a CPU index.'
  exit 0
fi
if [[ ! -d "$WEBSHOP_PATH" ]]; then
  mkdir -p "$(dirname "$WEBSHOP_PATH")"
  git clone https://github.com/princeton-nlp/WebShop.git "$WEBSHOP_PATH"
  git -C "$WEBSHOP_PATH" checkout --detach "$WEBSHOP_REVISION"
fi
if [[ "$(git -C "$WEBSHOP_PATH" rev-parse HEAD)" != "$WEBSHOP_REVISION" ]]; then
  echo "Expected WebShop revision $WEBSHOP_REVISION; use a separate checkout at WEBSHOP_PATH." >&2
  exit 1
fi
mkdir -p "$WEBSHOP_PATH/data"
download_resource() {
  local resource_id="$1" resource_name="$2"
  if [[ ! -s "$WEBSHOP_PATH/data/$resource_name" ]]; then
    gdown "https://drive.google.com/uc?id=$resource_id" \
      --output "$WEBSHOP_PATH/data/$resource_name.download"
    mv "$WEBSHOP_PATH/data/$resource_name.download" "$WEBSHOP_PATH/data/$resource_name"
  fi
}
download_resource 1A2whVgOO0euk5O13n2iYDM0bQRkkRduB items_shuffle.json
download_resource 1s2j6NgHljiZzQNL3veZaAiyW_qDEgBNi items_ins_v2.json
download_resource 14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O items_human_ins.json
export PYTHONPATH="$WEBSHOP_PATH${PYTHONPATH:+:$PYTHONPATH}"
if ! compgen -G "$WEBSHOP_PATH/search_engine/indexes/segments_*" >/dev/null; then
  (
    cd "$WEBSHOP_PATH/search_engine"
    mkdir -p resources resources_100 resources_1k resources_100k
    # The upstream converter defaults to the 1k subset; choose the full catalog
    # before it imports the engine, without editing the external checkout.
    python - <<'PY'
import os
import runpy
from pathlib import Path
import web_agent_site.utils as utils
root = Path(os.environ['WEBSHOP_PATH']).resolve()
utils.DEFAULT_FILE_PATH = str(root / 'data/items_shuffle.json')
utils.DEFAULT_ATTR_PATH = str(root / 'data/items_ins_v2.json')
runpy.run_path('convert_product_file_format.py', run_name='__main__')
PY
    python -m pyserini.index.lucene \
      --collection JsonCollection --input resources --index indexes \
      --generator DefaultLuceneDocumentGenerator --threads "${WEBSHOP_INDEX_THREADS:-4}" \
      --storePositions --storeDocvectors --storeRaw
  )
fi
echo "WebShop prepared at $WEBSHOP_PATH"
echo 'Set WEBSHOP_PATH to this directory before configuring or running experiments.'
