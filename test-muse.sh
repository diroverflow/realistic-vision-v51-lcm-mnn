#!/bin/sh
set -eu
test "$#" = 2 || { echo "Usage: sh test-muse.sh /path/to/current-INT8-model-folder /new/test-output"; exit 2; }
PKG=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export RV_MODEL_DIR=$(CDPATH= cd -- "$1" && pwd)
RV_UNET_DIR=$PKG
export RV_UNET_DIR
for f in vocab.json alphas.txt text_encoder.mnn vae_decoder.mnn; do test -s "$RV_MODEL_DIR/$f" || { echo "Missing $RV_MODEL_DIR/$f"; exit 3; }; done
test ! -e "$2" || { echo "Will not overwrite output directory"; exit 4; }
if [ -r /proc/meminfo ]; then
  FREE=$(awk '/MemAvailable:/{print $2}' /proc/meminfo)
  if [ -n "$FREE" ] && [ "$FREE" -lt 1048576 ]; then echo "Less than 1 GiB of available RAM; not starting. Check cgroup/VM memory limits too."; exit 5; fi
fi
(cd "$PKG" && sha256sum -c SHA256SUMS)
mkdir "$2"
export RV_TEST_DIR=$(CDPATH= cd -- "$2" && pwd)
export RV_TILE=24 MALLOC_ARENA_MAX=1 OPENBLAS_NUM_THREADS=1
for stage in clip unet vae; do "${MUSE_PYTHON:-python3}" "$PKG/rebuild/smoke.py" "$stage" --size 256 >"$RV_TEST_DIR/$stage.log" 2>&1 || { cat "$RV_TEST_DIR/$stage.log" >&2; exit 6; }; cat "$RV_TEST_DIR/$stage.log"; done
echo "Generated $RV_TEST_DIR/apple-256.png"
