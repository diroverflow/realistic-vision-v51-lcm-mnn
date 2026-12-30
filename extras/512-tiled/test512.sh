#!/bin/sh
# Reuse the companion release's INT4 graph/weights and stage program.
set -eu
test "$#" = 3 || { printf '%s\n' 'sh test512.sh /extracted-INT4-folder /existing-INT8-model-dir /new/output-dir';exit 2; }
A=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
RV_UNET_DIR=$(CDPATH= cd -- "$1" && pwd)
RV_MODEL_DIR=$(CDPATH= cd -- "$2" && pwd)
export RV_UNET_DIR RV_MODEL_DIR
[ ! -e "$3" ] || { echo 'Will not overwrite output directory';exit 3; }
for f in rebuild/smoke.py SHA256SUMS;do test -s "$RV_UNET_DIR/$f";done
for f in text_encoder.mnn vae_decoder.mnn alphas.txt vocab.json;do test -s "$RV_MODEL_DIR/$f" || { echo "Missing $RV_MODEL_DIR/$f";exit 3; };done
if [ -r /proc/meminfo ];then
  m=$(awk '/MemAvailable:/{print $2}' /proc/meminfo)
  test -n "$m" && [ "$m" -ge 1048576 ] || { echo 'Less than 1 GiB system available: not starting.'; exit 4; }
fi
if [ -r /sys/fs/cgroup/memory.max ] && [ -r /sys/fs/cgroup/memory.current ]; then
  max=$(cat /sys/fs/cgroup/memory.max);used=$(cat /sys/fs/cgroup/memory.current)
  if [ "$max" != max ] && [ $((max-used)) -lt 1073741824 ]; then echo 'Less than 1 GiB cgroup headroom: not starting.';exit 4;fi
fi
(cd "$RV_UNET_DIR"; sha256sum -c SHA256SUMS)
mkdir "$3";RV_TEST_DIR=$(CDPATH= cd -- "$3" && pwd)
export RV_TEST_DIR RV_TILE=24 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1
PY=${MUSE_PYTHON:-python3}
for stage in clip unet;do
  "$PY" "$RV_UNET_DIR/rebuild/smoke.py" "$stage" --size 512 >"$RV_TEST_DIR/$stage.log" 2>&1 || { cat "$RV_TEST_DIR/$stage.log" >&2; exit 5; }
  cat "$RV_TEST_DIR/$stage.log"
done
"$PY" "$A/vae_overlap_512.py" >"$RV_TEST_DIR/vae.log" 2>&1 || { cat "$RV_TEST_DIR/vae.log" >&2; exit 5; }
cat "$RV_TEST_DIR/vae.log";echo "Saved $RV_TEST_DIR/apple-512-tiled.png"
