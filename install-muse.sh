#!/bin/sh
# Run inside Muse after extracting the ZIP; first argument is its current INT8 model directory.
set -eu
PKG=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
test "$#" -ge 1 || { echo "Usage: sh install-muse.sh /path/to/current-int8-model-dir [/new/model-dir]"; exit 2; }
BASE=$(CDPATH= cd -- "$1" && pwd)
DEST=${2:-"$BASE-int4"}
test ! -e "$DEST" || { echo "Refusing to overwrite: $DEST"; exit 3; }
test -s "$BASE/text_encoder.mnn" && test -s "$BASE/vae_decoder.mnn" || { echo "Expected both text_encoder.mnn and vae_decoder.mnn in current model directory"; exit 4; }
(cd "$PKG" && sha256sum -c SHA256SUMS)
mkdir "$DEST"
for f in "$BASE"/*; do n=$(basename -- "$f"); case "$n" in unet.mnn|unet.mnn.weight) continue;; esac; ln -s -- "$f" "$DEST/$n"; done
ln -s -- "$PKG/unet.mnn" "$DEST/unet.mnn"
ln -s -- "$PKG/unet.mnn.weight" "$DEST/unet.mnn.weight"
printf '%s\n' "Model directory ready: $DEST" "Keep the extracted package in place. Use the new directory in your existing Muse runner; INT8 files were not changed."
